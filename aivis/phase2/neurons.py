"""Single neurons in real recordings (W46) and what outputs and neurons want to hear (W47).
ai-interactions/preregistration.md, 23.11.2026.

    python -m aivis.phase2.neurons cells --device cuda   # W46: outputs/phase2/neurons/cells.npz, table neurons_cells
    python -m aivis.phase2.neurons dream --device cuda   # W47: outputs/phase2/neurons/dream.npz, table neurons_dream
    python -m aivis.phase2.neurons all --device cuda

Units. Whale-VAD: last BiLSTM layer (classifier input, 256 columns), per class the 4 columns with the largest
contribution = output weight (mean over the class's outputs) x d' x sd (table wvad_units), activation multiplied
by the sign of the weight. NAVE: block 1 output (128 channels), per class the 4 channels with the largest
standardised difference between that class's labels and the negatives of the readout items
(outputs/phase2/readout/feats_nave.npz, pooled over the item box).

cells. Per class the 60 s dev stretch (validation) with the most labels of that class within 50 s of a label's
start, starting 5 s before it; activations at frame resolution (stitched like the probabilities), scaled per unit
to its 10th and 99th percentile over the three stretches.

dream. Activation maximisation on one tile (NAVE 60 s, Whale-VAD 30 s): a change d of the waveform within +-6 s of
the centre (Hann window) is added to 4 call-free backgrounds (Phase I probe backgrounds, or own ones), shifted by a
random jitter of up to 0.5 s each step; maximised: mean log class probability over the centre +-1 s (outputs) or the
mean activation there (units, the first unit of each class); penalty lam * mean(d^2) / var(background); Adam, 400
steps, learning rate 0.02 x background sd.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from .. import paths
from . import common
from .common import CLASSES, CLIP_S, SR, say

OUT = common.ROOT / "neurons"
PER_CLASS = 4
DREAM_HALF_S, DREAM_CORE_S, JITTER_S = 6.0, 1.0, 0.5


def tag(msg):
    say("neurons", msg)


# =============================================================================== units

def wvad_units() -> pd.DataFrame:
    from .lstm import GROUPS
    U = common.load_table("wvad_units")
    sd = torch.load(paths.weights("whalevad"), map_location="cpu", weights_only=True)
    Wc = sd["classifier.weight"].numpy()
    L2 = U[U.layer == 2].copy()
    L2["col"] = np.where(L2.direction == "forward", 0, 128) + L2.unit.astype(int).to_numpy()
    rows, used = [], set()
    for c in CLASSES:
        w = Wc[GROUPS[c]].mean(0)
        contrib = w[L2.col.to_numpy()] * L2[f"d_{c}"].to_numpy() * L2.sd.to_numpy()
        top = [int(k) for k in np.argsort(-contrib) if int(L2.col.iloc[k]) not in used][:PER_CLASS]
        used.update(int(L2.col.iloc[k]) for k in top)
        for r, k in enumerate(top):
            col = int(L2.col.iloc[k])
            rows.append({"model": "whalevad", "cls": c, "rank": r, "unit": col, "sign": float(np.sign(w[col]) or 1.0),
                         "name": f"{'fwd' if col < 128 else 'bwd'} {col % 128}"})
    return pd.DataFrame(rows)


def nave_units() -> pd.DataFrame:
    f = common.ROOT / "readout" / "feats_nave.npz"
    z = np.load(f)
    it = pd.read_parquet(common.ROOT / "readout" / "items.parquet").set_index("item_id").reindex(z["item_id"])
    X = z["block1"].astype(np.float64)
    neg = (it.kind == "negative").to_numpy()
    rows, used = [], set()
    for c in CLASSES:
        lab = ((it.kind == "label") & (it.cls == c)).to_numpy()
        diff = (X[lab].mean(0) - X[neg].mean(0)) / np.sqrt(0.5 * (X[lab].var(0) + X[neg].var(0)) + 1e-12)
        picked = [int(u) for u in np.argsort(-diff) if int(u) not in used][:PER_CLASS]
        used.update(picked)
        rows += [{"model": "nave", "cls": c, "rank": r, "unit": u, "sign": 1.0, "name": f"ch {u}"}
                 for r, u in enumerate(picked)]
    return pd.DataFrame(rows)


def all_units() -> pd.DataFrame:
    return pd.concat([wvad_units(), nave_units()], ignore_index=True)


def tile_activations(ad, feat: torch.Tensor) -> torch.Tensor:
    """(B, frames, units) of the depth used here, differentiable."""
    d = ad._tile_depths(feat)
    return d["lstm2" if ad.kind == "whalevad" else "block1"]


def feat_of(ad, x: torch.Tensor) -> torch.Tensor:
    from .norm import nave_feat, wvad_feat
    return nave_feat(ad.front, x) if ad.kind == "nave" else wvad_feat(ad.front, x)


# =============================================================================== cells (W46)

def pick_stretches() -> pd.DataFrame:
    L = common.load_table("labels_validation", phase=1)
    rows = []
    for c in CLASSES:
        best = None
        for (ds, fn), g in L[L.cls == c].groupby(["dataset", "filename"]):
            s = np.sort(g.start_s.to_numpy())
            n = np.searchsorted(s, s + 50.0) - np.arange(len(s))
            k = int(np.argmax(n))
            if best is None or n[k] > best[0]:
                best = (int(n[k]), ds, fn, max(float(s[k]) - 5.0, 0.0))
        rows.append({"cls": c, "n_labels": best[0], "dataset": best[1], "filename": best[2], "t0": best[3]})
    return pd.DataFrame(rows)


def cells(a) -> None:
    from . import adapters
    U = all_units()
    S = pick_stretches()
    L = common.load_table("labels_validation", phase=1)
    out, act = {}, {}
    for i, r in enumerate(S.itertuples()):
        x = common.read("validation", r.dataset, r.filename, r.t0, CLIP_S)
        out[f"spec_{i}"] = common.power_db(x).astype(np.float16)
        lab = L[(L.dataset == r.dataset) & (L.filename == r.filename) & (L.end_s > r.t0) & (L.start_s < r.t0 + CLIP_S)]
        out[f"labels_{i}"] = np.array([[t.start_s - r.t0, t.end_s - r.t0, CLASSES.index(t.cls)] for t in lab.itertuples()],
                                      np.float32).reshape(-1, 3)
        for m in ("whalevad", "nave"):
            ad = adapters.load(m, a.device)
            X = torch.from_numpy(np.asarray(x, np.float32)[None]).to(ad.device)
            D = ad.depth_features(X)["lstm2" if m == "whalevad" else "block1"][0].float().cpu().numpy()
            u = U[U.model == m]
            act[(m, i)] = D[:, u.unit.to_numpy()] * u.sign.to_numpy()[None]
            with torch.no_grad():
                out[f"probs_{m}_{i}"] = ad.probs(X)[0].float().cpu().numpy().astype(np.float16)
    rows = []
    for m in ("whalevad", "nave"):
        allv = np.concatenate([act[(m, i)] for i in range(len(S))])
        lo, hi = np.percentile(allv, 10, axis=0), np.percentile(allv, 99, axis=0)
        u = U[U.model == m].reset_index(drop=True)
        for i in range(len(S)):
            A = np.clip((act[(m, i)] - lo) / np.maximum(hi - lo, 1e-9), 0, 1.2)
            out[f"act_{m}_{i}"] = A.astype(np.float16)
            t = np.arange(A.shape[0]) * common.FRAME_HOP_S
            for lab in out[f"labels_{i}"]:
                inside = (t >= lab[0]) & (t <= lab[1])
                if inside.any():
                    for k, ur in u.iterrows():
                        rows.append({"model": m, "unit_cls": ur.cls, "unit": int(ur.unit), "label_cls": CLASSES[int(lab[2])],
                                     "stretch": i, "activation": float(A[inside, k].mean())})
    common.ensure(OUT)
    np.savez_compressed(OUT / "cells.npz", **out)
    U.to_parquet(OUT / "units.parquet")
    S.to_parquet(OUT / "stretches.parquet")
    T = pd.DataFrame(rows)
    common.save_table(T, "neurons_cells")
    piv = T.pivot_table(index=["model", "unit_cls"], columns="label_cls", values="activation", aggfunc="mean")
    pd.set_option("display.width", 200)
    tag("W46, mean scaled activation inside the labels (rows: units chosen for a class, columns: label class):\n"
        + piv.round(3).to_string())
    for m in ("whalevad", "nave"):
        p = piv.loc[m]
        ok = sum(1 for c in p.index if c in p.columns and p.loc[c, c] > p.loc[c, [o for o in p.columns if o != c]].max())
        tag(f"W46 {m}: own class highest in {ok} of {len(p)} classes (2 or more registered)")


# =============================================================================== dream (W47)

def backgrounds(n: int, dur: float, seed: int = 0) -> np.ndarray:
    from ..phase1 import probes as p1
    f = p1.PROBE_ROOT / "backgrounds.parquet"
    if f.exists():
        B = pd.read_parquet(f)
    else:
        from .stimuli import own_backgrounds
        B = own_backgrounds(2, seed)
    B = B.groupby("dataset", group_keys=False).head(max(1, n // max(B.dataset.nunique(), 1) + 1)).head(n)
    xs = [p1.read(r.split, r.dataset, r.filename, float(r.t0), dur) for r in B.itertuples()]
    while len(xs) < n:
        xs.append(xs[len(xs) % len(B)])
    return np.stack(xs[:n]).astype(np.float32)


def dream_one(ad, bg: torch.Tensor, target: tuple, steps: int, lam: float, seed: int) -> tuple[np.ndarray, list]:
    g = torch.Generator().manual_seed(seed)
    n = bg.shape[1]
    mid, half = n // 2, int(DREAM_HALF_S * SR)
    win = torch.zeros(n, device=bg.device)
    win[mid - half:mid + half] = torch.hann_window(2 * half, periodic=False, device=bg.device)
    sd = float(bg.std())
    d = torch.zeros(n, device=bg.device, requires_grad=True)
    opt = torch.optim.Adam([d], lr=0.02 * sd)
    kind, idx, sign = target
    hist = []
    for step in range(steps):
        j = int(torch.randint(-int(JITTER_S * SR), int(JITTER_S * SR) + 1, (1,), generator=g))
        x = bg + torch.roll(d * win, j)[None]
        feat = feat_of(ad, x)
        frames = None
        if kind == "class":
            p = ad.head(feat)
            frames = p.shape[1]
        else:
            A = tile_activations(ad, feat)
            frames = A.shape[1]
        c0 = frames // 2 + int(round(j / SR * frames / (n / SR)))
        w = max(1, int(round(DREAM_CORE_S * frames / (n / SR))))
        if kind == "class":
            obj = torch.log(p[:, c0 - w:c0 + w, idx] + 1e-6).mean()
        else:
            obj = sign * A[:, c0 - w:c0 + w, idx].mean()
        loss = -obj + lam * (d * win).pow(2).mean() / (sd ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            hist.append(float(obj))
    return (d * win).detach().cpu().numpy(), hist


def dream_metrics(change: np.ndarray, n_tile: int) -> dict:
    from ..phase1 import build as p1build
    mid, half = n_tile // 2, int(DREAM_HALF_S * SR)
    seg = change[mid - half:mid + half]
    P = p1build.power_spec(seg)                     # (freqs, frames)
    f = p1build.FREQS
    band = (f >= 5) & (f <= 120)
    P = P[band]
    f = f[band]
    tot = P.sum()
    half_t = P.shape[1] // 2
    cen = lambda Q: float((Q.sum(1) * f).sum() / max(Q.sum(), 1e-30))     # noqa: E731
    return {"share_24_28": float(P[(f >= 24) & (f <= 28)].sum() / tot),
            "share_15_30": float(P[(f >= 15) & (f <= 30)].sum() / tot),
            "centroid_first": cen(P[:, :half_t]), "centroid_second": cen(P[:, half_t:]),
            "centroid": cen(P)}


def dream(a) -> None:
    from . import adapters
    U = all_units()
    out, rows = {}, []
    for m in ("whalevad", "nave"):
        ad = adapters.load(m, a.device)
        for prm in ad.net.parameters():
            prm.requires_grad_(False)
        n = int(ad.seg_s * SR)
        bg = torch.from_numpy(backgrounds(4, ad.seg_s, a.seed)).to(ad.device)
        targets = [(f"output {c}", ("class", CLASSES.index(c), 1.0)) for c in CLASSES]
        u = U[(U.model == m) & (U["rank"] == 0)]
        targets += [(f"unit {r.cls} {r.name}", ("unit", int(r.unit), float(r.sign))) for r in u.itertuples()]
        for name, t in targets:
            with torch.backends.cudnn.flags(enabled=False):     # cuDNN has no backward for an LSTM in eval mode
                change, hist = dream_one(ad, bg, t, a.steps, a.lam, a.seed)
            key = f"{m}|{name}"
            mid, half = n // 2, int(10.0 * SR)
            out[f"wave|{key}"] = change[mid - half:mid + half].astype(np.float32)
            with torch.no_grad():
                p0 = ad.head(feat_of(ad, bg))[:, :, :].mean(1).mean(0).cpu().numpy()
                p1_ = ad.head(feat_of(ad, bg + torch.from_numpy(change).to(ad.device)[None]))
                fr = p1_.shape[1]
                p1c = p1_[:, fr // 2 - 25:fr // 2 + 25].mean(1).mean(0).cpu().numpy()
            met = dream_metrics(change, n)
            rows.append({"model": m, "target": name, "objective_start": hist[0], "objective_end": hist[-1],
                         **{f"p_before_{c}": float(p0[k]) for k, c in enumerate(CLASSES)},
                         **{f"p_after_{c}": float(p1c[k]) for k, c in enumerate(CLASSES)}, **met,
                         "rms_ratio": float(np.sqrt(np.mean(change ** 2)) / float(bg.std()))})
            tag(f"dream {m} {name}: objective {hist[0]:.2f} -> {hist[-1]:.2f}; share 24-28 Hz {met['share_24_28']:.2f}, "
                f"15-30 Hz {met['share_15_30']:.2f}, centroid {met['centroid_first']:.0f} -> {met['centroid_second']:.0f} Hz")
        out[f"tile_s|{m}"] = np.array(ad.seg_s)
    common.ensure(OUT)
    np.savez_compressed(OUT / "dream.npz", **out)
    T = pd.DataFrame(rows)
    common.save_table(T, "neurons_dream")
    nv = T[T.model == "nave"].set_index("target")
    msg = []
    if "output bmabz" in nv.index:
        msg.append(f"(a) Z output share 24-28 Hz {nv.loc['output bmabz', 'share_24_28']:.2f} (0.5 or more)")
    if "output d" in nv.index:
        r = nv.loc["output d"]
        msg.append(f"(b) D output centroid {r.centroid_first:.0f} -> {r.centroid_second:.0f} Hz (falling)")
    if "output bp" in nv.index:
        msg.append(f"(c) fin output share 15-30 Hz {nv.loc['output bp', 'share_15_30']:.2f} (0.5 or more)")
    tag("W47 NAVE: " + "; ".join(msg))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["cells", "dream", "all"])
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    for s in (["cells", "dream"] if a.step == "all" else [a.step]):
        {"cells": cells, "dream": dream}[s](a)


if __name__ == "__main__":
    main()
