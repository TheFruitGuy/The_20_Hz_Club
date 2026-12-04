"""Five lecture techniques on our models (ai-interactions/preregistration.md W48 to W52, 23.11.2026).

    python -m aivis.phase2.lecture saliency --device cuda   # W48: saliency, flattening, tones (GPU)
    python -m aivis.phase2.lecture tcav --device cuda       # W49: concept activation vectors (GPU)
    python -m aivis.phase2.lecture tree                     # W50: surrogate decision tree (CPU, seconds)
    python -m aivis.phase2.lecture neighbours               # W51: nearest training examples (reads audio)
    python -m aivis.phase2.lecture depth                    # W52: projections through the layers (CPU)
    python -m aivis.phase2.lecture yolo_saliency yolo_dream --device cuda   # W53, W54: YOLO (GPU)
    python -m aivis.phase2.lecture misses --device cuda      # W55: missed D-calls, agreement, front-end Grad-CAM
    python -m aivis.phase2.lecture hero --device cuda        # the input-output example of the talk (no test)
    python -m aivis.phase2.lecture example                   # the same on the example window of deck v3 (CPU)
    python -m aivis.phase2.lecture all --device cuda
    python -m aivis.phase2.lecture saliency tcav neighbours depth --device cuda   # job w48 (tree runs locally)

W48 (lecture 5, saliency maps). Dev labels found by NAVE and Whale-VAD, up to 60 per class over the sites, 60 s
clip with the label at 37.5 s. Vanilla gradient: |d score / d input features|, summed over the input channels and
put on the shared grid. Ratio: saliency density at 24 to 28 Hz outside the call box within 10 s of the call, over
the median density of 5 to 120 Hz (without 22 to 30 Hz) there. Intervention: the STFT magnitude of a 4 Hz band set
to the per-frame median of the 4 Hz on both sides (phase kept) except inside the box, 24 to 28 Hz against 100 to
104 Hz. Tones: 8 s at 26 or 102 Hz on 20 call-free backgrounds, band SNR +10 dB (Phase I convention).

W49 (lecture 5, TCAV). Concepts on call-free backgrounds, CAVs from logistic regression against random sets,
TCAV score = share of class examples with a positive directional derivative of the class log odds along the CAV.

W50 (lecture 4, global surrogate). Depth-3 decision trees on the W45 features. W51 (lecture 5, explaining by
example) draws the idea 11 neighbours of NAVE's most confident false alarms. W52 (lecture 3) aligns the idea 9
UMAP projections of all depths and measures how well the call types separate.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from .. import paths
from ..phase1 import probes as p1
from . import common
from .adapters import Box, frame_span
from .common import CENTRE_S, CLASSES, CLIP_S, FRAME_HOP_S, GRID_FREQS, HOP, SR, say

OUT = common.ROOT / "lecture"
Z_BAND, CTRL_BAND, SIDE_HZ = (24.0, 28.0), (100.0, 104.0), 4.0
WIN_S, TONE_S, POOL_S = 10.0, 8.0, 4.0
N_PER_CLASS, N_TCAV, N_CONCEPT, N_RANDOM, N_BG = 60, 50, 30, 10, 20
CONCEPTS = ("26 Hz tone", "downsweep", "pulse train", "102 Hz tone")
OWN_CONCEPT = {"bmabz": "26 Hz tone", "d": "downsweep", "bp": "pulse train"}
LAYERS = {"nave": ("block1", "block2", "block3", "block4"), "whalevad": ("proj", "lstm2")}


def tag(msg):
    say("lecture", msg)


# =============================================================================== shared

def select_labels(n: int, seed: int, models=("nave", "whalevad")) -> pd.DataFrame:
    """Up to n dev labels per class found by all given models, spread over the sites, that fit a 60 s clip."""
    from . import events
    W = common.load_table("labels_wide_loso", phase=1).copy()
    durs = events.file_durations()
    W["centre"] = 0.5 * (W.start_s + W.end_s)
    W["clip_start_s"] = W.centre - CENTRE_S
    fd = np.array([durs.get((d, f), 0.0) for d, f in zip(W.dataset, W.filename)])
    W = W[(W.centre - CENTRE_S >= 0) & (W.centre + CENTRE_S <= fd)]
    found = np.ones(len(W), bool)
    for m in models:
        found &= W[f"hit_{m}"].fillna(False).astype(bool).to_numpy()
    if found.sum() < 5 * len(CLASSES):
        tag(f"only {found.sum()} labels found by {'+'.join(models)}, using all labels (test data)")
        found[:] = True
    W = W[found].sample(frac=1.0, random_state=seed)
    W["k"] = W.groupby(["cls", "dataset"]).cumcount()
    W = W.sort_values(["cls", "k"]).groupby("cls", group_keys=False).head(n)
    W["split"] = [paths.split_of_site(d) for d in W.dataset]
    return W.drop(columns="k").reset_index(drop=True)


def label_clip(r, dur: float = CLIP_S, at: float = CENTRE_S) -> tuple[np.ndarray, Box]:
    t0 = float(r.centre) - at
    x = common.read(r.split, r.dataset, r.filename, t0, dur)
    return x, Box(float(r.start_s - t0), float(r.end_s - t0), float(r.low_frequency), float(r.high_frequency), str(r.cls))


def background_pool(n: int, dur: float, seed: int) -> list[np.ndarray]:
    """n call-free dev backgrounds (Phase I probe backgrounds, else own ones), cut to dur seconds."""
    f = p1.PROBE_ROOT / "backgrounds.parquet"
    if f.exists():
        B = pd.read_parquet(f)
    else:
        from .stimuli import own_backgrounds
        B = own_backgrounds(max(2, n // 3), seed)
    B = B.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    xs = [p1.read(r.split, r.dataset, r.filename, float(r.t0), CLIP_S) for r in B.head(n).itertuples()]
    while len(xs) < n:
        xs.append(np.roll(xs[len(xs) % len(B)], int(SR * 7.3 * (len(xs) // len(B) + 1))))
    c, h = int(CLIP_S * SR) // 2, int(dur * SR) // 2
    return [x[c - h:c - h + int(dur * SR)] for x in xs[:n]]


def stimulus(kind: str) -> tuple[np.ndarray, float, float]:
    """Unit-level waveform of a concept and its band (Hz)."""
    def chirp(f0, f1, d):
        t = np.arange(int(d * SR)) / SR
        ph = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / d * t ** 2)
        return np.sin(ph) * p1.taper(len(t), int(0.15 * SR))
    if kind in ("26 Hz tone", "102 Hz tone"):
        hz = 26.0 if kind.startswith("26") else 102.0
        t = np.arange(int(TONE_S * SR)) / SR
        return np.sin(2 * np.pi * hz * t) * p1.taper(len(t), int(0.3 * SR)), hz - 2.0, hz + 2.0
    if kind == "downsweep":
        return chirp(75.0, 40.0, 2.0), 40.0, 75.0
    if kind == "pulse train":
        one = chirp(25.0, 15.0, 1.0)
        x = np.zeros(int(7.0 * SR))
        for k in range(4):
            x[k * 2 * SR:k * 2 * SR + len(one)] += one
        return x, 15.0, 25.0
    raise ValueError(kind)


def insert(bg: np.ndarray, sig: np.ndarray, lo: float, hi: float, snr_db: float, shift_s: float = 0.0) -> np.ndarray:
    """bg plus sig centred (plus shift), scaled to the Phase I band SNR in [lo, hi]."""
    g = np.sqrt(p1.snr_to_call_ratio(snr_db) * p1.band_noise(bg, lo, hi) / max(p1.band_power(sig, lo, hi), 1e-30))
    x = bg.copy()
    s = len(x) // 2 - len(sig) // 2 + int(round(shift_s * SR))
    x[s:s + len(sig)] += g * sig
    return x


def to_t(x, ad) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x, np.float32)).reshape(-1, np.shape(x)[-1]).to(ad.device)


# =============================================================================== W48 saliency

def saliency_map(ad, x: np.ndarray, box: Box) -> tuple[np.ndarray, float]:
    from .attribution import bin_frame_map, grad_mode
    X = to_t(x, ad)
    tiles = ad.tiles(X.shape[1])
    feats = [ad.features(X, s, e).detach().requires_grad_(True) for s, e in tiles]
    with grad_mode(ad):
        score = ad.score_from_features(list(zip([s for s, _ in tiles], feats)), box).sum()
        grads = torch.autograd.grad(score, feats)
    n_t = X.shape[1] // HOP + 1
    M = np.zeros((129, n_t))
    for (s, _), f, g in zip(tiles, feats, grads):
        a = g[0].abs().sum(0).float().cpu().numpy()
        if ad.kind == "whalevad":
            a = a.T
        times, _ = ad.feature_axes(f, s)
        M += bin_frame_map(a, times, n_t)
    return M, float(score)


def region(box: Box, n_t: int) -> tuple[np.ndarray, np.ndarray]:
    t = common.grid_times(n_t)
    f = GRID_FREQS
    near = (t >= box.t0 - WIN_S) & (t <= box.t1 + WIN_S)
    inbox = np.outer((f >= box.f0) & (f <= box.f1), (t >= box.t0) & (t <= box.t1))
    return near, inbox


def band_profile(M: np.ndarray, box: Box) -> tuple[np.ndarray, float]:
    """Mean saliency per frequency bin near the call, outside the box, and the 24 to 28 Hz ratio."""
    near, inbox = region(box, M.shape[1])
    keep = np.zeros_like(inbox)
    keep[:, near] = True
    keep &= ~inbox
    prof = np.where(keep, M, 0).sum(1) / np.maximum(keep.sum(1), 1)
    f = GRID_FREQS
    ref = (f >= 5) & (f <= 120) & ~((f >= 22) & (f <= 30))
    base = float(np.median(prof[ref]))
    zb = (f >= Z_BAND[0]) & (f <= Z_BAND[1])
    return prof / max(base, 1e-30), float(prof[zb].mean() / max(base, 1e-30))


def flatten(x: np.ndarray, band: tuple[float, float], box: Box) -> np.ndarray:
    X = common.stft(torch.from_numpy(np.asarray(x, np.float64))[None])[0]
    mag = X.abs()
    ph = X / mag.clamp_min(1e-20)
    f = torch.from_numpy(GRID_FREQS)
    t = torch.from_numpy(common.grid_times(X.shape[1]))
    lo, hi = band
    sel = (f >= lo) & (f <= hi)
    side = ((f >= lo - SIDE_HZ) & (f < lo)) | ((f > hi) & (f <= hi + SIDE_HZ))
    target = mag[side].median(0).values
    new = mag.clone()
    new[sel] = target[None].expand(int(sel.sum()), -1)
    keep = ((f >= box.f0) & (f <= box.f1))[:, None] & ((t >= box.t0) & (t <= box.t1))[None]
    new = torch.where(keep, mag, new)
    return common.istft((new * ph)[None], len(x))[0].numpy()


def centred_window(M: np.ndarray, box: Box) -> np.ndarray:
    c = int(round(box.centre / common.GRID_HOP_S))
    h = int(round(WIN_S / common.GRID_HOP_S))
    out = np.zeros((M.shape[0], 2 * h + 1))
    lo, hi = max(c - h, 0), min(c + h + 1, M.shape[1])
    out[:, lo - (c - h):hi - (c - h)] = M[:, lo:hi]
    return out


def saliency(a) -> None:
    from . import adapters
    L = select_labels(N_PER_CLASS, a.seed)
    tag(f"W48: {len(L)} labels ({L.cls.value_counts().to_dict()})")
    rows, frows, prof_rows, trow = [], [], [], []
    avg = {}
    for m in ("nave", "whalevad"):
        ad = adapters.load(m, a.device)
        for i, r in enumerate(L.itertuples()):
            x, box = label_clip(r)
            M, s = saliency_map(ad, x, box)
            prof, ratio = band_profile(M, box)
            P = common.power_db(x)
            near, inbox = region(box, M.shape[1])
            Mn = M / max(M[:, near].sum(), 1e-30)
            key = (m, r.cls)
            if key not in avg:
                nw = 2 * int(round(WIN_S / common.GRID_HOP_S)) + 1
                avg[key] = [np.zeros((129, nw)), np.zeros((129, nw)), 0]
            avg[key][0] += centred_window(Mn, box)
            avg[key][1] += centred_window(P - np.median(P, axis=1, keepdims=True), box)
            avg[key][2] += 1
            prof_rows.append(pd.DataFrame({"model": m, "label_id": int(r.label_id), "cls": r.cls, "freq": GRID_FREQS,
                                           "rel": prof}))
            xs = np.stack([x, flatten(x, Z_BAND, box), flatten(x, CTRL_BAND, box)])
            sc = ad.score(to_t(xs, ad), box)
            rows.append({"model": m, "label_id": int(r.label_id), "cls": r.cls, "dataset": r.dataset,
                         "snr_db": float(r.snr_db), "score": s, "ratio_24_28": ratio})
            frows.append({"model": m, "label_id": int(r.label_id), "cls": r.cls, "dataset": r.dataset,
                          "score_orig": float(sc[0]), "score_flat_z": float(sc[1]), "score_flat_ctrl": float(sc[2]),
                          "drop_z": float((sc[0] - sc[1]) / max(sc[0], 1e-6)),
                          "drop_ctrl": float((sc[0] - sc[2]) / max(sc[0], 1e-6))})
            if i % 20 == 0:
                tag(f"W48 {m}: {i + 1}/{len(L)}")
        bgs = background_pool(N_BG, CLIP_S, a.seed)
        for j, bg in enumerate(bgs):
            xs = [bg]
            for kind in ("26 Hz tone", "102 Hz tone"):
                sig, lo, hi = stimulus(kind)
                xs.append(insert(bg, sig, lo, hi, 10.0))
            with torch.no_grad():
                p = ad.probs(to_t(np.stack(xs), ad)).float().cpu().numpy()
            c, w = p.shape[1] // 2, int(POOL_S / FRAME_HOP_S)
            v = p[:, c - w:c + w].mean(1)
            for k, cls in enumerate(CLASSES):
                trow.append({"model": m, "bg": j, "output": cls, "none": float(v[0, k]), "tone_26": float(v[1, k]),
                             "tone_102": float(v[2, k])})
    S, F, T = pd.DataFrame(rows), pd.DataFrame(frows), pd.DataFrame(trow)
    T["rise_26"], T["rise_102"] = T.tone_26 - T.none, T.tone_102 - T.none
    common.save_table(S, "lecture_saliency")
    common.save_table(F, "lecture_flatten")
    common.save_table(T, "lecture_tone")
    common.save_table(pd.concat(prof_rows, ignore_index=True), "lecture_saliency_profile")
    ex = S[(S.model == "nave") & (S.cls == "d")].sort_values("score", ascending=False).head(3)
    store = {}
    for (m, c), (Ms, Ps, k) in avg.items():
        store[f"avg_sal|{m}|{c}"] = (Ms / max(k, 1)).astype(np.float32)
        store[f"avg_spec|{m}|{c}"] = (Ps / max(k, 1)).astype(np.float32)
    ad = adapters.load("nave", a.device)
    for n_, r in enumerate(L.set_index("label_id").loc[ex.label_id].reset_index().itertuples()):
        x, box = label_clip(r)
        M, _ = saliency_map(ad, x, box)
        store[f"ex{n_}|spec"] = centred_window(common.power_db(x), box).astype(np.float16)
        store[f"ex{n_}|sal"] = centred_window(M, box).astype(np.float32)
        store[f"ex{n_}|box"] = np.array([box.t0 - box.centre, box.t1 - box.centre, box.f0, box.f1], np.float32)
        store[f"ex{n_}|meta"] = np.array([f"{r.dataset}  SNR {r.snr_db:.0f} dB"])
    common.ensure(OUT)
    np.savez_compressed(OUT / "saliency.npz", **store)
    report_saliency(S, F, T)


def report_saliency(S, F, T) -> None:
    from scipy.stats import wilcoxon
    pd.set_option("display.width", 200)
    tag("W48 median saliency ratio 24-28 Hz:\n" + S.pivot_table(index="cls", columns="model", values="ratio_24_28",
                                                                  aggfunc="median").round(2).to_string())
    for m in ("nave", "whalevad"):
        for c in CLASSES:
            d = F[(F.model == m) & (F.cls == c)]
            if len(d) < 5:
                continue
            p = wilcoxon(d.drop_z, d.drop_ctrl, alternative="greater").pvalue
            tag(f"W48 flatten {m} {c}: median drop 24-28 Hz {d.drop_z.median():.3f}, 100-104 Hz {d.drop_ctrl.median():.3f}, "
                f"p {p:.2g} (n {len(d)})")
        t = T[T.model == m]
        for c in CLASSES:
            u = t[t.output == c]
            tag(f"W48 tones {m}, {c} output: none {u.none.median():.3f}, +26 Hz {u.tone_26.median():.3f}, "
                f"+102 Hz {u.tone_102.median():.3f}; median paired difference {(u.rise_26 - u.rise_102).median():.3f}")
    s = S[(S.model == "nave") & (S.cls == "d")].ratio_24_28.median()
    f = F[(F.model == "nave") & (F.cls == "d")]
    t = T[(T.model == "nave") & (T.output == "d")]
    tag(f"W48 NAVE D: (a) saliency ratio {s:.2f} (2 or more); (b) flatten drop {f.drop_z.median():.3f} vs "
        f"{f.drop_ctrl.median():.3f}, p {wilcoxon(f.drop_z, f.drop_ctrl, alternative='greater').pvalue:.2g} "
        f"(below 0.05); (c) tone rise 26 Hz minus 102 Hz {(t.rise_26 - t.rise_102).median():.4f} (above 0)")


# =============================================================================== W49 TCAV

def run_layers(ad, feat: torch.Tensor, grad: bool) -> tuple[torch.Tensor, dict]:
    got: dict = {}
    hooks = []
    net = ad.net

    def keep(name):
        def h(_m, _i, out):
            if grad:
                out.retain_grad()
            got[name] = out
        return h
    if ad.kind == "nave":
        for i, blk in enumerate(net.blocks):
            hooks.append(blk.register_forward_hook(keep(f"block{i + 1}")))
    else:
        hooks.append(net.feat_proj.register_forward_hook(keep("proj")))

        def pre(_m, inp):
            if grad:
                inp[0].retain_grad()
            got["lstm2"] = inp[0]
        hooks.append(net.classifier.register_forward_pre_hook(pre))
    try:
        p = ad.head(feat)
    finally:
        for h in hooks:
            h.remove()
    return p, {k: got[k] for k in LAYERS[ad.kind] if k in got}


def pooled(ad, xs: list[np.ndarray], batch: int = 8) -> dict[str, np.ndarray]:
    out: dict[str, list] = {}
    for i in range(0, len(xs), batch):
        X = to_t(np.stack(xs[i:i + batch]), ad)
        with torch.no_grad():
            _, acts = run_layers(ad, ad.features(X, 0, X.shape[1]), grad=False)
        for k, A in acts.items():
            T = A.shape[1]
            w = int(round(POOL_S / (ad.seg_s / T)))
            out.setdefault(k, []).append(A[:, T // 2 - w:T // 2 + w].mean(1).float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def class_gradients(ad, L: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    from .attribution import grad_mode
    out: dict[str, dict[str, list]] = {}
    for r in L.itertuples():
        x, box = label_clip(r, ad.seg_s, ad.seg_s / 2)
        X = to_t(x, ad)
        feat = ad.features(X, 0, X.shape[1]).detach().requires_grad_(True)
        with grad_mode(ad):
            p, acts = run_layers(ad, feat, grad=True)
            f0, f1 = frame_span(box, p.shape[1])
            s = p[:, f0:f1, box.ci].mean(1).clamp(1e-6, 1 - 1e-6)
            (torch.log(s) - torch.log1p(-s)).sum().backward()
        for k, A in acts.items():
            T = A.shape[1]
            a0, a1 = int(f0 * T / p.shape[1]), max(int(np.ceil(f1 * T / p.shape[1])), int(f0 * T / p.shape[1]) + 1)
            out.setdefault(r.cls, {}).setdefault(k, []).append(A.grad[0, a0:a1].sum(0).float().cpu().numpy())
    return {c: {k: np.stack(v) for k, v in d.items()} for c, d in out.items()}


def cav(A: np.ndarray, B: np.ndarray, seed: int) -> np.ndarray:
    """Normal of a logistic regression on the raw activations (Kim et al.), one global scale for the solver.
    (The first run of 23.11.2026 standardised every channel and divided the normal by the channel sd, so the
    constant channels, sd 0, dominated every CAV; fixed before the re-run.)"""
    from sklearn.linear_model import LogisticRegression
    X = np.vstack([A, B])
    y = np.r_[np.ones(len(A)), np.zeros(len(B))]
    w = LogisticRegression(C=1.0, max_iter=5000, random_state=seed).fit(X / max(float(X.std()), 1e-12), y).coef_[0]
    return w / max(np.linalg.norm(w), 1e-12)


def tcav(a) -> None:
    from scipy.stats import ttest_ind
    from . import adapters
    rng = np.random.default_rng(a.seed)
    rows = []
    for m in ("nave", "whalevad"):
        ad = adapters.load(m, a.device)
        n_bg = N_CONCEPT * (len(CONCEPTS) + N_RANDOM)
        pool = background_pool(min(n_bg, 120), ad.seg_s, a.seed)
        pick = lambda: pool[int(rng.integers(len(pool)))]      # noqa: E731
        sets = {}
        for c in CONCEPTS:
            sig, lo, hi = stimulus(c)
            sets[c] = [insert(pick(), sig, lo, hi, float(rng.uniform(5, 15)), float(rng.uniform(-0.5, 0.5)))
                       for _ in range(N_CONCEPT)]
        for r in range(N_RANDOM):
            sets[f"random{r}"] = [np.roll(pick(), int(rng.integers(-5 * SR, 5 * SR))) for _ in range(N_CONCEPT)]
        acts = {k: pooled(ad, v) for k, v in sets.items()}
        for layer in LAYERS[m]:
            allv = np.vstack([v[layer] for v in acts.values()])
            tag(f"W49 {m} {layer}: {int((allv.std(0) < 1e-6).sum())} of {allv.shape[1]} channels constant")
        tag(f"W49 {m}: activations of {len(sets)} sets")
        L = select_labels(N_TCAV, a.seed, models=(m,))
        G = class_gradients(ad, L)
        tag(f"W49 {m}: gradients of {len(L)} labels")
        for layer in LAYERS[m]:
            for r in range(N_RANDOM):
                vs = {c: cav(acts[c][layer], acts[f"random{r}"][layer], a.seed + r) for c in CONCEPTS}
                vs["random"] = cav(acts[f"random{r}"][layer], acts[f"random{(r + 1) % N_RANDOM}"][layer], a.seed + r)
                for out_c, g in G.items():
                    for c, v in vs.items():
                        rows.append({"model": m, "layer": layer, "output": out_c, "concept": c, "run": r,
                                     "score": float((g[layer] @ v > 0).mean()), "n": len(g[layer])})
    T = pd.DataFrame(rows)
    summ = []
    n_tests = len(CONCEPTS) * len(CLASSES)
    for (m, layer, o, c), g in T[T.concept != "random"].groupby(["model", "layer", "output", "concept"]):
        rnd = T[(T.model == m) & (T.layer == layer) & (T.output == o) & (T.concept == "random")].score
        p = float(ttest_ind(g.score, rnd, equal_var=False).pvalue) if g.score.std() + rnd.std() > 0 else \
            (0.0 if g.score.mean() != rnd.mean() else 1.0)
        summ.append({"model": m, "layer": layer, "output": o, "concept": c, "tcav": float(g.score.mean()),
                     "tcav_sd": float(g.score.std()), "random": float(rnd.mean()), "random_sd": float(rnd.std()),
                     "p": p, "significant": bool(p < 0.05 / n_tests)})
    S = pd.DataFrame(summ)
    common.save_table(T, "lecture_tcav")
    common.save_table(S, "lecture_tcav_summary")
    pd.set_option("display.width", 200)
    for m in S.model.unique():
        last = LAYERS[m][-1]
        tag(f"W49 {m} {last}, TCAV (significant marked *):\n" + S[(S.model == m) & (S.layer == last)].assign(
            v=lambda d: d.tcav.round(2).astype(str) + np.where(d.significant, "*", "")).pivot(
            index="concept", columns="output", values="v").to_string())
    s = S[(S.model == "nave") & (S.layer == "block4")].set_index(["output", "concept"])
    if len(s):
        ok = lambda o, c: bool(s.loc[(o, c), "significant"] and s.loc[(o, c), "tcav"] > 0.5)    # noqa: E731
        own = sum(ok(o, c) for o, c in OWN_CONCEPT.items() if (o, c) in s.index)
        tag(f"W49 NAVE block 4: (a) D x 26 Hz tone {s.loc[('d', '26 Hz tone'), 'tcav']:.2f}, significant "
            f"{s.loc[('d', '26 Hz tone'), 'significant']}; (b) own concept in {own} of 3; (c) D x 102 Hz tone "
            f"{s.loc[('d', '102 Hz tone'), 'tcav']:.2f}, significant {s.loc[('d', '102 Hz tone'), 'significant']}")


# =============================================================================== W50 tree

def tree(a) -> None:
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.tree import DecisionTreeClassifier
    from .xai import FEATURES, label_features
    X = label_features()
    feats = list(FEATURES)
    try:
        gb = common.load_table("xai_shap_cv").set_index("cls").cv_auc
    except Exception:       # noqa: BLE001
        gb = pd.Series(dtype=float)
    nodes, cv = [], []
    for c in CLASSES:
        d = X[X.cls == c].dropna(subset=feats + ["hit_nave"]).reset_index(drop=True)
        y = d.hit_nave.astype(int).to_numpy()
        F = d[feats].to_numpy(dtype=float)
        groups = (d.dataset + "/" + d.filename).to_numpy()
        make = lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=a.seed)   # noqa: E731
        pred = np.zeros(len(d))
        for tr, te in GroupKFold(n_splits=5).split(F, y, groups):
            pred[te] = make().fit(F[tr], y[tr]).predict_proba(F[te])[:, 1]
        auc = float(roc_auc_score(y, pred))
        t = make().fit(F, y).tree_
        cv.append({"cls": c, "n": len(d), "hit_rate": float(y.mean()), "tree_auc": auc,
                   "boosting_auc": float(gb.get(c, np.nan)), "share": auc / float(gb.get(c, np.nan)),
                   "root": feats[t.feature[0]] if t.feature[0] >= 0 else ""})
        depth = np.zeros(t.node_count, int)
        for i in range(t.node_count):
            for ch in (t.children_left[i], t.children_right[i]):
                if ch >= 0:
                    depth[ch] = depth[i] + 1
        for i in range(t.node_count):
            leaf = t.children_left[i] < 0
            nodes.append({"cls": c, "node": i, "depth": int(depth[i]), "leaf": bool(leaf),
                          "feature": "" if leaf else feats[t.feature[i]],
                          "threshold": np.nan if leaf else float(t.threshold[i]),
                          "left": int(t.children_left[i]), "right": int(t.children_right[i]),
                          "n": int(t.n_node_samples[i]), "hit_rate": float(t.value[i][0][1] / t.value[i][0].sum())})
    N, C = pd.DataFrame(nodes), pd.DataFrame(cv)
    common.save_table(N, "lecture_tree")
    common.save_table(C, "lecture_tree_cv")
    pd.set_option("display.width", 200)
    tag("W50:\n" + C.round(3).to_string(index=False))
    tag(f"W50: (a) tree reaches 90 % of the boosting AUC in {(C.share >= 0.9).sum()} of 3; (b) first split on SNR in "
        f"{(C.root == 'snr_db').sum()} of 3")


# =============================================================================== W51 neighbours

def neighbours(a) -> None:
    from . import events
    from .atlas import thumb
    try:
        ev = events.load().set_index("event_id")
        E = common.load_table("evidence")
        N = common.load_table("nbr_neighbours")
        It = common.load_table("nbr_items").set_index("item_id")
    except Exception as e:      # noqa: BLE001
        tag(f"W51 skipped: {e}")
        return
    sc = E[(E.model == "nave") & (E.variant == "orig")].groupby("event_id").score_orig.first()
    fa = ev[ev.category.isin(["fa_shared", "fa_only_nave"])].copy()
    fa["score"] = sc.reindex(fa.index)
    rows, store = [], {}
    for c in CLASSES:
        f = fa[fa.cls == c].dropna(subset=["score"]).sort_values("score", ascending=False)
        if f.empty:
            continue
        eid = f.index[0]
        e = ev.loc[eid]
        store[f"{c}|event"] = thumb(e.split, e.dataset, e.filename, 0.5 * (e.start_s + e.end_s))
        rows.append({"cls": c, "event_id": eid, "role": "event", "rank": 0, "kind": "false alarm", "item_cls": c,
                     "fine": "", "dataset": e.dataset, "sim": 1.0, "score": float(f.score.iloc[0]),
                     "dur": float(e.end_s - e.start_s)})
        nb = N[(N.model == "nave") & (N.event_id == eid)].sort_values("rank").head(4)
        for r in nb.itertuples():
            it = It.loc[r.item_id]
            store[f"{c}|n{int(r.rank)}"] = thumb(it.split, it.dataset, it.filename, 0.5 * (it.start_s + it.end_s))
            rows.append({"cls": c, "event_id": eid, "role": "neighbour", "rank": int(r.rank), "kind": r.kind,
                         "item_cls": r.cls, "fine": r.fine, "dataset": r.dataset, "sim": float(r.sim), "score": np.nan,
                         "dur": float(it.end_s - it.start_s)})
    common.ensure(OUT)
    np.savez_compressed(OUT / "neighbours.npz", **store)
    T = pd.DataFrame(rows)
    common.save_table(T, "lecture_neighbours")
    tag("W51:\n" + T.to_string(index=False))


# =============================================================================== W52 depth

DEPTH_ORDER = {"nave": ("stem", "proj", "block1", "block2", "block3", "block4"),
               "whalevad": ("stem", "proj", "lstm1", "lstm2"), "yolo": ("b3", "b4", "b5psa", "n3", "n4", "n5")}


def depth(a) -> None:
    from scipy.linalg import orthogonal_procrustes
    from sklearn.metrics import silhouette_samples
    f = common.ROOT / "represent" / "items.parquet"
    if not f.exists():
        tag(f"W52 skipped: {f} missing")
        return
    it = pd.read_parquet(f)
    P = common.load_table("represent_proj")
    rows, store = [], {}
    for m, order in DEPTH_ORDER.items():
        Pm = P[P.model == m]
        ds = [d for d in order if d in set(Pm.depth)]
        if not ds:
            continue
        ids = np.sort(Pm.item_id.unique())
        meta = it.set_index("item_id").reindex(ids) if "item_id" in it.columns else it.reindex(ids)
        Z = []
        for d in ds:
            q = Pm[Pm.depth == d].set_index("item_id").reindex(ids)[["x", "y"]].to_numpy()
            q = q - q.mean(0)
            Z.append(q / np.sqrt((q ** 2).sum(1).mean()))
        ref = Z[-1]
        Z = [z @ orthogonal_procrustes(z, ref)[0] for z in Z]
        lab = (meta.kind == "label").to_numpy() & meta.cls.isin(CLASSES).to_numpy()
        y = meta.cls.to_numpy()[lab]
        for d, z in zip(ds, Z):
            s = silhouette_samples(z[lab], y)
            rows.append({"model": m, "depth": d, "silhouette": float(s.mean()),
                         **{f"sil_{c}": float(s[y == c].mean()) for c in CLASSES}})
        store[f"{m}|xy"] = np.stack(Z).astype(np.float32)
        store[f"{m}|depths"] = np.array(ds)
        store[f"{m}|cls"] = np.where(meta.kind.to_numpy() == "label", meta.cls.fillna("").to_numpy(), "background")
    common.ensure(OUT)
    np.savez_compressed(OUT / "depth.npz", **store)
    T = pd.DataFrame(rows)
    common.save_table(T, "lecture_depth")
    tag("W52:\n" + T.round(3).to_string(index=False))
    ok = [m for m, g in T.groupby("model") if g.silhouette.iloc[-1] > g.silhouette.iloc[0]]
    n = T[(T.model == "nave") & T.depth.isin(["block1", "block2"])]
    low = [r.depth for r in n.itertuples() if r.sil_d < min(r.sil_bmabz, r.sil_bp)]
    tag(f"W52: (a) last depth above first for {ok}; (b) NAVE D lowest at {low} (block1 and block2 registered)")


# =============================================================================== main

# =============================================================================== W53, W54 YOLO

GRADCAM_LAYER = "n3"
DREAM_HALF_S, DREAM_JITTER_S = 6.0, 0.5


def yolo_maps(ad, x: np.ndarray, box: Box, cam: bool = False) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None]:
    """Vanilla gradient |d score / d image| (summed over channels) and optionally Grad-CAM on GRADCAM_LAYER, both
    summed over the windows holding the call and mapped onto the shared grid; also the pixels per grid cell."""
    from .adapters import YOLO_LAYERS
    from .attribution import bin_image_map
    n_t = len(x) // HOP + 1
    M, cnt = np.zeros((129, n_t)), np.zeros((129, n_t))
    C = np.zeros((129, n_t)) if cam else None
    best = 0.0
    for w0 in ad.windows_for(box, len(x)):
        img = ad.to_input([ad.image(x, w0)]).requires_grad_(True)
        got, hook = {}, None
        if cam:
            def h(_m, _i, out):
                got["A"] = out
            hook = ad.net.model[YOLO_LAYERS[GRADCAM_LAYER]].register_forward_hook(h)
        try:
            sc = ad.window_score(ad.raw(img), box, w0).sum()
            grads = torch.autograd.grad(sc, [img] + ([got["A"]] if cam else []))     # only the needed part of the graph
        finally:
            if hook is not None:
                hook.remove()
        g = grads[0][0].abs().sum(0).float().cpu().numpy()
        M += bin_image_map(ad, g, w0, n_t)
        cnt += bin_image_map(ad, np.ones_like(g), w0, n_t)
        best = max(best, float(sc))
        if cam:
            A, G = got["A"].detach(), grads[1]
            m = torch.relu((G.mean(dim=(2, 3), keepdim=True) * A).sum(1))[0]
            m = torch.nn.functional.interpolate(m[None, None], size=(ad.lb["H"], ad.lb["W"]), mode="bilinear",
                                                align_corners=False)[0, 0]
            C += bin_image_map(ad, m.detach().float().cpu().numpy(), w0, n_t)
    return M, cnt, best, C


def density(M: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    return np.where(cnt > 0, M / np.maximum(cnt, 1), np.nan)


def band_profile_nan(M: np.ndarray, box: Box) -> tuple[np.ndarray, float]:
    """band_profile for maps with uncovered cells (NaN)."""
    near, inbox = region(box, M.shape[1])
    keep = np.zeros_like(inbox)
    keep[:, near] = True
    keep &= ~inbox & np.isfinite(M)
    prof = np.where(keep, np.nan_to_num(M), 0).sum(1) / np.maximum(keep.sum(1), 1)
    f = GRID_FREQS
    ref = (f >= 5) & (f <= 120) & ~((f >= 22) & (f <= 30))
    base = float(np.median(prof[ref]))
    zb = (f >= Z_BAND[0]) & (f <= Z_BAND[1])
    return prof / max(base, 1e-30), float(prof[zb].mean() / max(base, 1e-30))


def yolo_saliency(a) -> None:
    from . import adapters
    ad = adapters.load("yolo", a.device, test=a.test)
    L = select_labels(N_PER_CLASS, a.seed, models=("yolo",))
    tag(f"W53: {len(L)} labels ({L.cls.value_counts().to_dict()})")
    rows, frows, prof_rows, trow, avg = [], [], [], [], {}
    nw = 2 * int(round(WIN_S / common.GRID_HOP_S)) + 1
    for i, r in enumerate(L.itertuples()):
        x, box = label_clip(r)
        M, cnt, s, _ = yolo_maps(ad, x, box)
        D = density(M, cnt)
        prof, ratio = band_profile_nan(D, box)
        near, _ = region(box, D.shape[1])
        Dn = np.nan_to_num(D) / max(float(np.nansum(D[:, near])), 1e-30)
        acc = avg.setdefault(r.cls, [np.zeros((129, nw)), 0])
        acc[0] += centred_window(Dn, box)
        acc[1] += 1
        prof_rows.append(pd.DataFrame({"model": "yolo", "label_id": int(r.label_id), "cls": r.cls, "freq": GRID_FREQS,
                                       "rel": prof}))
        sc = ad.score(np.stack([x, flatten(x, Z_BAND, box), flatten(x, CTRL_BAND, box)]).astype(np.float32), box)
        rows.append({"model": "yolo", "label_id": int(r.label_id), "cls": r.cls, "dataset": r.dataset,
                     "snr_db": float(r.snr_db), "score": s, "ratio_24_28": ratio})
        frows.append({"model": "yolo", "label_id": int(r.label_id), "cls": r.cls, "dataset": r.dataset,
                      "score_orig": float(sc[0]), "score_flat_z": float(sc[1]), "score_flat_ctrl": float(sc[2]),
                      "drop_z": float((sc[0] - sc[1]) / max(sc[0], 1e-6)),
                      "drop_ctrl": float((sc[0] - sc[2]) / max(sc[0], 1e-6))})
        if i % 20 == 0:
            tag(f"W53: {i + 1}/{len(L)}")
    c = CLIP_S / 2
    for j, bg in enumerate(background_pool(N_BG, CLIP_S, a.seed)):
        xs = [bg]
        for kind in ("26 Hz tone", "102 Hz tone"):
            sig, lo, hi = stimulus(kind)
            xs.append(insert(bg, sig, lo, hi, 10.0))
        X = np.stack(xs).astype(np.float32)
        for k, cls in enumerate(CLASSES):
            v = ad.score(X, Box(c - TONE_S / 2, c + TONE_S / 2, 0.0, 125.0, cls))
            trow.append({"model": "yolo", "bg": j, "output": cls, "none": float(v[0]), "tone_26": float(v[1]),
                         "tone_102": float(v[2])})
    S, F, T = pd.DataFrame(rows), pd.DataFrame(frows), pd.DataFrame(trow)
    T["rise_26"], T["rise_102"] = T.tone_26 - T.none, T.tone_102 - T.none
    common.save_table(S, "lecture_saliency_yolo")
    common.save_table(F, "lecture_flatten_yolo")
    common.save_table(T, "lecture_tone_yolo")
    common.save_table(pd.concat(prof_rows, ignore_index=True), "lecture_saliency_profile_yolo")
    store = {f"avg_sal|yolo|{k}": (v[0] / max(v[1], 1)).astype(np.float32) for k, v in avg.items()}
    ex = S[S.cls == "d"].sort_values("score", ascending=False).head(3)
    for n_, r in enumerate(L.set_index("label_id").loc[ex.label_id].reset_index().itertuples()):
        x, box = label_clip(r)
        M, cnt, _, C = yolo_maps(ad, x, box, cam=True)
        store[f"ex{n_}|spec"] = centred_window(common.power_db(x), box).astype(np.float16)
        store[f"ex{n_}|sal"] = centred_window(np.nan_to_num(density(M, cnt)), box).astype(np.float32)
        store[f"ex{n_}|cam"] = centred_window(np.nan_to_num(density(C, cnt)), box).astype(np.float32)
        store[f"ex{n_}|box"] = np.array([box.t0 - box.centre, box.t1 - box.centre, box.f0, box.f1], np.float32)
        store[f"ex{n_}|meta"] = np.array([f"{r.dataset}  SNR {r.snr_db:.0f} dB"])
    common.ensure(OUT)
    np.savez_compressed(OUT / "saliency_yolo.npz", **store)
    from scipy.stats import wilcoxon
    tag("W53 median saliency ratio 24-28 Hz: " + S.groupby("cls").ratio_24_28.median().round(2).to_dict().__repr__())
    for cls in CLASSES:
        d = F[F.cls == cls]
        u = T[T.output == cls]
        p = wilcoxon(d.drop_z, d.drop_ctrl, alternative="greater").pvalue if len(d) >= 5 else np.nan
        tag(f"W53 {cls}: flatten drop {d.drop_z.median():.3f} vs {d.drop_ctrl.median():.3f} (p {p:.2g}, n {len(d)}); "
            f"tones none {u.none.median():.3f}, +26 Hz {u.tone_26.median():.3f}, +102 Hz {u.tone_102.median():.3f}")
    d, u = F[F.cls == "d"], T[T.output == "d"]
    if len(d) >= 5:
        tag(f"W53 YOLO D: (a) ratio {S[S.cls == 'd'].ratio_24_28.median():.2f} (2 or more); (b) p "
            f"{wilcoxon(d.drop_z, d.drop_ctrl, alternative='greater').pvalue:.2g} (below 0.05); (c) tone difference "
            f"{(u.rise_26 - u.rise_102).median():.4f} (above 0)")


def yolo_dream(a) -> None:
    from . import adapters
    ad = adapters.load("yolo", a.device, test=a.test)
    rng = np.random.default_rng(a.seed)
    bgs = background_pool(4, ad.WIN_S, a.seed)
    imgs = ad.to_input([ad.image(b, 0.0) for b in bgs])
    t = np.arange(len(bgs[0])) / SR
    loud = bgs[0] + 20 * float(np.std(bgs[0])) * np.sin(2 * np.pi * 60 * t)
    r60 = int(round((1 - 60 / ad.F_TOP) * (ad.img_h - 1)))
    polarity = float(np.sign(ad.image(loud, 0.0)[r60].astype(float).mean() - ad.image(bgs[0], 0.0)[r60].astype(float).mean())
                     or 1.0)
    H, W, top, left, nh, nwp = ad.lb["H"], ad.lb["W"], ad.lb["top"], ad.lb["left"], ad.lb["nh"], ad.lb["nw"]
    mid = ad.WIN_S / 2
    c0, c1 = int(round(ad.x_pixels(mid - DREAM_HALF_S, 0.0))), int(round(ad.x_pixels(mid + DREAM_HALF_S, 0.0)))
    mask = torch.zeros(H, W, device=imgs.device)
    mask[top:top + nh, c0:c1] = torch.hann_window(c1 - c0, periodic=False, device=imgs.device)[None]
    jit = int(round(DREAM_JITTER_S / ad.WIN_S * nwp))
    var = float(imgs.var())
    durs = common.load_table("labels_wide_loso", phase=1).groupby("cls").duration.median()
    freq = ad.pixel_freq(np.arange(top, top + nh) + 0.5)
    times = ad.pixel_time(np.arange(left, left + nwp) + 0.5, 0.0)
    rows, store = [], {"polarity": np.array(polarity), "freq": freq.astype(np.float32),
                       "times": (times - mid).astype(np.float32)}

    def scores(x, cls):
        d_ = float(durs.get(cls, 2.0))
        return ad.window_score(ad.raw(x), Box(mid - d_ / 2, mid + d_ / 2, 0.0, ad.F_TOP, cls), 0.0)
    for cls in CLASSES:
        dur = float(durs.get(cls, 2.0))
        d = torch.zeros(H, W, device=imgs.device, requires_grad=True)
        opt = torch.optim.Adam([d], lr=0.02 * float(imgs.std()))
        hist = []
        for step in range(a.steps):
            j = int(rng.integers(-jit, jit + 1))
            x = imgs + torch.roll(d * mask, j, dims=1)[None, None]
            x = x + (x.clamp(0, 1) - x).detach()
            js = j / nwp * ad.WIN_S
            s = ad.window_score(ad.raw(x), Box(mid - dur / 2 + js, mid + dur / 2 + js, 0.0, ad.F_TOP, cls), 0.0)
            obj = torch.log(s + 1e-6).mean()
            loss = -obj + a.lam * (d * mask).pow(2).mean() / var
            opt.zero_grad()
            d.grad, = torch.autograd.grad(loss, [d])     # not backward(): the fused YOLO weights keep a graph
            opt.step()
            if step % 50 == 0 or step == a.steps - 1:
                hist.append(float(obj))
        change = (d * mask).detach()
        with torch.no_grad():
            after = (imgs + change[None, None]).clamp(0, 1)
            p0 = {c: float(scores(imgs, c).mean()) for c in CLASSES}
            p1 = {c: float(scores(after, c).mean()) for c in CLASSES}
        crop = change[top:top + nh, left:left + nwp].float().cpu().numpy()
        louder = np.clip(polarity * crop, 0, None)
        band = (freq >= 5) & (freq <= 120)
        P = louder[band]
        f = freq[band]
        tot = max(float(P.sum()), 1e-30)
        first, second = times < mid, times >= mid
        cen = lambda Q: float((Q.sum(1) * f).sum() / max(float(Q.sum()), 1e-30))     # noqa: E731
        rows.append({"model": "yolo", "target": f"output {cls}", "objective_start": hist[0], "objective_end": hist[-1],
                     **{f"p_before_{c}": p0[c] for c in CLASSES}, **{f"p_after_{c}": p1[c] for c in CLASSES},
                     "share_24_28": float(P[(f >= 24) & (f <= 28)].sum() / tot),
                     "share_15_30": float(P[(f >= 15) & (f <= 30)].sum() / tot),
                     "centroid_first": cen(P[:, first]), "centroid_second": cen(P[:, second]),
                     "pixel_rms": float(np.sqrt(np.mean(crop ** 2)))})
        store[f"change|{cls}"] = (polarity * crop).astype(np.float16)
        tag(f"W54 {cls}: objective {hist[0]:.2f} -> {hist[-1]:.2f}; score {p0[cls]:.3f} -> {p1[cls]:.3f}; "
            f"share 24-28 Hz {rows[-1]['share_24_28']:.2f}, 15-30 Hz {rows[-1]['share_15_30']:.2f}, centroid "
            f"{rows[-1]['centroid_first']:.0f} -> {rows[-1]['centroid_second']:.0f} Hz")
    common.ensure(OUT)
    np.savez_compressed(OUT / "yolo_dream.npz", **store)
    T = pd.DataFrame(rows).set_index("target")
    common.save_table(T.reset_index(), "lecture_yolo_dream")
    tag(f"W54 YOLO (louder = {'brighter' if polarity > 0 else 'darker'} pixels): (a) Z share 24-28 Hz "
        f"{T.loc['output bmabz', 'share_24_28']:.2f} (0.5 or more); (b) D centroid {T.loc['output d', 'centroid_first']:.0f}"
        f" -> {T.loc['output d', 'centroid_second']:.0f} Hz (falling); (c) fin share 15-30 Hz "
        f"{T.loc['output bp', 'share_15_30']:.2f} (0.5 or more)")


# =============================================================================== W55 missed D-calls, agreement

N_MISS, N_COMMON = 60, 40
MODELS3 = ("nave", "whalevad", "yolo")
FRONT = {"nave": {"last": "stem", "first": "stem.filterbank"},
         "whalevad": {"last": "cnn_blocks", "first": "cnn_blocks.0.0"},
         "yolo": {"last": "n3", "first": "b3"}}
AGREE_SIGMA = (1.0, 2.0)


def d_call_sets(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The D-calls of W55 (unique rows) and their memberships (set, owner model, pair)."""
    from . import events
    W = common.load_table("labels_wide_loso", phase=1)
    W = W[W.cls == "d"].copy()
    durs = events.file_durations()
    W["centre"] = 0.5 * (W.start_s + W.end_s)
    fd = np.array([durs.get((d, f), 0.0) for d, f in zip(W.dataset, W.filename)])
    W = W[(W.centre - CENTRE_S >= 0) & (W.centre + CENTRE_S <= fd)].copy()
    W["split"] = [paths.split_of_site(d) for d in W.dataset]
    for m in MODELS3:
        W[f"hit_{m}"] = W[f"hit_{m}"].fillna(False).astype(bool) if f"hit_{m}" in W else False

    def spread(D, n):
        D = D.sample(frac=1.0, random_state=seed)
        D = D.assign(k=D.groupby("dataset").cumcount()).sort_values("k")
        return D.head(n)
    mem = []
    for m in MODELS3:
        miss = spread(W[~W[f"hit_{m}"]], N_MISS)
        pool = W[W[f"hit_{m}"]].copy()
        for i, r in enumerate(miss.itertuples()):
            mem.append({"label_id": int(r.label_id), "set": "pair_miss", "owner": m, "pair": i})
            if pool.empty:
                continue
            j = (pool.snr_db - r.snr_db).abs().idxmin()
            mem.append({"label_id": int(pool.loc[j, "label_id"]), "set": "pair_hit", "owner": m, "pair": i})
            pool = pool.drop(index=j)
    hit_all = W.hit_nave & W.hit_whalevad & W.hit_yolo
    miss_all = ~W.hit_nave & ~W.hit_whalevad & ~W.hit_yolo
    for name, sel in (("hit_all", hit_all), ("miss_all", miss_all)):
        for r in spread(W[sel], N_COMMON).itertuples():
            mem.append({"label_id": int(r.label_id), "set": name, "owner": "all", "pair": -1})
    M = pd.DataFrame(mem)
    calls = W[W.label_id.isin(M.label_id)].drop_duplicates("label_id").reset_index(drop=True)
    return calls, M


def grad_cam(A: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Grad-CAM of one layer output (1, C, F', T') with its gradient: relu(sum_c mean(G_c) A_c), (F', T')."""
    return torch.relu((G.mean(dim=(2, 3), keepdim=True) * A).sum(1))[0]


def frame_maps(ad, x: np.ndarray, box: Box) -> tuple[np.ndarray, dict, float]:
    """Input gradient (as W48) and Grad-CAM at the FRONT layers, all on the shared grid, divided by the frames
    per grid cell (overlapping tiles)."""
    from .attribution import bin_frame_map, grad_mode
    X = to_t(x, ad)
    tiles = ad.tiles(X.shape[1])
    feats = [ad.features(X, s, e).detach().requires_grad_(True) for s, e in tiles]
    names = list(FRONT[ad.kind])
    acts: dict = {n: [] for n in names}
    hooks = [ad.net.get_submodule(FRONT[ad.kind][n]).register_forward_hook(lambda _m, _i, o, n=n: acts[n].append(o))
             for n in names]
    try:
        with grad_mode(ad):
            score = ad.score_from_features(list(zip([s for s, _ in tiles], feats)), box).sum()
            flat = [a for n in names for a in acts[n]]
            grads = torch.autograd.grad(score, feats + flat)
    finally:
        for h in hooks:
            h.remove()
    n_t = X.shape[1] // HOP + 1
    M, cnt = np.zeros((129, n_t)), np.zeros((129, n_t))
    C = {n: np.zeros((129, n_t)) for n in names}
    gi = {}
    pos = len(feats)
    for n in names:
        gi[n] = grads[pos:pos + len(acts[n])]
        pos += len(acts[n])
    for k, ((s, _), f) in enumerate(zip(tiles, feats)):
        a = grads[k][0].abs().sum(0).float().cpu().numpy()
        if ad.kind == "whalevad":
            a = a.T
        times, _ = ad.feature_axes(f, s)
        M += bin_frame_map(a, times, n_t)
        cnt += bin_frame_map(np.ones_like(a), times, n_t)
        for n in names:
            cam = grad_cam(acts[n][k].detach(), gi[n][k])
            if cam.shape[0] > cam.shape[1]:
                cam = cam.T
            cam = torch.nn.functional.interpolate(cam[None, None].float(), size=(129, len(times)), mode="bilinear",
                                                  align_corners=False)[0, 0]
            C[n] += bin_frame_map(cam.cpu().numpy(), times, n_t)
    return M / np.maximum(cnt, 1), {n: v / np.maximum(cnt, 1) for n, v in C.items()}, float(score.detach())


def yolo_front_maps(ad, x: np.ndarray, box: Box) -> tuple[np.ndarray, dict, float]:
    """YOLO's input gradient (as W53) and Grad-CAM at the FRONT layers, as densities on the shared grid."""
    from .adapters import YOLO_LAYERS
    from .attribution import bin_image_map
    n_t = len(x) // HOP + 1
    names = list(FRONT["yolo"])
    M, cnt = np.zeros((129, n_t)), np.zeros((129, n_t))
    C = {n: np.zeros((129, n_t)) for n in names}
    best = 0.0
    for w0 in ad.windows_for(box, len(x)):
        img = ad.to_input([ad.image(x, w0)]).requires_grad_(True)
        got: dict = {}
        hooks = [ad.net.model[YOLO_LAYERS[FRONT["yolo"][n]]].register_forward_hook(
            lambda _m, _i, o, n=n: got.__setitem__(n, o)) for n in names]
        try:
            sc = ad.window_score(ad.raw(img), box, w0).sum()
            grads = torch.autograd.grad(sc, [img] + [got[n] for n in names])
        finally:
            for h in hooks:
                h.remove()
        g = grads[0][0].abs().sum(0).float().cpu().numpy()
        M += bin_image_map(ad, g, w0, n_t)
        cnt += bin_image_map(ad, np.ones_like(g), w0, n_t)
        best = max(best, float(sc.detach()))
        for k, n in enumerate(names):
            cam = grad_cam(got[n].detach(), grads[1 + k])
            cam = torch.nn.functional.interpolate(cam[None, None], size=(ad.lb["H"], ad.lb["W"]), mode="bilinear",
                                                  align_corners=False)[0, 0]
            C[n] += bin_image_map(ad, cam.float().cpu().numpy(), w0, n_t)
    return (np.nan_to_num(density(M, cnt)), {n: np.nan_to_num(density(v, cnt)) for n, v in C.items()}, best)


def crop(M: np.ndarray, box: Box) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    near, inbox = region(box, M.shape[1])
    fsel = (GRID_FREQS >= 3) & (GRID_FREQS <= 100)
    zb = ((GRID_FREQS >= Z_BAND[0]) & (GRID_FREQS <= Z_BAND[1]))[fsel]
    R = np.nan_to_num(M[np.ix_(fsel, near)])
    ib = inbox[np.ix_(fsel, near)]
    return R, ib, zb[:, None] & ~ib


def call_metrics(M: np.ndarray, box: Box, prefix: str = "") -> dict:
    R, ib, zb = crop(M, box)
    tot = max(float(R.sum()), 1e-30)
    sb, sz = float(R[ib].sum() / tot), float(R[zb].sum() / tot)
    return {f"{prefix}total": tot, f"{prefix}share_box": sb, f"{prefix}share_z": sz,
            f"{prefix}share_rest": 1 - sb - sz, f"{prefix}area_box": float(ib.mean())}


def agreement(A: np.ndarray, B: np.ndarray, box: Box) -> tuple[float, float]:
    from scipy.ndimage import gaussian_filter
    from scipy.stats import spearmanr
    a = gaussian_filter(crop(A, box)[0], AGREE_SIGMA).ravel()
    b = gaussian_filter(crop(B, box)[0], AGREE_SIGMA).ravel()
    rho = float(spearmanr(a, b).correlation) if a.std() > 0 and b.std() > 0 else np.nan
    ta, tb = a >= np.quantile(a, 0.9), b >= np.quantile(b, 0.9)
    return rho, float((ta & tb).sum() / max((ta | tb).sum(), 1))


def misses(a) -> None:
    from . import adapters
    calls, mem = d_call_sets(a.seed)
    tag(f"W55: {len(calls)} D-calls; memberships {mem.groupby(['set', 'owner']).size().to_dict()}")
    ads = {m: adapters.load(m, a.device, test=(a.test and m == "yolo")) for m in MODELS3}
    rows, arows, keep, cw = [], [], {}, {m: {} for m in MODELS3}
    fsel = (GRID_FREQS >= 3) & (GRID_FREQS <= 100)
    pick = {}
    for name in ("hit_all", "miss_all"):
        ids = mem[mem.set == name].label_id
        sub = calls[calls.label_id.isin(ids)]
        if len(sub):
            med = calls[calls.label_id.isin(mem[mem.set == "miss_all"].label_id)].snr_db.median()
            pick[name] = int(sub.loc[(sub.snr_db - (med if np.isfinite(med) else sub.snr_db.median())).abs().idxmin(),
                                     "label_id"])
    for i, r in enumerate(calls.itertuples()):
        x, box = label_clip(r)
        maps = {}
        for m, ad in ads.items():
            Mp, Cs, s = (yolo_front_maps if m == "yolo" else frame_maps)(ad, x, box)
            sc = min(max(s, 1e-6), 1 - 1e-6)
            maps[m] = Mp
            cw[m][int(r.label_id)] = centred_window(Mp, box)[fsel].astype(np.float32)
            met = call_metrics(Mp, box)
            met["total"] /= sc * (1 - sc)
            extra = {}
            for n, Cp in Cs.items():
                fr = call_metrics(Cp, box, f"{n}_")
                extra.update({k: v for k, v in fr.items() if k != f"{n}_total"})
                extra[f"{n}_vs_input"] = agreement(Mp, Cp, box)[0]
                if int(r.label_id) in pick.values():
                    keep[f"{int(r.label_id)}|{m}|cam_{n}"] = centred_window(Cp, box).astype(np.float32)
            rows.append({"label_id": int(r.label_id), "model": m, "dataset": r.dataset, "snr_db": float(r.snr_db),
                         "hit": bool(getattr(r, f"hit_{m}")), "score": s, **met, **extra})
            if int(r.label_id) in pick.values():
                keep[f"{int(r.label_id)}|{m}|sal"] = centred_window(Mp, box).astype(np.float32)
        for u in range(3):
            for v in range(u + 1, 3):
                rho, iou = agreement(maps[MODELS3[u]], maps[MODELS3[v]], box)
                arows.append({"label_id": int(r.label_id), "pair": f"{MODELS3[u]}-{MODELS3[v]}", "spearman": rho,
                              "iou10": iou})
        if int(r.label_id) in pick.values():
            keep[f"{int(r.label_id)}|spec"] = centred_window(common.power_db(x), box).astype(np.float16)
            keep[f"{int(r.label_id)}|box"] = np.array([box.t0 - box.centre, box.t1 - box.centre, box.f0, box.f1],
                                                      np.float32)
            keep[f"{int(r.label_id)}|meta"] = np.array([f"{r.dataset}  SNR {r.snr_db:.0f} dB"])
        if i % 25 == 0:
            tag(f"W55: {i + 1}/{len(calls)}")
    for name, lid in pick.items():
        keep[f"pick|{name}"] = np.array(lid)
    common.ensure(OUT)
    np.savez_compressed(OUT / "misses.npz", **keep)
    from scipy.ndimage import gaussian_filter
    from scipy.stats import spearmanr

    def rho(a, b):
        a, b = gaussian_filter(a, AGREE_SIGMA).ravel(), gaussian_filter(b, AGREE_SIGMA).ravel()
        return float(spearmanr(a, b).correlation) if a.std() > 0 and b.std() > 0 else np.nan
    brows = []
    for name in ("hit_all", "miss_all"):
        ids = [int(i) for i in mem[mem.set == name].label_id]
        for u in range(3):
            for v in range(u + 1, 3):
                for k, i in enumerate(ids):
                    j = ids[(k + 1) % len(ids)]
                    brows.append({"set": name, "pair": f"{MODELS3[u]}-{MODELS3[v]}", "label_id": i,
                                  "same_call": rho(cw[MODELS3[u]][i], cw[MODELS3[v]][i]),
                                  "other_call": rho(cw[MODELS3[u]][i], cw[MODELS3[v]][j]) if j != i else np.nan})
    common.save_table(pd.DataFrame(brows), "lecture_agree_baseline")
    if brows:
        tag("W55 agreement on centred +-10 s windows, same call vs another call of the set (exploratory baseline):\n"
            + pd.DataFrame(brows).groupby(["set", "pair"])[["same_call", "other_call"]].median().round(2).to_string())
    R, A = pd.DataFrame(rows), pd.DataFrame(arows)
    common.save_table(R, "lecture_misses")
    common.save_table(A, "lecture_agree")
    common.save_table(mem, "lecture_misses_sets")
    report_misses(R, A, mem)


def report_misses(R: pd.DataFrame, A: pd.DataFrame, mem: pd.DataFrame) -> None:
    from scipy.stats import wilcoxon
    pd.set_option("display.width", 200)

    def paired(m):
        p = mem[mem.owner == m]
        mi = p[p.set == "pair_miss"].set_index("pair").label_id
        hi = p[p.set == "pair_hit"].set_index("pair").label_id
        idx = mi.index.intersection(hi.index)
        r = R[R.model == m].set_index("label_id")
        return r.loc[mi.loc[idx].to_numpy()].reset_index(), r.loc[hi.loc[idx].to_numpy()].reset_index()

    def w(x, y, alt):
        d = np.asarray(x) - np.asarray(y)
        return float(wilcoxon(x, y, alternative=alt).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan
    out = {}
    for m in MODELS3:
        mi, hi = paired(m)
        if len(mi) < 3:
            continue
        out[m] = (mi, hi)
        tag(f"W55 {m} missed vs SNR-matched found (n {len(mi)}, SNR {mi.snr_db.median():.1f} vs {hi.snr_db.median():.1f} dB): "
            f"box {mi.share_box.median():.2f} vs {hi.share_box.median():.2f}, 24-28 Hz {mi.share_z.median():.2f} vs "
            f"{hi.share_z.median():.2f}, rest {mi.share_rest.median():.2f} vs {hi.share_rest.median():.2f}; total ratio "
            f"{np.median(mi.total.to_numpy() / hi.total.to_numpy()):.2f}")
    if "nave" in out:
        mi, hi = out["nave"]
        tag(f"W55 (a) NAVE: box share paired difference {np.median(mi.share_box.to_numpy() - hi.share_box.to_numpy()):.3f} "
            f"(above -0.05); total ratio {np.median(mi.total.to_numpy() / hi.total.to_numpy()):.2f}, p "
            f"{w(mi.total, hi.total, 'less'):.2g} (below 1, p < 0.05)")
    if "whalevad" in out:
        mi, hi = out["whalevad"]
        tag(f"W55 (b) Whale-VAD: box share {mi.share_box.median():.2f} vs {hi.share_box.median():.2f}, p "
            f"{w(mi.share_box, hi.share_box, 'less'):.2g} (below 0.05)")
    for name in ("hit_all", "miss_all"):
        ids = mem[mem.set == name].label_id
        s = A[A.label_id.isin(ids)].pivot(index="label_id", columns="pair", values="spearman")
        if s.empty:
            continue
        msg = ", ".join(f"{c} {s[c].median():.2f}" for c in s.columns)
        o = A[A.label_id.isin(ids)].groupby("pair").iou10.median().round(2).to_dict()
        tag(f"W55 agreement on {name} (n {len(s)}): Spearman {msg}; top-10 % IoU {o}")
        if name == "hit_all" and {"nave-whalevad", "nave-yolo", "whalevad-yolo"} <= set(s.columns):
            tag(f"W55 (c): NAVE-WVAD > NAVE-YOLO p {w(s['nave-whalevad'], s['nave-yolo'], 'greater'):.2g}, "
                f"> WVAD-YOLO p {w(s['nave-whalevad'], s['whalevad-yolo'], 'greater'):.2g} (both below 0.05)")
    tag("W55 Grad-CAM (first and last front-end layer) against the input gradient, medians over all calls:\n"
        + R.groupby("model")[["first_vs_input", "last_vs_input", "share_box", "first_share_box", "last_share_box",
                              "share_z", "first_share_z", "last_share_z"]].median().round(2).to_string())


# =============================================================================== hero recording (talk)

# The example window of the final talk (deck v3): kerguelen2015, 30 March 2015 from 03:43:14, chosen among 60 s dev
# windows with a Z-call, clear blue whale D-calls and fin pulses (deck_options.EXAMPLE has the same values).
EXAMPLE = ("kerguelen2015", "2015-03-30T03-00-00_000.wav", 2594.0)


def hero(a) -> None:
    """Outputs of all three models on the W46 D stretch (60 s, kerguelen2014), for the input-output slide."""
    sf = common.ROOT / "neurons" / "stretches.parquet"
    if not sf.exists():
        tag(f"hero skipped: {sf} missing")
        return
    r = pd.read_parquet(sf).set_index("cls").loc["d"]
    _model_outputs(a, r.dataset, r.filename, float(r.t0), "hero")


def example(a) -> None:
    """The same outputs on the example window of the final talk (EXAMPLE), saved as example.npz."""
    _model_outputs(a, *EXAMPLE, "example")


def _model_outputs(a, dataset: str, filename: str, t0: float, name: str) -> None:
    """Spectrogram, labels, which labels each model found, the score curves of Whale-VAD and NAVE and YOLO's track
    and boxes on one 60 s dev clip, saved as <name>.npz."""
    from . import adapters
    split = paths.split_of_site(dataset)
    x = common.read(split, dataset, filename, t0, CLIP_S)
    W = common.load_table("labels_wide_loso", phase=1)
    L = W[(W.dataset == dataset) & (W.filename == filename) & (W.end_s > t0) & (W.start_s < t0 + CLIP_S)]
    out = {"spec": common.power_db(x).astype(np.float16), "dataset": np.array(dataset), "t0": np.array(t0),
           "labels": np.array([[s - t0, e - t0, lo, hi, CLASSES.index(c)] for s, e, lo, hi, c in
                               zip(L.start_s, L.end_s, L.low_frequency, L.high_frequency, L.cls)], np.float32).reshape(-1, 5)}
    for m in ("nave", "whalevad"):
        out[f"found_{m}"] = L[f"hit_{m}"].fillna(False).astype(bool).to_numpy()
    out["found_yolo"] = L["hit_yolo"].fillna(False).astype(bool).to_numpy()
    for m in ("nave", "whalevad", "yolo"):
        ad = adapters.load(m, a.device, test=(a.test and m == "yolo"))
        if m == "yolo":
            out["track_yolo"] = ad.track(x.astype(np.float32))
            det = ad.detections(x.astype(np.float32))
            out["boxes_yolo"] = np.array([[d["t0"], d["t1"], d["f0"], d["f1"], CLASSES.index(d["cls"]), d["conf"]]
                                          for d in det], np.float32).reshape(-1, 6)
        else:
            with torch.no_grad():
                out[f"track_{m}"] = ad.probs(to_t(x, ad))[0].float().cpu().numpy()
    common.ensure(OUT)
    np.savez_compressed(OUT / f"{name}.npz", **out)
    tag(f"{name}: {dataset} {filename} at {t0:.1f} s, {len(L)} labels ({L.cls.value_counts().to_dict()}), "
        f"{len(out['boxes_yolo'])} YOLO boxes")


STEPS = {"saliency": saliency, "tcav": tcav, "tree": tree, "neighbours": neighbours, "depth": depth,
         "yolo_saliency": yolo_saliency, "yolo_dream": yolo_dream, "misses": misses, "hero": hero, "example": example}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+", choices=list(STEPS) + ["all"], metavar="step")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--quick", action="store_true", help="tiny sizes, for the synthetic test data")
    p.add_argument("--steps", type=int, default=400, help="optimisation steps of yolo_dream")
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--test", action="store_true", help="YOLO with random weights (no checkpoint, test data)")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    if a.quick:
        global N_PER_CLASS, N_TCAV, N_CONCEPT, N_RANDOM, N_BG
        N_PER_CLASS, N_TCAV, N_CONCEPT, N_RANDOM, N_BG = 3, 3, 4, 3, 3
        global N_MISS, N_COMMON
        N_MISS, N_COMMON = 4, 3
    for s in (list(STEPS) if "all" in a.what else a.what):
        STEPS[s](a)


if __name__ == "__main__":
    main()
