"""Idea 10: mechanisms specific to one model, plus the channel interventions that test the IG split.

    python -m aivis.phase2.specific run [--parts yolo_occlusion yolo_shift ...] [--device cuda]

YOLO
  yolo_occlusion   onset, body or offset third of the event box replaced by background: event score,
                   and the best box of the class after NMS (confidence, start and end shift)       C2
  yolo_shift       the cut-out call shifted by -1 to +1 Hz and pasted into its own background: does the
                   best box move with the call (box centre frequency), does its class score survive  C6
  yolo_transient   features inside the box with and without a 0.5 s burst 10 s before the call
                   (relative change and cosine at every depth) and the score change                 C4
Whale-VAD
  wvad_states      last BiLSTM layer over the clip (PCA to 3 components, 0.1 s steps) for Z-calls and
                   BP pulse trains; saved for the trajectory views
  wvad_outputs     the 7 raw outputs (Phase I frame probabilities) averaged over D false alarms and D
                   hits: which outputs fire for D false alarms
NAVE
  nave_fdy         FDY fingerprint: the softmax kernel mixing of both FDY layers per 60 s tile, for tiles of
                   all 15 site-years; distance of each tile to the training tiles (mean distance to
                   the 10 nearest, every weight standardised over the training tiles), and NAVE's
                   detections (dev: false alarms) per tile                                          C9, H7
Both frame models
  channel_swap     every input channel in turn replaced by the background clip's channel: the score drop
                   per channel, to compare with the IG channel shares (C5, H1, H2, H4)
Tables: spec_<part>; arrays in outputs/phase2/specific/.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from .. import paths
from . import adapters, common, events, masking
from .common import CLIP_S, P1_TABLES, ROOT, say

OUT = ROOT / "specific"
PARTS = ("yolo_occlusion", "yolo_shift", "yolo_transient", "wvad_states", "wvad_outputs", "nave_fdy", "channel_swap")
SHIFTS = [-1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0]


def tag(msg):
    say("specific", msg)


def label_events(ev: pd.DataFrame, cats=None) -> pd.DataFrame:
    e = ev[ev.source == "label"]
    return e[e.category.isin(cats)] if cats else e


def best_box(dets: list[dict], box: adapters.Box) -> dict | None:
    best, bi = None, 0.0
    for d in dets:
        if d["cls"] != box.cls:
            continue
        inter = max(0.0, min(d["t1"], box.t1) - max(d["t0"], box.t0))
        iou = inter / max((d["t1"] - d["t0"]) + (box.t1 - box.t0) - inter, 1e-9)
        if iou > bi:
            best, bi = dict(d, iou=iou), iou
    return best


# --------------------------------------------------------------------------------- YOLO

def yolo_occlusion(ad, ev, a) -> pd.DataFrame:
    rows = []
    for r in label_events(ev, ["ref_hit_all", "only_yolo", "miss_all_clear"]).itertuples():
        c = events.clip(r)
        x, b, box = c["audio"], c["background"], c["box"]
        d = (box.t1 - box.t0) / 3
        parts = {"none": None, "onset": (box.t0, box.t0 + d), "body": (box.t0 + d, box.t1 - d), "offset": (box.t1 - d, box.t1)}
        Ms, names = [], []
        for nm, span in parts.items():
            m = torch.ones(129, common.N_GRID_T)
            if span is not None:
                sub = adapters.Box(span[0], span[1], box.f0, box.f1, box.cls)
                m = masking.region_mask("box_removed", sub)
            Ms.append(m)
            names.append(nm)
        audio = masking.mixed_batch(x, b, torch.stack(Ms), "cpu").numpy()
        scores = ad.score(audio, box)
        for nm, au, s in zip(names, audio, scores):
            bb = best_box(ad.detections(au, conf=0.01), box)
            rows.append({"event_id": r.event_id, "occluded": nm, "score": float(s),
                         "box_conf": bb["conf"] if bb else 0.0, "box_iou": bb["iou"] if bb else 0.0,
                         "start_shift": bb["t0"] - box.t0 if bb else np.nan, "end_shift": bb["t1"] - box.t1 if bb else np.nan})
    return pd.DataFrame(rows)


def yolo_shift(ad, ev, a) -> pd.DataFrame:
    rows = []
    sel = label_events(ev, ["kerg_z_drift", "ref_hit_all"])
    for r in sel.itertuples():
        box = events.event_box(r)
        bg = events.background(r)
        for hz in SHIFTS:
            x = events.paste_shifted(r, box, bg, hz)
            s = float(ad.score(x[None], box)[0])
            bb = best_box(ad.detections(x, conf=0.01), box)
            rows.append({"event_id": r.event_id, "shift_hz": hz, "score": s, "box_conf": bb["conf"] if bb else 0.0,
                         "box_centre_hz": 0.5 * (bb["f0"] + bb["f1"]) if bb else np.nan,
                         "call_centre_hz": 0.5 * (box.f0 + box.f1) + hz})
    t = pd.DataFrame(rows)
    if len(t):
        ref = t[t.shift_hz == 0].set_index("event_id").box_centre_hz
        t["box_moves_hz"] = t.box_centre_hz - t.event_id.map(ref)
    return t


def yolo_transient(ad, ev, a) -> pd.DataFrame:
    rows = []
    for r in label_events(ev, ["ref_hit_all"]).itertuples():
        out = {}
        for v in ("orig", "transient"):
            c = events.clip(r, v)
            x, box = c["audio"], c["box"]
            feats = {}
            for w0 in ad.windows_for(box):
                with torch.no_grad():
                    L = ad.layer_outputs(ad.to_input([ad.image(x, w0)]))
                for d, fm in L.items():
                    feats.setdefault(d, []).append(ad.pool_box(fm, box, w0)[0].float().cpu().numpy())
            out[v] = ({d: np.mean(f, 0) for d, f in feats.items()}, float(ad.score(x[None], box)[0]))
        (f0, s0), (f1, s1) = out["orig"], out["transient"]
        for d in f0:
            a_, b_ = f0[d], f1[d]
            rows.append({"event_id": r.event_id, "depth": d, "rel_change": float(np.linalg.norm(b_ - a_) / max(np.linalg.norm(a_), 1e-12)),
                         "cosine": float(a_ @ b_ / max(np.linalg.norm(a_) * np.linalg.norm(b_), 1e-12)),
                         "score_orig": s0, "score_transient": s1})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- Whale-VAD

def wvad_states(ad, ev, a) -> pd.DataFrame:
    from sklearn.decomposition import PCA
    sel = label_events(ev, ["ref_hit_all", "merged_bp", "kerg_z_drift", "only_whalevad"])
    sel = sel[sel.cls.isin(["bmabz", "bp"])].head(a.n_states)
    seqs, meta = [], []
    for r in sel.itertuples():
        c = events.clip(r)
        X = torch.from_numpy(c["audio"][None].astype(np.float32)).to(ad.device)
        z = ad.depth_features(X)["lstm2"][0].float().cpu().numpy()
        z = z[: (len(z) // 5) * 5].reshape(-1, 5, z.shape[1]).mean(1)             # 0.1 s steps
        seqs.append(z)
        meta.append({"event_id": r.event_id, "cls": r.cls, "t0": c["box"].t0, "t1": c["box"].t1})
    if not seqs:
        return pd.DataFrame()
    pca = PCA(3, random_state=0).fit(np.concatenate(seqs))
    common.ensure(OUT)
    np.savez_compressed(OUT / "wvad_states.npz", **{m["event_id"]: pca.transform(s).astype(np.float32) for m, s in zip(meta, seqs)},
                        explained=pca.explained_variance_ratio_)
    return pd.DataFrame(meta).assign(explained=float(pca.explained_variance_ratio_.sum()))


def wvad_outputs(ad, ev, a) -> pd.DataFrame:
    eo = P1_TABLES / "event_outcomes_loso.parquet"
    if not eo.exists():
        tag("wvad_outputs: no Phase I event outcomes")
        return pd.DataFrame()
    e = pd.read_parquet(eo)
    e = e[(e.model == "whalevad") & (e.cls == "d")]
    rows = []
    for (site, fn), g in e.groupby(["dataset", "filename"]):
        f = paths.OUTPUTS / "phase1" / "whalevad" / site / "frame_probs" / site / fn.replace(".wav", ".npz")
        if not f.exists():
            continue
        with np.load(f) as z:
            if "probs7" not in z.files:
                continue
            p7 = z["probs7"].astype(np.float32)
        for r in g.itertuples():
            f0, f1 = int(r.start_s / 0.02), max(int(np.ceil(r.end_s / 0.02)), int(r.start_s / 0.02) + 1)
            m = p7[f0:f1].mean(0)
            rows.append({"event_id": int(r.event_id), "dataset": site, "outcome": r.outcome,
                         "kind": "hit" if r.outcome == "tp" else "false_alarm",
                         **{f"out{k}": float(m[k]) for k in range(7)}})
    t = pd.DataFrame(rows)
    if len(t):
        tag("Whale-VAD raw outputs, mean over D events:\n" + t.groupby("kind")[[f"out{k}" for k in range(7)]].mean().round(3).to_string())
    return t


# ---------------------------------------------------------------------------------- NAVE

def fdy_vector(ad, x: np.ndarray) -> np.ndarray | None:
    """Concatenated softmax kernel mixing of the FDY layers for one 60 s tile."""
    mods = [m for m in ad.net.modules() if type(m).__name__ == "FDYConv2d"]
    if not mods:
        return None
    got = []
    hooks = []
    for m in mods:
        def h(mod, inp, _out):
            z = inp[0]
            att = torch.softmax(mod.att(z.mean(dim=3)) / mod.temperature, dim=1)   # (B, K, F')
            got.append(att[0].flatten().float().cpu().numpy())
        hooks.append(m.register_forward_hook(h))
    try:
        with torch.no_grad():
            X = torch.from_numpy(x[None].astype(np.float32)).to(ad.device)
            ad.net(ad.features(X, 0, X.shape[1]))
    finally:
        for hk in hooks:
            hk.remove()
    return np.concatenate(got)


def nave_fdy(ad, ev, a) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    nave_ev = P1_TABLES / "events_nave_loso.parquet"
    nev = pd.read_parquet(nave_ev) if nave_ev.exists() else None
    by_file = {k: g for k, g in nev.groupby(["dataset", "filename"])} if nev is not None else {}
    rows, vecs = [], []
    for split, sites in paths.SITES.items():
        for site in sites:
            folder = paths.audio_dir(split) / site
            files = sorted(p.name for p in folder.glob("*.wav")) if folder.exists() else []
            for _ in range(min(a.tiles_per_site, 10 * len(files))):
                if not files:
                    break
                fn = files[int(rng.integers(len(files)))]
                dur = common.file_duration(split, site, fn)
                n_tiles = int((dur - 60) // 58) + 1
                if n_tiles < 1:
                    continue
                k = int(rng.integers(n_tiles))
                t0 = k * 58.0
                v = fdy_vector(ad, common.read(split, site, fn, t0, CLIP_S))
                if v is None:
                    tag("nave_fdy: this checkpoint has no FDY layers")
                    return pd.DataFrame()
                g = by_file.get((site, fn))
                n_det = n_fa = np.nan
                if g is not None or split != "train":
                    if g is None:
                        n_det = n_fa = 0
                    else:
                        inside = g[((g.start_s + g.end_s) / 2 >= t0) & ((g.start_s + g.end_s) / 2 < t0 + 60)]
                        n_det = len(inside)
                        n_fa = int((inside.gt_match < 0).sum()) if split == "validation" else np.nan
                rows.append({"dataset": site, "split": split, "filename": fn, "tile_start_s": t0,
                             "detections": n_det, "false_alarms": n_fa})
                vecs.append(v)
    t = pd.DataFrame(rows)
    V = np.stack(vecs)
    common.ensure(OUT)
    np.savez_compressed(OUT / "nave_fdy.npz", vectors=V.astype(np.float32))
    train = (t.split == "train").to_numpy()
    if train.sum() >= 11:
        mu, sd = V[train].mean(0), V[train].std(0) + 1e-6
        Z = (V - mu) / sd                                  # each mixing weight in units of its spread over training tiles
        D = np.sqrt(((Z[:, None, :] - Z[None, train, :]) ** 2).mean(-1))
        own = np.flatnonzero(train)
        for j, i in enumerate(own):                        # leave the tile itself out
            D[i, j] = np.inf
        k = min(10, int(train.sum()) - 1)
        t["dist_to_train"] = np.sort(D, axis=1)[:, :k].mean(axis=1)
    from sklearn.decomposition import PCA
    xy = PCA(2, random_state=0).fit_transform(V - V[train].mean(0) if train.any() else V)
    t["pc1"], t["pc2"] = xy[:, 0], xy[:, 1]
    if "dist_to_train" in t:
        tag("FDY fingerprint, median distance to the training tiles per site:\n"
            + t.groupby("dataset").dist_to_train.median().round(4).to_string())
    return t


# ----------------------------------------------------------------------- channel swap

def channel_swap(ads, ev, a) -> pd.DataFrame:
    rows = []
    for r in label_events(ev).itertuples():
        for v in ("orig", "level+20") if r.category == "ref_hit_all" else ("orig",):
            c = events.clip(r, v)
            x, b, box = c["audio"], c["background"], c["box"]
            for m, ad in ads.items():
                X = torch.from_numpy(x[None].astype(np.float32)).to(ad.device)
                Bk = torch.from_numpy(b[None].astype(np.float32)).to(ad.device)
                tiles = ad.tiles(X.shape[1])
                with torch.no_grad():
                    fx = [ad.features(X, s, e) for s, e in tiles]
                    fb = [ad.features(Bk, s, e) for s, e in tiles]
                    starts = [s for s, _ in tiles]
                    s_x = float(ad.score_from_features(list(zip(starts, fx)), box))
                    s_b = float(ad.score_from_features(list(zip(starts, fb)), box))
                    for ci, ch in enumerate(ad.channels):
                        sw = []
                        for f_x, f_b in zip(fx, fb):
                            f = f_x.clone()
                            f[:, ci] = f_b[:, ci]
                            sw.append(f)
                        s_sw = float(ad.score_from_features(list(zip(starts, sw)), box))
                        only = []
                        for f_x, f_b in zip(fx, fb):
                            f = f_b.clone()
                            f[:, ci] = f_x[:, ci]
                            only.append(f)
                        s_only = float(ad.score_from_features(list(zip(starts, only)), box))
                        rows.append({"event_id": r.event_id, "variant": v, "model": m, "channel": ch,
                                     "score_orig": s_x, "score_bg": s_b, "score_swapped": s_sw, "score_only": s_only})
    t = pd.DataFrame(rows)
    if len(t):
        d = (t.score_orig - t.score_bg).where(lambda s: s.abs() > 1e-6)
        t["drop_rel"] = (t.score_orig - t.score_swapped) / d
        t["only_rel"] = (t.score_only - t.score_bg) / d
    return t


# ---------------------------------------------------------------------------------- run

def run(a) -> None:
    common.ensure(OUT)
    ev = events.load()
    if a.limit:
        ev = ev.groupby("category", group_keys=False).head(a.limit)
    need = {"yolo": any(p.startswith("yolo") for p in a.parts),
            "whalevad": any(p.startswith("wvad") for p in a.parts) or "channel_swap" in a.parts,
            "nave": "nave_fdy" in a.parts or "channel_swap" in a.parts}
    ads = {m: adapters.load(m, a.device, a.test) for m, n in need.items() if n}
    for part in a.parts:
        if part.startswith("yolo"):
            t = globals()[part](ads["yolo"], ev, a)
        elif part.startswith("wvad"):
            t = globals()[part](ads["whalevad"], ev, a)
        elif part == "nave_fdy":
            t = nave_fdy(ads["nave"], ev, a)
        else:
            t = channel_swap({m: ads[m] for m in ("whalevad", "nave")}, ev, a)
        if len(t):
            common.save_table(t, f"spec_{part}")
        tag(f"{part}: {len(t)} rows")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["run"])
    p.add_argument("--parts", nargs="+", default=list(PARTS), choices=list(PARTS))
    p.add_argument("--tiles-per-site", type=int, default=100)
    p.add_argument("--n-states", type=int, default=20)
    p.add_argument("--limit", type=int, help="at most this many events per category (quick runs)")
    p.add_argument("--device", default="auto")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    run(a)


if __name__ == "__main__":
    main()
