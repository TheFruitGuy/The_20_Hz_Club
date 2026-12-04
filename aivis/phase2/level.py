"""Backing up W35: the context level in real recordings (W37), its distance (W38), shorter tiles (W39).
ai-interactions/preregistration.md, 14.11.2026.

    python -m aivis.phase2.level dev        # W37 (CPU, dev audio): tables level_dev, level_dev_fit
    python -m aivis.phase2.level distance   # W38, W39 (a) (GPU): table level_distance
    python -m aivis.phase2.level tiles      # W39 (b) (GPU, dev audio): tables level_tiles_labels, level_tiles_f1
    python -m aivis.phase2.level report     # summaries of the tables
    python -m aivis.phase2.level all

W37: for every dev validation label (Phase I power spectrum: 1.024 s window, 0.1 s hop, the label's band):
    local SNR       mean power during the label / median power 1 to 3 s before and after it
    context level   mean power in the 30 s before and after the label outside its 1 s margin / the same median
  logistic regression (aivis.phase2.norm.logit) of the Phase I LOSO hit on context level, local SNR, class and
  site; also for labels without another label within 5 s.
W38: the W34 hits (event-set events a model hits); a 10 s stretch before the event 20 dB louder (0.5 s
  raised-cosine edges inside it), its near edge DISTS seconds before the event start; retention as W34.
W39 (a): W38 with other tile lengths (TILES; overlap 2 s, stitched as the models do).
W39 (b): the frame models on the dev validation audio with other tile lengths (aivis.predict --segment-s), then
  the Phase I rule: smoothing, events at 19 thresholds, official matching at IoU 0.3, LOSO thresholds with the
  best pooled F1 of the other two sites, events at those thresholds, per-label hits and F1. The released tile
  lengths use the Phase I frame probabilities (outputs/phase1/<model>/<site>) when they exist; the recomputed
  hits are checked against Phase I's.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from .. import paths
from ..phase1 import build as p1build
from ..phase1 import core as p1core
from . import adapters, common, events
from .common import CLASSES, MODELS, SR, say
from .norm import logit

OUT = common.ROOT / "level"
DISTS = (2.0, 4.0, 8.0, 16.0)
STRETCH_S, STRETCH_DB, EDGE_S = 10.0, 20.0, 0.5
TILES = {"yolo": (30.0,), "whalevad": (30.0, 15.0), "nave": (60.0, 30.0, 15.0)}
RELEASED = {"whalevad": 30.0, "nave": 60.0}
VAL_SITES = paths.SITES["validation"]


def tag(msg):
    say("level", msg)


def opt(name: str) -> pd.DataFrame | None:
    f = common.TABLES / f"{name}.parquet"
    return pd.read_parquet(f) if f.exists() else None


# =============================================================================== W37

def label_levels(gf: pd.DataFrame, P: np.ndarray) -> pd.DataFrame:
    n = P.shape[1]
    centre = np.arange(n) * p1build.HOP / 250 + p1build.NFFT / 500
    s_all, e_all = gf.start_s.to_numpy(), gf.end_s.to_numpy()
    rows = []
    for r in gf.itertuples():
        lo, hi = max(r.low_frequency, 1), min(r.high_frequency, 124)
        band = (p1build.FREQS >= lo) & (p1build.FREQS <= hi)
        if not band.any():
            band[np.argmin(np.abs(p1build.FREQS - (lo + hi) / 2))] = True
        bp = P[band].mean(axis=0)
        inside = (centre >= r.start_s) & (centre <= r.end_s)
        if not inside.any():
            inside[np.clip(np.searchsorted(centre, r.start_s), 0, n - 1)] = True
        local = ((centre >= r.start_s - 3) & (centre <= r.start_s - 1)) | ((centre >= r.end_s + 1) & (centre <= r.end_s + 3))
        ctx = (((centre >= r.start_s - 30) & (centre < r.start_s - 1)) | ((centre > r.end_s + 1) & (centre <= r.end_s + 30)))
        if local.sum() < 3 or ctx.sum() < 20:
            continue
        noise = float(np.median(bp[local]))
        if noise <= 0:
            continue
        others = np.arange(len(gf)) != gf.index.get_loc(r.Index)
        gap = np.maximum(s_all - r.end_s, r.start_s - e_all)
        rows.append({"label_id": r.label_id, "local_snr_db": 10 * np.log10(bp[inside].mean() / noise),
                     "ctx_db": 10 * np.log10(bp[ctx].mean() / noise),
                     "alone": bool(not ((gap < 5) & others).any())})
    return pd.DataFrame(rows)


def dev(a) -> None:
    gt = p1core.load_labels("validation")
    W = common.load_table("labels_wide_loso", phase=1)
    parts = []
    timer = common.Timer("dev", 60)
    files = list(gt.groupby(["dataset", "filename"]))
    if a.limit:
        files = files[:a.limit]
    for i, ((site, fn), gf) in enumerate(files, 1):
        f = paths.audio_dir("validation") / site / fn
        if not f.exists():
            continue
        x, _ = sf.read(str(f), dtype="float32", always_2d=True)
        parts.append(label_levels(gf, p1build.power_spec(x[:, 0])))
        timer.tick(i, len(files), site)
    L = pd.concat(parts, ignore_index=True)
    keep = ["label_id", "dataset", "cls"] + [f"hit_{m}" for m in MODELS if f"hit_{m}" in W]
    L = L.merge(W[keep], on="label_id", how="inner")
    common.save_table(L, "level_dev")
    fit_dev(L)


def fit_dev(L: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sites, classes = sorted(L.dataset.unique()), [c for c in CLASSES if c in set(L.cls)]
    for name, d in (("all labels", L), ("none within 5 s", L[L.alone])):
        d = d[np.isfinite(d.ctx_db) & np.isfinite(d.local_snr_db)]
        for m in MODELS:
            if f"hit_{m}" not in d or len(d) < 20:
                continue
            X = np.column_stack([np.ones(len(d)), d.ctx_db, d.local_snr_db]
                                + [(d.cls == c).astype(float) for c in classes[1:]]
                                + [(d.dataset == s).astype(float) for s in sites[1:]])
            coef, se = logit(X, d[f"hit_{m}"].astype(float).to_numpy())
            rows.append({"model": m, "labels": name, "n": len(d), "coef_ctx": coef[1], "lo": coef[1] - 1.96 * se[1],
                         "hi": coef[1] + 1.96 * se[1], "coef_local_snr": coef[2]})
    for m in MODELS:                       # exploratory, after the run: the Phase I SNR instead of the local SNR
        snr = opt_p1_snr()
        if f"hit_{m}" not in L or snr is None:
            continue
        d = L.merge(snr, on="label_id")
        d = d[np.isfinite(d.ctx_db) & np.isfinite(d.snr_db)]
        X = np.column_stack([np.ones(len(d)), d.ctx_db, d.snr_db] + [(d.cls == c).astype(float) for c in classes[1:]]
                            + [(d.dataset == s).astype(float) for s in sites[1:]])
        coef, se = logit(X, d[f"hit_{m}"].astype(float).to_numpy())
        rows.append({"model": m, "labels": "all labels, Phase I SNR (exploratory)", "n": len(d), "coef_ctx": coef[1],
                     "lo": coef[1] - 1.96 * se[1], "hi": coef[1] + 1.96 * se[1], "coef_local_snr": np.nan,
                     "coef_snr_p1": coef[2]})
    F = pd.DataFrame(rows)
    common.save_table(F, "level_dev_fit")
    pd.set_option("display.width", 200)
    tag(f"W37, {len(L)} dev labels (context level median {L.ctx_db.median():.1f} dB, quartiles "
        f"{', '.join(f'{q:.1f}' for q in L.ctx_db.quantile([0.25, 0.5, 0.75]))}):\n" + F.round(4).to_string(index=False))
    return F


def opt_p1_snr() -> pd.DataFrame | None:
    """Phase I label SNR: mean band power during the label over the median of the label-free frames within
    30 s (aivis.phase1.build.label_snr)."""
    f = common.P1_TABLES / "labels_wide_loso.parquet"
    return pd.read_parquet(f, columns=["label_id", "snr_db"]) if f.exists() else None


# =============================================================================== W38, W39 (a)

def stretch_env(n: int, a0: float, a1: float, gain_db: float = STRETCH_DB) -> np.ndarray:
    """Gain 10^(gain_db/20) in [a0, a1] (clip seconds), raised-cosine edges of EDGE_S inside, 1 elsewhere."""
    t = np.arange(n) / SR
    d = np.minimum(t - a0, a1 - t)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.clip(d / EDGE_S, 0, 1))
    return 1 + (10 ** (gain_db / 20) - 1) * ramp


def distance(a) -> None:
    ev = events.load()
    rows = []
    hits = [(r, [m for m in a.models if getattr(r, f"out_{m}", None) == "hit"]) for r in ev.itertuples()]
    hits = [(r, h) for r, h in hits if h]
    if a.limit:
        hits = hits[:a.limit]
    ads = {m: adapters.load(m, a.device, a.test) for m in a.models}
    timer = common.Timer("distance", 60)
    for i, (r, hit) in enumerate(hits, 1):
        c = events.clip(r, "orig")
        x, b, box = c["audio"], c["background"], c["box"]
        ds = [d for d in DISTS if box.t0 - d - STRETCH_S >= 0]
        audio = np.stack([x, b] + [x * stretch_env(len(x), box.t0 - d - STRETCH_S, box.t0 - d) for d in ds]).astype(np.float32)
        for m in hit:
            ad = ads[m]
            for L in TILES[m]:
                if m != "yolo":
                    ad.seg_s = L
                    sc = ad.score(torch.from_numpy(audio).to(ad.device), box)
                else:
                    sc = ad.score(audio, box)
                den = sc[0] - sc[1]
                for d, s in zip(ds, sc[2:]):
                    rows.append({"event_id": r.event_id, "model": m, "tile_s": L, "cls": r.cls, "d": d,
                                 "score": float(s), "score_orig": float(sc[0]), "score_bg": float(sc[1]),
                                 "retention": float((s - sc[1]) / den) if abs(den) > 1e-6 else np.nan})
            if m != "yolo":
                ad.seg_s = RELEASED[m]
        timer.tick(i, len(hits), r.event_id)
    T = pd.DataFrame(rows)
    common.save_table(T, "level_distance")
    summary_distance(T)


def summary_distance(T: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    med = T.pivot_table(index=["model", "tile_s"], columns="d", values="retention", aggfunc="median")
    n = T.groupby(["model", "tile_s", "d"]).event_id.nunique().unstack("d")
    tag("W38, W39 (a), median retention with a 10 s stretch 20 dB louder, d s before the event:\n"
        + med.round(3).to_string() + "\n  hits per d:\n" + n.to_string())
    msg = []
    if ("nave", 60.0) in med.index:
        r = med.loc[("nave", 60.0)]
        msg.append(f"(W38 a) NAVE 60 s: d=8 {r.get(8.0, np.nan):.2f}, d=16 {r.get(16.0, np.nan):.2f}")
    if ("whalevad", 30.0) in med.index:
        r = med.loc[("whalevad", 30.0)]
        msg.append(f"(W38 b) Whale-VAD 30 s: d=2 {r.get(2.0, np.nan):.2f}, d=16 {r.get(16.0, np.nan):.2f}")
    if ("nave", 15.0) in med.index and ("nave", 60.0) in med.index:
        msg.append(f"(W39 a) NAVE d=16: 15 s tiles {med.loc[('nave', 15.0)].get(16.0, np.nan):.2f}, "
                   f"60 s tiles {med.loc[('nave', 60.0)].get(16.0, np.nan):.2f}")
    if msg:
        tag("; ".join(msg))


# =============================================================================== W39 (b)

def run_dir(m: str, L: float, site: str):
    return OUT / f"{m}_t{L:g}" / site


def probs_dir(m: str, L: float, site: str):
    if L == RELEASED[m] and (p1core.frame_probs_dir(m, site)).exists() and (p1core.ROOT / m / site / "run.json").exists():
        return p1core.frame_probs_dir(m, site)
    return run_dir(m, L, site) / "frame_probs" / site


def predict_variants(a) -> None:
    from .. import predict
    for m in ("nave", "whalevad"):
        if m not in a.models:
            continue
        for L in TILES[m]:
            for site in VAL_SITES:
                if probs_dir(m, L, site).exists() and any(probs_dir(m, L, site).glob("*.npz")) and \
                        (L == RELEASED[m] and probs_dir(m, L, site) == p1core.frame_probs_dir(m, site)
                         or (run_dir(m, L, site) / "run.json").exists()):
                    continue
                tag(f"predict {m} {L:g} s tiles {site}")
                args = [m, "--split", "validation", "--sites", site, "--out", str(run_dir(m, L, site)), "--overwrite",
                        "--tag", f"t{L:g}", "--device", a.device, "--segment-s", str(L)]
                if a.limit:
                    args += ["--limit-files", str(a.limit)]
                predict.main(args)


def grid_events(m: str, L: float, site: str) -> pd.DataFrame:
    parts = []
    for f in sorted(probs_dir(m, L, site).glob("*.npz")):
        with np.load(f) as z:
            sm = p1core.smooth(z["probs"].astype(np.float32))
        fn = f.stem + ".wav"
        for ci, c in enumerate(CLASSES):
            for thr in p1core.GRID:
                s, e, conf = p1core.runs_to_events(sm[:, ci], thr)
                if len(s):
                    parts.append(pd.DataFrame({"filename": fn, "cls": c, "cls_order": ci, "thr": thr,
                                               "start_s": s, "end_s": e, "conf": conf}))
    ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["filename", "cls", "cls_order", "thr", "start_s", "end_s", "conf"])
    ev.insert(0, "dataset", site)
    return p1core.add_abs(ev.sort_values(["filename", "cls_order", "start_s"], kind="stable").reset_index(drop=True))


def evaluate_variant(m: str, L: float, gt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grids = {s: grid_events(m, L, s) for s in VAL_SITES}
    sweep = []
    for s, ev in grids.items():
        g = gt[gt.dataset == s]
        for c in CLASSES:
            gc = g[g.cls == c].reset_index(drop=True)
            ec = ev[ev.cls == c]
            for thr in p1core.GRID:
                p = ec[np.isclose(ec.thr, thr)].reset_index(drop=True)
                pm, gm = p1core.official_match(p, gc, 0.3)
                sweep.append({"site": s, "cls": c, "thr": float(thr), "tp": int((gm >= 0).sum()),
                              "fn": int((gm < 0).sum()), "fp": int((pm < 0).sum())})
    sw = pd.DataFrame(sweep)
    lab, cnt = [], []
    for s, ev in grids.items():
        thr = {c: p1build.best_thr(sw[(sw.cls == c) & (sw.site != s)]) for c in CLASSES}
        e = pd.concat([ev[(ev.cls == c) & np.isclose(ev.thr, t)] for c, t in thr.items()])
        e = e.sort_values(["filename", "cls_order", "start_s"], kind="stable").reset_index(drop=True)
        g = gt[gt.dataset == s].reset_index(drop=True)
        pm, gm = p1core.official_match(e, g, 0.3)
        lab.append(pd.DataFrame({"label_id": g.label_id.to_numpy(), "hit": gm >= 0}))
        cnt.append(p1core.counts(e, g, pm, gm).assign(**{f"thr_{c}": t for c, t in thr.items()}))
    return pd.concat(lab, ignore_index=True), pd.concat(cnt, ignore_index=True)


def tiles(a) -> None:
    predict_variants(a)
    gt = p1core.load_labels("validation")
    W = common.load_table("labels_wide_loso", phase=1)
    labs, f1s = [], []
    for m in ("nave", "whalevad"):
        if m not in a.models:
            continue
        for L in TILES[m]:
            if not all(probs_dir(m, L, s).exists() for s in VAL_SITES):
                tag(f"tiles: {m} {L:g} s not predicted for every site, skipped")
                continue
            lab, cnt = evaluate_variant(m, L, gt)
            labs.append(lab.assign(model=m, tile_s=L))
            j = cnt.groupby("cls")[["tp", "fp", "fn"]].sum().reset_index().assign(dataset="joined")
            f1s.append(p1core.rates(pd.concat([cnt, j], ignore_index=True)).assign(model=m, tile_s=L))
            if L == RELEASED[m] and f"hit_{m}" in W:
                ref = lab.merge(W[["label_id", f"hit_{m}"]], on="label_id")
                tag(f"tiles: {m} {L:g} s reproduces Phase I's LOSO hits for {(ref.hit == ref[f'hit_{m}']).mean():.4f} of the labels")
            tag(f"tiles: {m} {L:g} s, hit rate {lab.hit.mean():.3f}")
    if not labs:
        raise SystemExit("tiles: nothing to evaluate")
    common.save_table(pd.concat(labs, ignore_index=True), "level_tiles_labels")
    common.save_table(pd.concat(f1s, ignore_index=True), "level_tiles_f1")
    summary_tiles()


def summary_tiles() -> None:
    Lb, F = common.load_table("level_tiles_labels"), common.load_table("level_tiles_f1")
    pd.set_option("display.width", 200)
    j = F[F.dataset == "joined"]
    tag("W39 (b), LOSO F1 per class and macro (mean of the class F1) on the dev validation sites:\n"
        + j.pivot_table(index=["model", "tile_s"], columns="cls", values="f1").assign(
            macro=lambda d: d.mean(axis=1)).round(3).to_string())
    D = opt("level_dev")
    if D is None:
        return
    q = pd.qcut(D.ctx_db, 4, labels=["quietest", "q2", "q3", "loudest"])
    D = D.assign(quarter=q)[["label_id", "quarter"]]
    t = Lb.merge(D, on="label_id").pivot_table(index=["model", "tile_s"], columns="quarter", values="hit",
                                               aggfunc="mean", observed=False)
    tag("W39 (b), hit rate by quarter of the context level (W37):\n" + t.round(3).to_string())
    for m, ref, short in (("nave", 60.0, 15.0), ("whalevad", 30.0, 15.0)):
        if (m, ref) in t.index and (m, short) in t.index:
            g = t.loc[(m, short)] - t.loc[(m, ref)]
            tag(f"W39 (b) {m}: gain {short:g} s minus {ref:g} s tiles, loudest {g['loudest']:+.3f}, quietest "
                f"{g['quietest']:+.3f}, difference {g['loudest'] - g['quietest']:+.3f}")


def report(a) -> None:
    for name, fn in (("level_dev", lambda T: fit_dev(T)), ("level_distance", summary_distance)):
        T = opt(name)
        if T is not None:
            fn(T)
    if opt("level_tiles_labels") is not None:
        summary_tiles()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["dev", "distance", "tiles", "report", "all"])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--limit", type=int, help="test: at most this many files (dev, tiles) or events (distance)")
    p.add_argument("--device", default="auto")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    fns = {"dev": dev, "distance": distance, "tiles": tiles, "report": report}
    for s in (["dev", "distance", "tiles"] if a.step == "all" else [a.step]):
        fns[s](a)


if __name__ == "__main__":
    main()
