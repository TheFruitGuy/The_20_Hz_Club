"""The chorus shortcut for the paper (ai-interactions/preregistration.md W58 to W62, 29.11.2026).

    python -m aivis.phase2.shortcut drift --device cuda    # W58: chorus band moved with the Z pitch (GPU)
    python -m aivis.phase2.shortcut origin                 # W59: chorus around D-calls in the training data (CPU)
    python -m aivis.phase2.shortcut epochs --device cuda   # W60: five NAVE seeds over their epochs (GPU)
    python -m aivis.phase2.shortcut cost --device cuda     # W61: found calls, false alarms, regression (GPU)
    python -m aivis.phase2.shortcut reach --device cuda    # W62: how far from the call the chorus counts (GPU)
    python -m aivis.phase2.shortcut figures                # slides sc1 to sc5
    python -m aivis.phase2.shortcut all --device cuda

Clips as in W48 (60 s, call at 37.5 s). Detection on a clip uses the Phase I post-processing (median filter of
25 frames, threshold, merge gaps up to 0.5 s, keep 0.5 to 30 s; YOLO boxes at the confidence threshold) and the
Phase I thresholds (LOSO at IoU 0.3, in-sample for the evaluation sites); a call counts as found if an event of
its class overlaps it with time-IoU above 0.3. Band shifts are single-sideband shifts as in Phase I F1 and F2.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from .. import paths
from ..phase1 import probes as p1
from . import common, lecture
from .adapters import Box
from .common import CENTRE_S, CLASSES, CLIP_S, GRID_FREQS, SR, say

OUT = common.ROOT / "shortcut"
MODELS3 = lecture.MODELS3
Z_BAND, CTRL_BAND = lecture.Z_BAND, lecture.CTRL_BAND
SHIFTS = (-1.5, -1.0, -0.6, -0.3, 0.3, 0.6, 1.0)
SHIFT_BAND, SHIFT_CTRL = (15.0, 35.0), (90.0, 110.0)
KEEP_MARGIN_S, FADE_S = 0.5, 0.25
EVAL_SITES, N_EVAL, EVAL_SHIFT = ("kerguelen2019", "kerguelen2020"), 200, 0.6
N_ORIGIN, N_ZCHECK, HALF_S, MIN_GAP_S = 1500, 500, 10.0, 10.0
LEVEL_BAND, LEVEL_REF = (24.0, 28.0), (30.0, 34.0)
N_COST, IOU, N_BOOT = 100, 0.3, 1000
REACH = (0.0, 2.0, 5.0, 10.0, 20.0)


def tag(msg):
    say("shortcut", msg)


# =============================================================================== shared

def d_calls(seed: int, quick: bool = False) -> pd.DataFrame:
    """The W48 D-calls: up to 60 found by NAVE and Whale-VAD, spread over the sites."""
    L = lecture.select_labels(lecture.N_PER_CLASS, seed)
    return L[L.cls == "d"].reset_index(drop=True).head(4 if quick else None)


def band_part(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return np.fft.irfft(X * ((f >= lo) & (f <= hi)), len(x))


def keep_weight(n: int, keep: tuple[float, float] | None) -> np.ndarray:
    """1 where the original is kept (the call's span plus the margin), 0 elsewhere, with linear fades."""
    if keep is None:
        return np.zeros(n)
    t = np.arange(n) / SR
    a, b = keep[0] - KEEP_MARGIN_S, keep[1] + KEEP_MARGIN_S
    return np.clip(np.minimum((t - (a - FADE_S)) / FADE_S, ((b + FADE_S) - t) / FADE_S), 0, 1)


def shift_band(x: np.ndarray, hz: float, band: tuple[float, float], keep=None) -> np.ndarray:
    """x with one band moved by hz (single-sideband), except during keep (clip seconds)."""
    xb = band_part(x, *band)
    y = x - xb + p1.ssb_shift(xb, hz)
    w = keep_weight(len(x), keep)
    return w * x + (1 - w) * y


def flatten_far(x: np.ndarray, band: tuple[float, float], box: Box, d: float) -> np.ndarray:
    """The W48 flattening, but the original kept within d s of the call at every frequency."""
    X = common.stft(torch.from_numpy(np.asarray(x, np.float64))[None])[0]
    mag = X.abs()
    ph = X / mag.clamp_min(1e-20)
    f = torch.from_numpy(GRID_FREQS)
    t = torch.from_numpy(common.grid_times(X.shape[1]))
    lo, hi = band
    sel = (f >= lo) & (f <= hi)
    side = ((f >= lo - lecture.SIDE_HZ) & (f < lo)) | ((f > hi) & (f <= hi + lecture.SIDE_HZ))
    new = mag.clone()
    new[sel] = mag[side].median(0).values[None].expand(int(sel.sum()), -1)
    keep = ((f >= box.f0) & (f <= box.f1))[:, None] & ((t >= box.t0) & (t <= box.t1))[None]
    if d > 0:
        keep = keep | ((t >= box.t0 - d) & (t <= box.t1 + d))[None].expand_as(keep)
    new = torch.where(keep, mag, new)
    return common.istft((new * ph)[None], len(x))[0].numpy()


def remove_call(x: np.ndarray, box: Box) -> np.ndarray:
    """The call taken out: STFT magnitude in the box set to the per-bin median of the 10 s around it."""
    X = common.stft(torch.from_numpy(np.asarray(x, np.float64))[None])[0]
    mag = X.abs()
    ph = X / mag.clamp_min(1e-20)
    f = torch.from_numpy(GRID_FREQS)
    t = torch.from_numpy(common.grid_times(X.shape[1]))
    in_t = (t >= box.t0) & (t <= box.t1)
    ctx = ((t >= box.t0 - 10) & (t < box.t0)) | ((t > box.t1) & (t <= box.t1 + 10))
    med = mag[:, ctx].median(1).values if bool(ctx.any()) else mag.median(1).values
    mask = ((f >= box.f0) & (f <= box.f1))[:, None] & in_t[None]
    new = torch.where(mask, med[:, None].expand_as(mag), mag)
    return common.istft((new * ph)[None], len(x))[0].numpy()


def scores(ad, m: str, xs: list[np.ndarray], box: Box) -> np.ndarray:
    X = np.stack(xs)
    if m == "yolo":
        return ad.score(X.astype(np.float32), box)
    return ad.score(lecture.to_t(X, ad), box)


def thresholds(model: str, site: str) -> list[float]:
    from ..phase1 import core
    T = json.loads((core.TABLES / "thresholds.json").read_text())[model]
    loso = T.get("loso_iou0.3")
    if isinstance(loso, dict) and site in loso:
        return [float(v) for v in loso[site]]
    return [float(v) for v in T.get("insample_iou0.3", T["default"])]


def tiou(a0, a1, b0, b1) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    return inter / max((a1 - a0) + (b1 - b0) - inter, 1e-9)


def nms(ev: list[tuple], iou: float = 0.5) -> list[tuple]:
    keep = []
    for e in sorted(ev, key=lambda e: -e[3]):
        if all(k[2] != e[2] or tiou(k[0], k[1], e[0], e[1]) <= iou for k in keep):
            keep.append(e)
    return keep


def clip_events(ad, m: str, xs: list[np.ndarray], thr: list[float]) -> list[list[tuple]]:
    """Events (start_s, end_s, class, confidence) of each clip with the Phase I post-processing."""
    from ..phase1 import core
    out = []
    if m == "yolo":
        for x in xs:
            ev = [(d["t0"], d["t1"], d["cls"], d["conf"]) for d in ad.detections(np.asarray(x, np.float32),
                                                                                 conf=float(min(thr)))
                  if d["cls"] in CLASSES and d["conf"] >= thr[CLASSES.index(d["cls"])]]
            out.append(nms(ev))
        return out
    with torch.no_grad():
        P = ad.probs(lecture.to_t(np.stack(xs), ad)).float().cpu().numpy()
    for p in P:
        ps = core.smooth(p)
        ev = []
        for k, c in enumerate(CLASSES):
            s, e, cf = core.runs_to_events(ps[:, k], float(thr[k]))
            ev += [(float(a), float(b), c, float(q)) for a, b, q in zip(s, e, cf)]
        out.append(ev)
    return out


def is_found(ev: list[tuple], t0: float, t1: float, cls: str = "d") -> bool:
    return any(c == cls and tiou(s, e, t0, t1) > IOU for s, e, c, _ in ev)


def spread(D: pd.DataFrame, n: int, seed: int, by: str = "dataset") -> pd.DataFrame:
    D = D.sample(frac=1.0, random_state=seed)
    return D.assign(_k=D.groupby(by).cumcount()).sort_values("_k", kind="stable").head(n).drop(columns="_k")


def chorus_db(split: str, site: str, filename: str, centre: float, span: tuple[float, float]) -> tuple[float, float]:
    """Chorus level (dB at 24 to 28 Hz minus dB at 30 to 34 Hz) and the absolute 24 to 28 Hz level over 20 s
    centred on centre, without span (file seconds)."""
    x = common.read(split, site, filename, centre - HALF_S, 2 * HALF_S)
    P = common.power_db(x)
    t = centre - HALF_S + common.grid_times(P.shape[1])
    keep = (t < span[0]) | (t > span[1])
    zb = (GRID_FREQS >= LEVEL_BAND[0]) & (GRID_FREQS <= LEVEL_BAND[1])
    rb = (GRID_FREQS >= LEVEL_REF[0]) & (GRID_FREQS <= LEVEL_REF[1])
    z = float(P[np.ix_(zb, keep)].mean())
    return z - float(P[np.ix_(rb, keep)].mean()), z


_DUR: dict = {}


def duration(split: str, site: str, filename: str) -> float:
    k = (split, site, filename)
    if k not in _DUR:
        _DUR[k] = common.file_duration(split, site, filename)
    return _DUR[k]


def wilcoxon_greater(a, b) -> float:
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or np.allclose(a, b):
        return np.nan
    return float(wilcoxon(a, b, alternative="greater").pvalue)


def binom_greater(k: int, n: int) -> float:
    from scipy.stats import binomtest
    return float(binomtest(k, n, 0.5, alternative="greater").pvalue) if n > 0 else np.nan


# =============================================================================== W58 drift

def eval_clips(n: int, seed: int) -> list[tuple[str, str, float]]:
    rng = np.random.default_rng(seed)
    out = []
    for site in EVAL_SITES:
        d = paths.audio_dir("evaluation") / site
        files = sorted(p.name for p in d.glob("*.wav")) if d.exists() else []
        if not files:
            tag(f"W58: no audio for {site}")
            continue
        for _ in range(n):
            fn = files[int(rng.integers(len(files)))]
            dur = duration("evaluation", site, fn)
            if dur < CLIP_S + 1:
                continue
            out.append((site, fn, float(rng.uniform(0, dur - CLIP_S))))
    return out


def drift(a) -> None:
    from . import adapters
    D = d_calls(a.seed, a.quick)
    tag(f"W58: {len(D)} D-calls ({D.dataset.value_counts().to_dict()})")
    rows, erows = [], []
    clips = eval_clips(N_EVAL if not a.quick else 2, a.seed)
    for m in MODELS3:
        ad = adapters.load(m, a.device, test=(a.test and m == "yolo"))
        timer = common.Timer(f"W58 {m}", 120)
        for i, r in enumerate(D.itertuples()):
            x, box = lecture.label_clip(r)
            keep = (box.t0, box.t1)
            xs, names = [x, lecture.flatten(x, Z_BAND, box)], [("flat", 0.0)]
            for hz in SHIFTS:
                xs += [shift_band(x, hz, SHIFT_BAND, keep), shift_band(x, hz, SHIFT_CTRL, keep)]
                names += [("chorus", hz), ("control", hz)]
            sc = scores(ad, m, xs, box)
            s0 = max(float(sc[0]), 1e-6)
            for (band, hz), s in zip(names, sc[1:]):
                rows.append({"model": m, "label_id": int(r.label_id), "dataset": r.dataset, "band": band,
                             "shift_hz": hz, "score_ref": float(sc[0]), "score": float(s),
                             "loss": float((sc[0] - s) / s0)})
            timer.tick(i + 1, len(D))
        for j, (site, fn, t0) in enumerate(clips):
            x = common.read("evaluation", site, fn, t0, CLIP_S)
            xs = [x, p1.ssb_shift(x, EVAL_SHIFT), shift_band(x, EVAL_SHIFT, SHIFT_BAND),
                  shift_band(x, EVAL_SHIFT, SHIFT_CTRL)]
            evs = clip_events(ad, m, xs, thresholds(m, site))
            for cond, ev in zip(("original", "whole", "chorus_band", "control_band"), evs):
                for c in CLASSES:
                    erows.append({"model": m, "clip": j, "dataset": site, "condition": cond, "cls": c,
                                  "events": int(sum(e[2] == c for e in ev))})
    R, E = pd.DataFrame(rows), pd.DataFrame(erows)
    common.save_table(R, "shortcut_drift")
    common.save_table(E, "shortcut_drift_eval")
    report_drift(R, E)


def eval_gains(E: pd.DataFrame, m: str, cls: str = "d", seed: int = 0) -> dict:
    g = E[(E.model == m) & (E.cls == cls)].pivot_table(index="clip", columns="condition", values="events",
                                                       aggfunc="sum").fillna(0)
    if g.empty or "original" not in g:
        return {}

    def gains(t):
        o = float(t["original"].sum())
        return {k: (t[k].sum() - o) / o if o > 0 else np.nan for k in ("whole", "chorus_band", "control_band") if k in t}
    out = {"n_clips": len(g), "events_original": int(g["original"].sum()), **gains(g)}
    rng = np.random.default_rng(seed)
    boots = [gains(g.iloc[rng.integers(0, len(g), len(g))]) for _ in range(N_BOOT)]
    for k in ("whole", "chorus_band", "control_band"):
        v = np.array([b.get(k, np.nan) for b in boots])
        out[f"{k}_lo"], out[f"{k}_hi"] = np.nanpercentile(v, [2.5, 97.5]) if np.isfinite(v).any() else (np.nan, np.nan)
    return out


def report_drift(R: pd.DataFrame, E: pd.DataFrame) -> None:
    pd.set_option("display.width", 220)
    if R.empty:
        tag("W58: nothing")
        return
    med = R.pivot_table(index=["band", "shift_hz"], columns="model", values="loss", aggfunc="median")
    tag("W58 median relative D-score drop:\n" + med.round(3).to_string())
    for m in MODELS3:
        for hz in SHIFTS:
            c = R[(R.model == m) & (R.band == "chorus") & (R.shift_hz == hz)].sort_values("label_id")
            k = R[(R.model == m) & (R.band == "control") & (R.shift_hz == hz)].sort_values("label_id")
            if len(c):
                tag(f"W58 {m} {hz:+.1f} Hz: chorus {c.loss.median():.3f}, control {k.loss.median():.3f}, "
                    f"p {wilcoxon_greater(c.loss.to_numpy(), k.loss.to_numpy()):.2g} (n {len(c)})")
    n = R[R.model == "nave"]
    if len(n):
        c = n[(n.band == "chorus") & (n.shift_hz == -0.6)].sort_values("label_id")
        k = n[(n.band == "control") & (n.shift_hz == -0.6)].sort_values("label_id")
        p = wilcoxon_greater(c.loss.to_numpy(), k.loss.to_numpy())
        ok_a = c.loss.median() >= 0.02 and p < 0.01
        f = n[n.band == "flat"].loss.median()
        c15 = n[(n.band == "chorus") & (n.shift_hz == -1.5)].loss.median()
        tag(f"W58 (a) NAVE -0.6 Hz: median drop {c.loss.median():.3f} (2 % or more), p {p:.2g} (below 0.01): "
            f"{'supported' if ok_a else 'not supported'}"
            f"{'; refuted' if (c.loss.median() < 0.01 or not p < 0.05) else ''}")
        tag(f"W58 (b) NAVE -1.5 Hz: median drop {c15:.3f} against flattening {f:.3f} (half or more): "
            f"{'supported' if c15 >= 0.5 * f else 'not supported'}")
    y = R[(R.model == "yolo") & (R.band == "chorus")]
    if len(y):
        worst = y.groupby("shift_hz").loss.median().abs().max()
        tag(f"W58 (c) YOLO largest |median change| {worst:.3f} (within 0.01): {'supported' if worst <= 0.01 else 'not supported'}")
    for m in MODELS3:
        g = eval_gains(E, m)
        if not g:
            continue
        tag(f"W58 eval {m} D events: {g['events_original']} in {g['n_clips']} clips; gain whole "
            f"{g.get('whole', np.nan):+.2f} [{g.get('whole_lo', np.nan):+.2f}, {g.get('whole_hi', np.nan):+.2f}], "
            f"15-35 Hz only {g.get('chorus_band', np.nan):+.2f} [{g.get('chorus_band_lo', np.nan):+.2f}, "
            f"{g.get('chorus_band_hi', np.nan):+.2f}], 90-110 Hz only {g.get('control_band', np.nan):+.2f}")
        if m == "nave":
            w, b, k = g.get("whole", np.nan), g.get("chorus_band", np.nan), g.get("control_band", np.nan)
            ok = w > 0 and b >= 0.5 * w and k < 0.25 * w
            tag(f"W58 (d) NAVE band-only gain {b:+.2f} vs whole {w:+.2f} (half or more), control {k:+.2f} "
                f"(below a quarter): {'supported' if ok else 'not supported'}"
                f"{'; refuted' if (w > 0 and b < 0.25 * w) else ''}")


# =============================================================================== W59 origin

def origin(a) -> None:
    from ..phase1 import core
    rng = np.random.default_rng(a.seed)
    rows = []
    n_d = N_ORIGIN if not a.quick else 20
    n_z = N_ZCHECK if not a.quick else 10
    for split in ("train", "validation"):
        try:
            G = core.load_labels(split)
        except (ValueError, FileNotFoundError) as e:
            tag(f"W59: no labels for {split} ({e})")
            continue
        spans = {k: g[["start_s", "end_s"]].to_numpy() for k, g in G.groupby(["dataset", "filename", "cls"])}
        timer = common.Timer(f"W59 {split}", 120)
        for cls, n in (("d", n_d), ("bmabz", n_z)):
            S = spread(G[G.cls == cls], n, a.seed)
            for i, r in enumerate(S.itertuples()):
                dur = duration(split, r.dataset, r.filename)
                c = 0.5 * (r.start_s + r.end_s)
                if c - HALF_S < 0 or c + HALF_S > dur:
                    continue
                own = spans.get((r.dataset, r.filename, cls), np.zeros((0, 2)))
                u = None
                for _ in range(50):
                    v = float(rng.uniform(HALF_S, dur - HALF_S))
                    if np.all((v < own[:, 0] - MIN_GAP_S) | (v > own[:, 1] + MIN_GAP_S)):
                        u = v
                        break
                if u is None:
                    continue
                half = 0.5 * (r.end_s - r.start_s)
                lv, ab = chorus_db(split, r.dataset, r.filename, c, (r.start_s, r.end_s))
                lr, abr = chorus_db(split, r.dataset, r.filename, u, (u - half, u + half))
                rows.append({"split": split, "cls": cls, "label_id": int(r.label_id), "dataset": r.dataset,
                             "filename": r.filename, "time_s": c, "random_s": u, "level_call": lv, "level_random": lr,
                             "abs_call": ab, "abs_random": abr, "diff": lv - lr, "abs_diff": ab - abr})
                timer.tick(i + 1, len(S), cls)
    R = pd.DataFrame(rows)
    common.save_table(R, "shortcut_origin")
    report_origin(R)


def report_origin(R: pd.DataFrame) -> None:
    from scipy.stats import wilcoxon
    if R.empty:
        tag("W59: nothing")
        return
    for (split, cls), g in R.groupby(["split", "cls"]):
        p = float(wilcoxon(g["diff"]).pvalue) if len(g) >= 5 else np.nan
        site = g.groupby("dataset")["diff"].median()
        tag(f"W59 {split} {cls}: n {len(g)}, median paired difference {g['diff'].median():+.2f} dB (absolute 24-28 Hz "
            f"{g['abs_diff'].median():+.2f} dB), p {p:.2g}; sites positive {int((site > 0).sum())}/{len(site)}: "
            + ", ".join(f"{s} {v:+.2f}" for s, v in site.items()))
    g = R[(R.split == "train") & (R.cls == "d")]
    if len(g) >= 5:
        p = float(wilcoxon(g["diff"]).pvalue)
        site = g.groupby("dataset")["diff"].median()
        ok = g["diff"].median() >= 1.0 and p < 0.01 and (site > 0).mean() >= 2 / 3
        bad = g["diff"].median() < 0.5 or p >= 0.05
        tag(f"W59 training D-calls: {'supported' if ok else 'not supported'}{'; refuted' if bad else ''}")


# =============================================================================== W60 epochs

def epochs(a) -> None:
    from . import adapters
    from . import epochs as ep
    runs = ep.find_runs("base")
    plan = []
    for run in runs:
        inf = ep.info(run)
        files = ep.epoch_files(run)
        plan.append((inf["run"], inf["seed"], inf["best_epoch"], {e: files[e] for e in ep.pick_epochs(inf, ep.DEFAULT_EPOCHS)}))
    if not plan:
        if not a.test:
            tag("W60: no runs in checkpoints/nave_epochs, skipped")
            return
        w = paths.weights("nave")
        plan = [("test", 0, 2, {1: w, 2: w})]
        tag("W60: no epoch runs, using the default weights twice (test data)")
    D = d_calls(a.seed, a.quick)
    clips = []
    for r in D.itertuples():
        x, box = lecture.label_clip(r)
        clips.append((int(r.label_id), box, [x, lecture.flatten(x, Z_BAND, box), lecture.flatten(x, CTRL_BAND, box),
                                            remove_call(x, box)]))
    rows = []
    timer = common.Timer("W60", 120)
    n_all, done = sum(len(p[3]) for p in plan), 0
    for run, seed, best, eps in plan:
        for e, f in eps.items():
            ad = adapters.load("nave", a.device, weights=f)
            for lid, box, xs in clips:
                sc = scores(ad, "nave", xs, box)
                s0 = max(float(sc[0]), 1e-6)
                rows.append({"run": run, "seed": seed, "epoch": e, "best": e == best, "label_id": lid,
                             "score": float(sc[0]), "drop_chorus": float((sc[0] - sc[1]) / s0),
                             "drop_ctrl": float((sc[0] - sc[2]) / s0), "drop_call": float((sc[0] - sc[3]) / s0)})
            del ad
            done += 1
            timer.tick(done, n_all, f"{run} epoch {e}")
    R = pd.DataFrame(rows)
    common.save_table(R, "shortcut_epochs")
    report_epochs(R)


def epoch_summary(R: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (run, seed, e), g in R.groupby(["run", "seed", "epoch"]):
        rows.append({"run": run, "seed": seed, "epoch": e, "best": bool(g.best.any()), "score": g.score.median(),
                     "chorus": g.drop_chorus.median(), "control": g.drop_ctrl.median(), "call": g.drop_call.median(),
                     "p": wilcoxon_greater(g.drop_chorus, g.drop_ctrl)})
    return pd.DataFrame(rows)


def report_epochs(R: pd.DataFrame) -> None:
    if R.empty:
        tag("W60: nothing")
        return
    S = epoch_summary(R)
    tag("W60 per epoch (median drops):\n" + S.round(3).to_string(index=False))
    a_ok, a_bad, b_ok, b_n = 0, 0, 0, 0
    for run, g in S.groupby("run"):
        g = g.sort_values("epoch")
        b = g[g.best]
        if b.empty:
            continue
        b = b.iloc[0]
        a_ok += int(b.chorus >= 0.03 and b.p < 0.05)
        a_bad += int(b.chorus < 0.01 or not b.p < 0.05)
        hc = g[g.chorus >= 0.5 * b.chorus].epoch.min() if b.chorus > 0 else np.nan
        hk = g[g.call >= 0.5 * b.call].epoch.min() if b.call > 0 else np.nan
        if np.isfinite(hc) and np.isfinite(hk):
            b_n += 1
            b_ok += int(hc <= hk)
        tag(f"W60 {run}: best epoch {int(b.epoch)}, chorus {b.chorus:.3f} (control {b.control:.3f}, p {b.p:.2g}), call "
            f"{b.call:.3f}; half size reached at epoch {hc} (chorus) and {hk} (call)")
    n = S.run.nunique()
    tag(f"W60 (a) seeds with a chorus effect of 3 % or more at p < 0.05: {a_ok}/{n}: "
        f"{'supported' if a_ok == n else 'not supported'}{'; refuted' if a_bad else ''}")
    tag(f"W60 (b) chorus no later than the call: {b_ok}/{b_n}: {'supported' if b_ok >= 4 else 'not supported'}"
        f"{'; refuted' if b_n - b_ok >= 3 else ''}")


# =============================================================================== W61 cost

def fit_logit(X: np.ndarray, y: np.ndarray, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression by IRLS: coefficients and standard errors."""
    b = np.zeros(X.shape[1])
    H = np.eye(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        w = p * (1 - p) + 1e-9
        H = X.T @ (X * w[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def design(G: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    sites = sorted(G.dataset.unique())
    cols = [np.ones(len(G)), G.snr_db.to_numpy(float), np.log(G.duration.to_numpy(float)), G.chorus_db.to_numpy(float)]
    names = ["const", "snr_db", "log_duration", "chorus_db"]
    for s in sites[1:]:
        cols.append((G.dataset == s).to_numpy(float))
        names.append(f"site_{s}")
    return np.column_stack(cols), names


def cost(a) -> None:
    from scipy.stats import norm

    from . import adapters, events
    W = common.load_table("labels_wide_loso", phase=1)
    W = W[W.cls == "d"].copy()
    durs = events.file_durations()
    W["centre"] = 0.5 * (W.start_s + W.end_s)
    W["fd"] = [durs.get((d, f), 0.0) for d, f in zip(W.dataset, W.filename)]
    W["split"] = [paths.split_of_site(d) for d in W.dataset]
    for m in MODELS3:
        W[f"hit_{m}"] = W[f"hit_{m}"].fillna(False).astype(bool) if f"hit_{m}" in W else False
    fits = (W.centre - CENTRE_S >= 0) & (W.centre + CENTRE_S <= W.fd)
    try:
        E = common.load_table("event_outcomes_loso", phase=1)
    except FileNotFoundError:
        E = None
        tag("W61: no event_outcomes_loso, false alarms skipped")
    val = set(paths.SITES["validation"])
    n_cost = N_COST if not a.quick else 8
    crow, frow = [], []
    for m in MODELS3:
        ad = adapters.load(m, a.device, test=(a.test and m == "yolo"))
        F = W[fits & W[f"hit_{m}"]]
        if len(F) < 5:
            tag(f"W61 {m}: {len(F)} found D-calls, using all D-calls (test data)")
            F = W[fits]
        F = spread(F, n_cost, a.seed)
        timer = common.Timer(f"W61 calls {m}", 120)
        for i, r in enumerate(F.itertuples()):
            x, box = lecture.label_clip(r)
            ev = clip_events(ad, m, [x, lecture.flatten(x, Z_BAND, box), lecture.flatten(x, CTRL_BAND, box)],
                             thresholds(m, r.dataset))
            f0, fz, fc = (is_found(e, box.t0, box.t1) for e in ev)
            crow.append({"model": m, "label_id": int(r.label_id), "dataset": r.dataset, "snr_db": float(r.snr_db),
                         "found_orig": f0, "found_flat_z": fz, "found_flat_ctrl": fc})
            timer.tick(i + 1, len(F))
        if E is not None and not E.empty:
            fa = E[(E.model == m) & (E.cls == "d") & (E.gt_match < 0) & E.dataset.isin(val)]
            if "outcome" in fa:
                fa = fa[fa.outcome != "duplicate"]
            fa = fa.assign(centre=0.5 * (fa.start_s + fa.end_s))
            fa = fa.assign(fd=[durs.get((d, f), 0.0) for d, f in zip(fa.dataset, fa.filename)])
            fa = spread(fa[(fa.centre - CENTRE_S >= 0) & (fa.centre + CENTRE_S <= fa.fd)], n_cost, a.seed)
            for r in fa.itertuples():
                t0 = float(r.centre) - CENTRE_S
                x = common.read(paths.split_of_site(r.dataset), r.dataset, r.filename, t0, CLIP_S)
                box = Box(float(r.start_s - t0), float(r.end_s - t0), 999.0, -1.0, "d")
                ev = clip_events(ad, m, [x, lecture.flatten(x, Z_BAND, box), lecture.flatten(x, CTRL_BAND, box)],
                                 thresholds(m, r.dataset))
                f0, fz, fc = (is_found(e, box.t0, box.t1) for e in ev)
                frow.append({"model": m, "event_id": int(r.event_id), "dataset": r.dataset,
                             "outcome": getattr(r, "outcome", ""), "conf": float(r.conf), "present_orig": f0,
                             "present_flat_z": fz, "present_flat_ctrl": fc})
        del ad
    C, Fa = pd.DataFrame(crow), pd.DataFrame(frow)
    common.save_table(C, "shortcut_cost_calls")
    common.save_table(Fa, "shortcut_cost_fa")
    G = W[(W.centre - HALF_S >= 0) & (W.centre + HALF_S <= W.fd)].copy()
    if a.quick:
        G = G.head(60)
    lv = []
    timer = common.Timer("W61 chorus levels", 120)
    for i, r in enumerate(G.itertuples()):
        lv.append(chorus_db(r.split, r.dataset, r.filename, float(r.centre), (float(r.start_s), float(r.end_s)))[0])
        timer.tick(i + 1, len(G))
    G["chorus_db"] = lv
    G = G[np.isfinite(G.chorus_db) & np.isfinite(G.snr_db) & (G.duration > 0)]
    X, names = design(G)
    grow, coefs = [], {}
    for m in MODELS3:
        y = G[f"hit_{m}"].to_numpy(float)
        b, se = fit_logit(X, y)
        coefs[m] = b[names.index("chorus_db")]
        for nm, bb, ss in zip(names, b, se):
            grow.append({"model": m, "term": nm, "coef": float(bb), "se": float(ss),
                         "p_two": float(2 * norm.sf(abs(bb / ss))), "p_greater": float(norm.sf(bb / ss)), "n": len(G)})
    rng = np.random.default_rng(a.seed)
    k = names.index("chorus_db")
    diffs = []
    yn, yy = G.hit_nave.to_numpy(float), G.hit_yolo.to_numpy(float)
    for _ in range(N_BOOT if not a.quick else 50):
        idx = rng.integers(0, len(G), len(G))
        Xb = X[idx]
        keep = Xb.std(0) > 0
        keep[0] = True
        kk = int(np.sum(keep[:k + 1])) - 1
        diffs.append(fit_logit(Xb[:, keep], yn[idx])[0][kk] - fit_logit(Xb[:, keep], yy[idx])[0][kk])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    grow.append({"model": "nave-yolo", "term": "chorus_db", "coef": float(coefs["nave"] - coefs["yolo"]), "se": np.nan,
                 "p_two": np.nan, "p_greater": np.nan, "n": len(G), "lo": float(lo), "hi": float(hi)})
    Gl = pd.DataFrame(grow)
    common.save_table(Gl, "shortcut_cost_glm")
    common.save_table(G[["label_id", "dataset", "snr_db", "duration", "chorus_db", "hit_nave", "hit_whalevad",
                         "hit_yolo"]].reset_index(drop=True), "shortcut_cost_levels")
    report_cost(C, Fa, Gl)


def paired_counts(df: pd.DataFrame, base: str, z: str, c: str) -> dict:
    d = df[df[base]]
    lost_z, lost_c = ~d[z], ~d[c]
    k = int((lost_z & ~lost_c).sum())
    n = k + int((~lost_z & lost_c).sum())
    return {"n": len(d), "share_z": float(lost_z.mean()) if len(d) else np.nan,
            "share_c": float(lost_c.mean()) if len(d) else np.nan, "k": k, "n_disc": n, "p": binom_greater(k, n)}


def report_cost(C: pd.DataFrame, Fa: pd.DataFrame, Gl: pd.DataFrame) -> None:
    res = {}
    for m in MODELS3:
        if not C.empty and m in set(C.model):
            g = C[C.model == m]
            s = paired_counts(g, "found_orig", "found_flat_z", "found_flat_ctrl")
            res[("calls", m)] = s
            tag(f"W61 (a) {m}: {s['n']} of {len(g)} found in the clip; lost without 24-28 Hz {s['share_z']:.3f}, "
                f"without 100-104 Hz {s['share_c']:.3f}; discordant {s['k']}/{s['n_disc']}, p {s['p']:.2g}")
        if not Fa.empty and m in set(Fa.model):
            g = Fa[Fa.model == m]
            s = paired_counts(g, "present_orig", "present_flat_z", "present_flat_ctrl")
            res[("fa", m)] = s
            tag(f"W61 (b) {m}: {s['n']} of {len(g)} false alarms reproduced; gone without 24-28 Hz {s['share_z']:.3f}, "
                f"without 100-104 Hz {s['share_c']:.3f}; discordant {s['k']}/{s['n_disc']}, p {s['p']:.2g}")
    if not Gl.empty:
        g = Gl[Gl.term == "chorus_db"]
        tag("W61 (c) chorus coefficient (log odds per dB):\n" + g.round(4).to_string(index=False))
    s = res.get(("calls", "nave"))
    if s:
        tag(f"W61 (a) NAVE: {'supported' if s['share_z'] >= 0.05 and s['p'] < 0.05 else 'not supported'}"
            f"{'; refuted' if (s['share_z'] < 0.02 or not s['p'] < 0.05) else ''}")
    s = res.get(("fa", "nave"))
    if s:
        tag(f"W61 (b) NAVE: {'supported' if s['share_z'] >= 0.10 and s['p'] < 0.05 else 'not supported'}")
    if not Gl.empty:
        n = Gl[(Gl.model == "nave") & (Gl.term == "chorus_db")]
        d = Gl[Gl.model == "nave-yolo"]
        if len(n) and len(d):
            n, d = n.iloc[0], d.iloc[0]
            ok = n.coef > 0 and n.p_greater < 0.01 and d.lo > 0
            tag(f"W61 (c) NAVE coefficient {n.coef:+.4f} (p {n.p_greater:.2g}), NAVE minus YOLO {d.coef:+.4f} "
                f"[{d.lo:+.4f}, {d.hi:+.4f}]: {'supported' if ok else 'not supported'}"
                f"{'; refuted' if not (n.coef > 0 and n.p_greater < 0.01) else ''}")


# =============================================================================== W62 reach

def reach(a) -> None:
    from . import adapters
    D = d_calls(a.seed, a.quick)
    rows = []
    for m in MODELS3:
        ad = adapters.load(m, a.device, test=(a.test and m == "yolo"))
        timer = common.Timer(f"W62 {m}", 120)
        for i, r in enumerate(D.itertuples()):
            x, box = lecture.label_clip(r)
            xs = [x] + [flatten_far(x, Z_BAND, box, d) for d in REACH] + [flatten_far(x, CTRL_BAND, box, d) for d in REACH]
            sc = scores(ad, m, xs, box)
            s0 = max(float(sc[0]), 1e-6)
            for k, d in enumerate(REACH):
                rows.append({"model": m, "label_id": int(r.label_id), "dataset": r.dataset, "d_s": d,
                             "score_ref": float(sc[0]), "drop_z": float((sc[0] - sc[1 + k]) / s0),
                             "drop_ctrl": float((sc[0] - sc[1 + len(REACH) + k]) / s0)})
            timer.tick(i + 1, len(D))
    R = pd.DataFrame(rows)
    common.save_table(R, "shortcut_reach")
    report_reach(R)


def report_reach(R: pd.DataFrame) -> None:
    if R.empty:
        tag("W62: nothing")
        return
    S = R.groupby(["model", "d_s"]).agg(drop_z=("drop_z", "median"), drop_ctrl=("drop_ctrl", "median")).reset_index()
    S["p"] = [wilcoxon_greater(R[(R.model == r.model) & (R.d_s == r.d_s)].drop_z,
                               R[(R.model == r.model) & (R.d_s == r.d_s)].drop_ctrl) for r in S.itertuples()]
    tag("W62 median drops by distance:\n" + S.round(4).to_string(index=False))

    def get(m, d):
        g = S[(S.model == m) & (S.d_s == d)]
        return g.iloc[0] if len(g) else None
    n10 = get("nave", 10.0)
    if n10 is not None:
        ok = n10.drop_z >= 0.01 and n10.p < 0.05
        tag(f"W62 (a) NAVE at 10 s: drop {n10.drop_z:.3f}, p {n10.p:.2g}: {'supported' if ok else 'refuted'}")
    w0, w5 = get("whalevad", 0.0), get("whalevad", 5.0)
    if w0 is not None and w5 is not None:
        tag(f"W62 (b) Whale-VAD at 5 s: {w5.drop_z:.3f} against {w0.drop_z:.3f} at 0 s (below half): "
            f"{'supported' if w5.drop_z < 0.5 * w0.drop_z else 'not supported'}")
    y = S[S.model == "yolo"]
    if len(y):
        sig = y[(y.p < 0.05)]
        tag(f"W62 (c) YOLO distances with a drop above control at p < 0.05: {len(sig)}: "
            f"{'supported' if sig.empty else 'not supported'}")


# =============================================================================== figures

def _sl():
    from . import slides
    return slides


def fig_drift() -> None:
    sl = _sl()
    R, E = sl.table("shortcut_drift"), sl.table("shortcut_drift_eval")
    if R is None or R.empty:
        return
    plt = sl.plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(sl.W + 3, sl.H), gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.28})
    xs = sorted(set(SHIFTS) | {0.0})
    ax.axvspan(-0.6, 1.0, color=sl.LIGHT, zorder=0)
    ax.text(0.2, 0.98, "NAVE's Z-call window (W17)", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=12, color=sl.GREY)
    ax.axvline(-0.6, color=sl.ORANGE, lw=1.2, ls=":")
    ax.text(-0.62, 0.04, "2019/20\npitch", transform=ax.get_xaxis_transform(), ha="right", fontsize=12, color=sl.ORANGE)
    for m in MODELS3:
        g = R[(R.model == m) & (R.band == "chorus")].groupby("shift_hz").loss.median()
        k = R[(R.model == m) & (R.band == "control")].groupby("shift_hz").loss.median()
        y = [-100 * g.get(x, 0.0) for x in xs]
        yk = [-100 * k.get(x, 0.0) for x in xs]
        ax.plot(xs, y, "-o", color=sl.COLOURS[m], lw=2.6, ms=7, label=sl.MODEL_NAMES[m])
        ax.plot(xs, yk, "--", color=sl.COLOURS[m], lw=1.2, alpha=0.6)
        f = R[(R.model == m) & (R.band == "flat")].loss.median()
        if m == "nave":
            ax.axhline(-100 * f, color=sl.COLOURS[m], lw=1, ls=(0, (1, 2)))
            ax.text(xs[-1], -100 * f, " chorus removed", va="center", fontsize=12, color=sl.COLOURS[m])
    ax.axhline(0, color=sl.PALE, lw=1)
    ax.set_xlabel("15 to 35 Hz band moved by (Hz), the D-call untouched")
    ax.set_ylabel("D score change (%)")
    ax.set_title("Moving the 26 Hz band with the Z pitch barely moves the D score")
    ax.legend(loc="lower right")
    ax.text(0.01, 0.01, "dashed: 90 to 110 Hz moved instead", transform=ax.transAxes, fontsize=11, color=sl.GREY)
    if E is not None and not E.empty:
        labs = [("whole", "whole clip"), ("chorus_band", "15 to 35 Hz only"), ("control_band", "90 to 110 Hz only")]
        w = 0.26
        for j, m in enumerate(MODELS3):
            g = eval_gains(E, m)
            if not g:
                continue
            for i, (k, _) in enumerate(labs):
                v = 100 * g.get(k, np.nan)
                lo, hi = 100 * g.get(f"{k}_lo", np.nan), 100 * g.get(f"{k}_hi", np.nan)
                bx.bar(i + (j - 1) * w, v, w * 0.92, color=sl.COLOURS[m], alpha=1.0 if k != "control_band" else 0.45)
                bx.errorbar(i + (j - 1) * w, v, yerr=[[v - lo], [hi - v]], color=sl.INK, lw=1, capsize=2)
        bx.set_xticks(range(len(labs)), [t for _, t in labs], fontsize=12)
        bx.axhline(0, color=sl.PALE, lw=1)
        bx.set_ylabel("D events (% change)")
        bx.set_title("Kerguelen 2019/20 moved up 0.6 Hz:\nD events gained")
        bx.grid(axis="x", visible=False)
    sl.save(fig, "sc1_drift")


def fig_origin() -> None:
    sl = _sl()
    R = sl.table("shortcut_origin")
    if R is None or R.empty:
        return
    plt = sl.plt
    fig, ax = plt.subplots(figsize=(sl.W, sl.H))
    rng = np.random.default_rng(0)
    order = []
    for split in ("train", "validation"):
        g = R[(R.split == split) & (R.cls == "d")]
        order += [(split, s) for s in g.groupby("dataset")["diff"].median().sort_values().index]
    for i, (split, s) in enumerate(order):
        g = R[(R.split == split) & (R.cls == "d") & (R.dataset == s)]["diff"].dropna().to_numpy()
        z = R[(R.split == split) & (R.cls == "bmabz") & (R.dataset == s)]["diff"].dropna().to_numpy()
        col = sl.CLASS_COL["d"] if split == "train" else sl.MID
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(g)), g, s=6, color=col, alpha=0.25, lw=0)
        boots = [np.median(rng.choice(g, len(g))) for _ in range(300)] if len(g) else [np.nan]
        ax.errorbar(i, np.median(g) if len(g) else np.nan, yerr=[[np.median(g) - np.percentile(boots, 2.5)],
                                                                 [np.percentile(boots, 97.5) - np.median(g)]],
                    fmt="o", color=col, ms=9, lw=2, capsize=4, zorder=4)
        if len(z):
            ax.plot(i + 0.3, np.median(z), marker="D", color=sl.CLASS_COL["bmabz"], ms=7, zorder=4)
    ax.axhline(0, color=sl.PALE, lw=1)
    ax.set_xticks(range(len(order)), [f"{s}{'' if sp == 'train' else ' (dev)'}" for sp, s in order], rotation=35,
                  ha="right", fontsize=12)
    ax.set_ylabel("chorus around the D-call minus a random\ntime of the same hour (dB, 24-28 vs 30-34 Hz)")
    ax.set_title("Around D-calls the chorus is no louder than elsewhere in the same hour")
    ax.set_ylim(np.nanpercentile(R["diff"], 1) - 1, np.nanpercentile(R["diff"], 99) + 1)
    ax.text(0.99, 0.02, "dots: one D-call each; diamonds: the same for Z-calls", transform=ax.transAxes, ha="right",
            fontsize=11, color=sl.GREY)
    ax.grid(axis="x", visible=False)
    sl.save(fig, "sc2_origin")


def fig_epochs() -> None:
    sl = _sl()
    R = sl.table("shortcut_epochs")
    if R is None or R.empty:
        return
    plt = sl.plt
    S = epoch_summary(R)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(sl.W + 2, sl.H), gridspec_kw={"width_ratios": [2.4, 1], "wspace": 0.25})
    for a_, key, col, lab in ((ax, "chorus", sl.ORANGE, "24 to 28 Hz removed"), (ax, "control", sl.MID, "100 to 104 Hz removed"),
                              (bx, "call", sl.CLASS_COL["d"], "call removed")):
        for _, g in S.groupby("run"):
            g = g.sort_values("epoch")
            a_.plot(g.epoch, 100 * g[key], color=col, lw=1, alpha=0.35)
            b = g[g.best]
            if len(b):
                a_.plot(b.epoch, 100 * b[key], marker="*", ms=12, color=col, ls="")
        m = S.groupby("epoch")[key].median()
        a_.plot(m.index, 100 * m.to_numpy(), color=col, lw=3, label=lab)
    for a_ in (ax, bx):
        a_.set_xscale("log")
        a_.set_xticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
        a_.set_xlabel("training epoch")
    ax.set_ylabel("NAVE D score lost (%)")
    ax.set_ylim(-1, max(12, 100 * S.chorus.max() + 1))
    ax.set_title("All five seeds lean on 24 to 28 Hz from epoch 2 on")
    ax.legend(loc="upper right")
    bx.set_ylim(0, 105)
    bx.set_title("the call itself, for scale")
    ax.text(0.99, 0.02, "thin: one seed each; thick: median over seeds; stars: best epoch", transform=ax.transAxes,
            ha="right", fontsize=11, color=sl.GREY)
    sl.save(fig, "sc3_epochs")


def fig_cost() -> None:
    sl = _sl()
    C, Fa, Gl = sl.table("shortcut_cost_calls"), sl.table("shortcut_cost_fa"), sl.table("shortcut_cost_glm")
    if C is None or C.empty:
        return
    plt = sl.plt
    fig, axs = plt.subplots(1, 3, figsize=(sl.W + 4, sl.H), gridspec_kw={"wspace": 0.35})
    for ax, df, base, z, c, title in ((axs[0], C, "found_orig", "found_flat_z", "found_flat_ctrl",
                                       "found D-calls lost"),
                                      (axs[1], Fa, "present_orig", "present_flat_z", "present_flat_ctrl",
                                       "D false alarms gone")):
        if df is None or df.empty:
            ax.axis("off")
            continue
        for j, m in enumerate(MODELS3):
            if m not in set(df.model):
                continue
            s = paired_counts(df[df.model == m], base, z, c)
            ax.bar(j - 0.2, 100 * s["share_z"], 0.38, color=sl.COLOURS[m])
            ax.bar(j + 0.2, 100 * s["share_c"], 0.38, color=sl.COLOURS[m], alpha=0.35)
            ax.text(j - 0.2, 100 * s["share_z"], f"{100 * s['share_z']:.0f} %", ha="center", va="bottom", fontsize=12)
        ax.set_xticks(range(3), [sl.MODEL_NAMES[m] for m in MODELS3])
        ax.set_ylabel("%")
        ax.set_title(f"{title}\nwithout 24-28 Hz (dark), 100-104 Hz (light)", fontsize=14)
        ax.grid(axis="x", visible=False)
    ax = axs[2]
    if Gl is not None and not Gl.empty:
        g = Gl[(Gl.term == "chorus_db") & Gl.model.isin(MODELS3)].set_index("model")
        for j, m in enumerate(MODELS3):
            if m in g.index:
                r = g.loc[m]
                ax.errorbar(r.coef, j, xerr=1.96 * r.se, fmt="o", color=sl.COLOURS[m], ms=9, lw=2.2, capsize=4)
        ax.axvline(0, color=sl.PALE, lw=1)
        ax.set_yticks(range(3), [sl.MODEL_NAMES[m] for m in MODELS3])
        ax.set_ylim(-0.6, 2.6)
        ax.set_xlabel("log odds of a hit per dB of chorus")
        ax.set_title("more chorus, fewer hits (all dev D-calls,\nat equal SNR, duration and site)", fontsize=14)
    sl.save(fig, "sc4_cost")


def fig_reach() -> None:
    sl = _sl()
    R = sl.table("shortcut_reach")
    if R is None or R.empty:
        return
    plt = sl.plt
    fig, ax = plt.subplots(figsize=(sl.W, sl.H))
    for m in MODELS3:
        g = R[R.model == m].groupby("d_s").agg(z=("drop_z", "median"), c=("drop_ctrl", "median"))
        ax.plot(g.index, 100 * g.z, "-o", color=sl.COLOURS[m], lw=2.6, ms=8, label=sl.MODEL_NAMES[m])
        ax.plot(g.index, 100 * g.c, "--", color=sl.COLOURS[m], lw=1.2, alpha=0.6)
    ax.axhline(0, color=sl.PALE, lw=1)
    ax.set_xticks(REACH)
    ax.set_xlabel("chorus kept within this distance of the call (s), removed beyond")
    ax.set_ylabel("D score lost (%)")
    ax.set_title("NAVE reads the 26 Hz band only within 2 s of the call")
    ax.legend()
    ax.text(0.99, 0.95, "dashed: control band 100 to 104 Hz", transform=ax.transAxes, ha="right", fontsize=11,
            color=sl.GREY)
    sl.save(fig, "sc5_reach")


def figures(a=None) -> None:
    fig_drift()
    fig_origin()
    fig_epochs()
    fig_cost()
    fig_reach()


STEPS = {"drift": drift, "origin": origin, "epochs": epochs, "cost": cost, "reach": reach, "figures": figures}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+", choices=list(STEPS) + ["all"], metavar="step")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--quick", action="store_true", help="tiny sizes, for the synthetic test data")
    p.add_argument("--test", action="store_true", help="YOLO with random weights (no checkpoint, test data)")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    for s in (list(STEPS) if "all" in a.what else a.what):
        STEPS[s](a)


if __name__ == "__main__":
    main()
