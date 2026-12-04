"""Threshold audit of the Phase I comparisons (after W73, not registered).

    python -m aivis.phase2.thraudit run [--workers 8]     # every saved dev run with frame probabilities (CPU)
    python -m aivis.phase2.thraudit report                # tables thr_audit, thr_audit_summary
    python -m aivis.phase2.thraudit local                 # the three released models and E2 from Phase I sweep tables
    python -m aivis.phase2.thraudit labelfree             # W74: rate-ratio thresholds on table fix_sweep
    python -m aivis.phase2.thraudit calib                 # W75: peak score against SNR, kerguelen2014 against the rest
    python -m aivis.phase2.thraudit calib_d               # W76: the same for D, blue-whale D-calls and fin downsweeps apart
    python -m aivis.phase2.thraudit copies                # labels copied between dev sites, and what they do to Phase I D
    python -m aivis.phase2.thraudit copyfig               # slide da1_copied_labels (needs the dev audio)
    python -m aivis.phase2.thraudit verify                # W77: level under every copied box, chance matches, timing, grid
    python -m aivis.phase2.thraudit raven                 # the original ATBFL Raven tables (AADC), 2014 against 2015
    python -m aivis.phase2.thraudit library               # every library table against every other; duplicate dev labels
    python -m aivis.phase2.thraudit dclass                # the D class with blue whale D-calls, fin downsweeps and copies apart
    python -m aivis.phase2.thraudit neartie               # LOSO picks decided by a near tie, and what the runner-up would cost

With three dev sites, a LOSO threshold for one site is tuned on the other two, so F1 differences between runs carry
the luck of where the grid point falls (W73: a few hundredths). For every saved dev run (NAVE seeds, ladder rungs
A to C, AUG, NOMAG, LOGMAG, FINE; 2 s and centre pipelines) this recomputes the Phase I events (25-frame median,
thresholds 0.05 to 0.95), the official matching at IoU 0.3, and pooled F1 per class two ways: at LOSO thresholds
(the Phase I measure) and at each site's own best threshold (no transfer between sites; ties to the fewest false
alarms). Macro A is the mean class F1, macro B the F1 of mean precision and mean recall (Phase I definitions).
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from . import common
from .common import say

CLASSES = ("bmabz", "d", "bp")
LADDER = ("A", "B", "C")
MODELS = ("nave", "AUG", "NOMAG", "LOGMAG", "FINE")
PIPES = ("val_2s", "val_centre")


def tag(msg):
    say("thraudit", msg)


def runs() -> list[dict]:
    from ..phase1 import ablate, decode
    out = []
    for seed in ablate.SEEDS:
        for m in MODELS:
            for pipe in PIPES:
                out.append({"model": "D" if m == "nave" else m, "seed": seed, "pipeline": pipe,
                            "root": str(decode.model_root(m, seed) / pipe)})
        for rung in LADDER:
            out.append({"model": rung, "seed": seed, "pipeline": "val_2s", "root": str(ablate.dirs(rung, seed)["2s"])})
    val = paths.SITES["validation"]
    return [r for r in out if all((Path(r["root"]) / s / "frame_probs" / s).exists() for s in val)]


def best_row(g: pd.DataFrame) -> pd.Series:
    f = 2 * g.tp / (2 * g.tp + g.fp + g.fn).clip(lower=1)
    k = pd.DataFrame({"f": f.round(12), "fp": g.fp}).sort_values(["f", "fp"], ascending=[False, True]).index[0]
    return g.loc[k, ["tp", "fp", "fn"]]


def scores(sw: pd.DataFrame) -> list[dict]:
    """Pooled counts per class at LOSO thresholds and at each site's best threshold, from a Phase I sweep table."""
    from ..phase1 import build
    sites = sorted(sw.site.unique())
    rows = []
    for c in CLASSES:
        x = sw[sw.cls == c]
        lo, be = np.zeros(3), np.zeros(3)
        for s in sites:
            t = build.best_thr(x[x.site != s])
            g = x[x.site == s].groupby("thr")[["tp", "fp", "fn"]].sum()
            lo += g.loc[g.index[np.isclose(g.index, t)][0]].to_numpy(float)
            be += best_row(g).to_numpy(float)
        for way, v in (("loso", lo), ("best_per_site", be)):
            tp, fp, fn = v
            rows.append({"cls": c, "way": way, "tp": tp, "fp": fp, "fn": fn,
                         "precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tp / (tp + fn) if tp + fn else 0.0,
                         "f1": 2 * tp / max(2 * tp + fp + fn, 1)})
    return rows


def macros(T: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for k, g in T.groupby(keys + ["way"], sort=False):
        p, r = g.precision.mean(skipna=True), g.recall.mean()
        p = 0.0 if np.isnan(p) else p
        rows.append({**dict(zip(keys + ["way"], k)), "macro_A": g.f1.mean(),
                     "macro_B": 0.0 if not p + r else 2 * p * r / (p + r)})
    return pd.DataFrame(rows)


def one(r: dict) -> list[dict]:
    import torch
    from ..phase1 import core, seeds
    torch.set_num_threads(1)
    gt = core.load_labels("validation")
    val = paths.SITES["validation"]
    root = Path(r["root"])
    evs = {s: seeds.grid_events(root / s / "frame_probs" / s, s) for s in val}
    sw = seeds.sweep(evs, gt)
    return [{**{k: v for k, v in r.items() if k != "root"}, **x} for x in scores(sw)]


def run(a) -> None:
    todo = runs()
    tag(f"{len(todo)} runs with frame probabilities on all three dev sites")
    if not todo:
        return
    rows = []
    import multiprocessing as mp
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for i, out in enumerate(ex.map(one, todo), 1):
            rows += out
            if i % 5 == 0 or i == len(todo):
                tag(f"{i}/{len(todo)}")
    common.save_table(pd.DataFrame(rows), "thr_audit")
    report(a)


def report(a=None) -> None:
    T = common.load_table("thr_audit")
    M = macros(T, ["model", "seed", "pipeline"])
    common.save_table(M, "thr_audit_macros")
    pd.set_option("display.width", 200)
    W = M.pivot_table(index=["pipeline", "model", "seed"], columns="way", values=["macro_A", "macro_B"])
    S = W.groupby(level=[0, 1]).agg(["mean", "std"])
    tag("macro over 5 seeds, LOSO against each site's best threshold:\n" + S.round(3).to_string())
    rows = []
    for pipe in M.pipeline.unique():
        base = M[(M.pipeline == pipe) & (M.model == "D")].set_index(["seed", "way"])
        for m in M[M.pipeline == pipe].model.unique():
            if m == "D":
                continue
            x = M[(M.pipeline == pipe) & (M.model == m)].set_index(["seed", "way"])
            idx = x.index.intersection(base.index)
            for way in ("loso", "best_per_site"):
                k = [i for i in idx if i[1] == way]
                if not k:
                    continue
                d = (x.loc[k, "macro_B"] - base.loc[k, "macro_B"]).to_numpy()
                c = {cl: float(np.mean([T[(T.model == m) & (T.pipeline == pipe) & (T.seed == s) & (T.way == way) &
                                           (T.cls == cl)].f1.iloc[0] - T[(T.model == "D") & (T.pipeline == pipe) &
                                           (T.seed == s) & (T.way == way) & (T.cls == cl)].f1.iloc[0] for s, _ in k]))
                     for cl in CLASSES}
                rows.append({"pipeline": pipe, "model": m, "way": way, "seeds": len(k), "macro_B_diff": d.mean(),
                             "sd": d.std(ddof=1) if len(d) > 1 else np.nan, "seeds_up": int((d > 0).sum()),
                             **{f"{cl}_f1_diff": v for cl, v in c.items()}})
    R = pd.DataFrame(rows)
    common.save_table(R, "thr_audit_summary")
    tag("against NAVE (rung D, same seeds and pipeline):\n" + R.round(3).to_string(index=False))


def local(a=None) -> None:
    """The three released models (Phase I sweep table) and E2 centre stitching (e2_sweep), no model runs."""
    rows = []
    for name, f in (("phase1", "sweep.parquet"), ("e2", "e2_sweep.parquet")):
        p = paths.OUTPUTS / "phase1" / "tables" / f
        if not p.exists():
            tag(f"{p} missing")
            continue
        sw = pd.read_parquet(p)
        if "iou" in sw:
            sw = sw[np.isclose(sw.iou, 0.3)]
        for m in sw.model.unique():
            rows += [{"source": name, "model": m, **x} for x in scores(sw[sw.model == m])]
    T = pd.DataFrame(rows)
    common.save_table(T, "thr_audit_local")
    M = macros(T, ["source", "model"])
    pd.set_option("display.width", 200)
    tag("per class:\n" + T.pivot_table(index=["source", "model", "cls"], columns="way", values="f1").round(3).to_string())
    tag("macro:\n" + M.pivot_table(index=["source", "model"], columns="way", values=["macro_A", "macro_B"]).round(3)
        .to_string())


# ------------------------------------------------------------------------------------------- W74

REF_THR = 0.5


def labelfree_thresholds(sw: pd.DataFrame) -> dict:
    """Per (site, class): LOSO threshold, rate-ratio threshold (no labels of the site), best threshold of the site."""
    from ..phase1 import build
    sites = sorted(sw.site.unique())
    out = {}
    for c in CLASSES:
        x = sw[sw.cls == c]
        n = x.assign(ev=x.tp + x.fp).groupby(["site", "thr"]).ev.sum()
        grid = np.array(sorted(x.thr.unique()))
        ref = grid[np.argmin(abs(grid - REF_THR))]
        for s_ in sites:
            other = x[x.site != s_]
            t = build.best_thr(other)
            no = n.drop(s_, level=0).groupby(level=1).sum()
            target = no[t] / max(no[ref], 1)
            own = n[s_] / max(n[s_][ref], 1)
            tr = float(own.index[np.argmin(abs(own.to_numpy() - target))])
            g = x[x.site == s_].groupby("thr")[["tp", "fp", "fn"]].sum()
            out[(s_, c)] = {"loso": t, "ratio": tr, "best": float(best_row(g).name), "target": target}
    return out


def labelfree(a=None) -> None:
    S = common.load_table("fix_sweep")
    S = S[S.condition == "original"]
    rows, thr_rows = [], []
    for m in sorted(S.model.unique()):
        sw = S[S.model == m].groupby(["site", "cls", "thr"])[["tp", "fp", "fn"]].sum().reset_index()
        th = labelfree_thresholds(sw)
        for (s_, c), v in th.items():
            thr_rows.append({"model": m, "site": s_, "cls": c, **v})
        for way in ("loso", "ratio", "best"):
            for c in CLASSES:
                tot = np.zeros(3)
                for s_ in sorted(sw.site.unique()):
                    g = sw[(sw.site == s_) & (sw.cls == c)].set_index("thr")[["tp", "fp", "fn"]]
                    k = g.index[np.isclose(g.index, th[(s_, c)][way])][0]
                    tot += g.loc[k].to_numpy(float)
                rows.append({"model": m, "way": way, "cls": c, "f1": 2 * tot[0] / max(2 * tot[0] + tot[1] + tot[2], 1)})
    R = pd.DataFrame(rows)
    common.save_table(R, "thr_labelfree")
    common.save_table(pd.DataFrame(thr_rows), "thr_labelfree_thresholds")
    pd.set_option("display.width", 200)
    P = R.pivot_table(index=["model", "cls"], columns="way", values="f1")
    P["ratio_minus_loso"] = P.ratio - P.loso
    P["gap_closed"] = (P.ratio - P.loso) / (P.best - P.loso).where((P.best - P.loso).abs() > 1e-9)
    tag("W74 pooled F1 with LOSO, rate-ratio and per-site best thresholds:\n" + P.round(3).to_string())
    tag("W74 thresholds per site:\n" + pd.DataFrame(thr_rows).pivot_table(
        index=["model", "cls"], columns="site", values=["loso", "ratio", "best"]).round(2).to_string())
    nave = [m for m in ("nave", "nave_s0", "nave_s1", "nave_s42", "nave_s1337") if m in P.index.get_level_values(0)]
    if len(nave) < 5:
        tag(f"W74: only {nave}, no verdict")
        return
    z = P.loc[[(m, "bmabz") for m in nave]]
    up = int((z.ratio_minus_loso > 0).sum())
    closed = float(z.ratio_minus_loso.mean() / (z.best - z.loso).mean())
    other = {c: float(P.loc[[(m, c) for m in nave]].ratio_minus_loso.mean()) for c in ("d", "bp")}
    ok = up >= 4 and closed >= 1 / 3 and all(abs(v) < 0.01 for v in other.values())
    tag(f"W74 NAVE Z/A/B: higher with rate-ratio thresholds in {up} of 5 seeds (4 needed), mean change "
        f"{z.ratio_minus_loso.mean():+.3f}, closes {closed:.0%} of the gap (a third needed); D {other['d']:+.3f}, "
        f"BP {other['bp']:+.3f} (below 0.01): {'supported' if ok else 'not supported'}"
        f"{'; refuted' if z.ratio_minus_loso.mean() <= 0 else ''}")


# ------------------------------------------------------------------------------------------- W75

K14 = "kerguelen2014"
BIN_DB, MIN_N, CLOSE, FAR = 3.0, 30, 0.05, 0.1


def calib(a=None) -> None:
    lab = common.load_table("labels_validation", phase=1)
    out = common.load_table("label_outcomes_loso", phase=1)
    rows, med = [], []
    rng = np.random.default_rng(0)
    for m in ("nave", "whalevad", "yolo"):
        x = out[out.model == m][["label_id", "peak"]].merge(lab[["label_id", "dataset", "cls", "snr_db"]], on="label_id")
        x = x[np.isfinite(x.snr_db)]
        for c in CLASSES:
            g = x[x.cls == c]
            for s_, h in g.groupby("dataset"):
                med.append({"model": m, "cls": c, "site": s_, "labels": len(h), "median_snr": h.snr_db.median(),
                            "median_peak": h.peak.median()})
            g = g.assign(bin=np.floor(g.snr_db / BIN_DB) * BIN_DB, k14=g.dataset == K14)
            for b, h in g.groupby("bin"):
                k, o = h[h.k14].peak.to_numpy(), h[~h.k14].peak.to_numpy()
                if len(k) < MIN_N or len(o) < MIN_N:
                    continue
                d = np.median(k) - np.median(o)
                bs = [np.median(rng.choice(k, len(k))) - np.median(rng.choice(o, len(o))) for _ in range(500)]
                rows.append({"model": m, "cls": c, "snr_bin": b, "n_k14": len(k), "n_other": len(o),
                             "median_k14": np.median(k), "median_other": np.median(o), "diff": d,
                             "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    R, Mx = pd.DataFrame(rows), pd.DataFrame(med)
    common.save_table(R, "thr_calib")
    common.save_table(Mx, "thr_calib_sites")
    pd.set_option("display.width", 200)
    tag("W75 per site: median SNR and median peak of the labels:\n" +
        Mx.pivot_table(index=["model", "cls"], columns="site", values=["median_snr", "median_peak"]).round(2).to_string())
    tag("W75 kerguelen2014 against the other two sites, per 3 dB SNR bin:\n" + R.round(3).to_string(index=False))
    z = Mx[(Mx.model == "nave") & (Mx.cls == "bmabz")].set_index("site").median_snr
    r = R[(R.model == "nave") & (R.cls == "bmabz")]
    if r.empty or K14 not in z.index:
        return
    a_ok = all(z[K14] < z[s_] for s_ in z.index if s_ != K14)
    close = int((r["diff"].abs() <= CLOSE).sum())
    far = int((r["diff"] < -FAR).sum())
    b_ok = close >= 2 / 3 * len(r)
    tag("W75 NAVE Z/A/B: (a) median SNR " + ", ".join(f"{k} {v:.1f} dB" for k, v in z.items()) +
        f" (kerguelen2014 lowest: {'yes' if a_ok else 'no'}); (b) within 0.05 in {close} of {len(r)} bins (two thirds "
        f"needed), lower by more than 0.1 in {far}: {'supported' if a_ok and b_ok else 'not supported'}"
        f"{'; refuted' if far >= len(r) / 2 else ''}")


# ------------------------------------------------------------------------------------------- W76

def calib_d(a=None) -> None:
    lab = common.load_table("labels_validation", phase=1)
    out = common.load_table("label_outcomes_loso", phase=1)
    rng = np.random.default_rng(0)
    rows, rec = [], []
    for m in ("nave", "whalevad", "yolo"):
        x = out[out.model == m][["label_id", "peak", "outcome"]].merge(
            lab[["label_id", "dataset", "cls", "fine", "snr_db"]], on="label_id")
        x = x[(x.cls == "d") & np.isfinite(x.snr_db)]
        for (s_, f), h in x.groupby(["dataset", "fine"]):
            rec.append({"model": m, "site": s_, "fine": f, "labels": len(h), "recall": (h.outcome == "hit").mean(),
                        "median_peak": h.peak.median(), "median_snr": h.snr_db.median()})
        x = x.assign(bin=np.floor(x.snr_db / BIN_DB) * BIN_DB)
        g = x[x.fine == "bmd"]
        for b, h in g.groupby("bin"):
            k, o = h[h.dataset == K14].peak.to_numpy(), h[h.dataset != K14].peak.to_numpy()
            if len(k) < MIN_N or len(o) < MIN_N:
                continue
            bs = [np.median(rng.choice(k, len(k))) - np.median(rng.choice(o, len(o))) for _ in range(500)]
            rows.append({"model": m, "test": "bmd: kerguelen2014 minus others", "site": "", "snr_bin": b, "n_a": len(k),
                         "n_b": len(o), "diff": np.median(k) - np.median(o), "lo": np.percentile(bs, 2.5),
                         "hi": np.percentile(bs, 97.5)})
        for s_ in sorted(x.dataset.unique()):
            g = x[x.dataset == s_]
            for b, h in g.groupby("bin"):
                p_, q = h[h.fine == "bpd"].peak.to_numpy(), h[h.fine == "bmd"].peak.to_numpy()
                if len(p_) < MIN_N or len(q) < MIN_N:
                    continue
                bs = [np.median(rng.choice(p_, len(p_))) - np.median(rng.choice(q, len(q))) for _ in range(500)]
                rows.append({"model": m, "test": "bpd minus bmd", "site": s_, "snr_bin": b, "n_a": len(p_),
                             "n_b": len(q), "diff": np.median(p_) - np.median(q), "lo": np.percentile(bs, 2.5),
                             "hi": np.percentile(bs, 97.5)})
    R, Q = pd.DataFrame(rows), pd.DataFrame(rec)
    common.save_table(R, "thr_calib_d")
    common.save_table(Q, "thr_calib_d_recall")
    pd.set_option("display.width", 200)
    tag("W76 D labels per site and fine label (recall at LOSO thresholds, median peak, median SNR):\n" +
        Q.round(3).to_string(index=False))
    tag("W76 per 3 dB SNR bin:\n" + R.round(3).to_string(index=False))
    r = R[(R.model == "nave") & (R.test.str.startswith("bmd"))]
    b = R[(R.model == "nave") & (R.test == "bpd minus bmd")]
    if r.empty:
        return
    close = int((r["diff"].abs() <= CLOSE).sum())
    far = int((r["diff"] < -FAR).sum())
    a_ok = close >= 2 / 3 * len(r)
    b_ok = len(b) > 0 and bool((b["diff"] < 0).all())
    tag(f"W76 NAVE: (a) bmd within 0.05 in {close} of {len(r)} bins (two thirds needed), lower by more than 0.1 in "
        f"{far}; (b) bpd below bmd in {int((b['diff'] < 0).sum())} of {len(b)} bins (all needed): "
        f"{'supported' if a_ok and b_ok else 'not supported'}{'; refuted' if far >= len(r) / 2 else ''}")


# ------------------------------------------------------------------------------- copied labels (after W76)

def copies(a=None) -> None:
    """Dev labels whose box (duration, low and high frequency, fine label) repeats at another dev site, how the copies
    map file to file, their SNR, and Phase I D scores with the copies taken out (thresholds as in Phase I)."""
    T = common.P1_TABLES
    lab = pd.read_parquet(T / "labels_validation.parquet")
    out = pd.read_parquet(T / "label_outcomes_loso.parquet")
    rank = pd.read_parquet(T / "ranking.parquet")
    key = list(zip(lab.duration.round(3), lab.low_frequency.round(2), lab.high_frequency.round(2), lab.fine))
    lab = lab.assign(key=key)
    sites = sorted(lab.dataset.unique())
    rows = []
    for i, a_ in enumerate(sites):
        for b_ in sites[i + 1:]:
            A, B = lab[lab.dataset == a_], lab[lab.dataset == b_]
            n = B[B.key.isin(set(A.key))]
            for f, k in n.fine.value_counts().items():
                rows.append({"site_a": a_, "site_b": b_, "fine": f, "labels_b_with_same_box_in_a": int(k),
                             "labels_b_of_that_fine": int((B.fine == f).sum()),
                             "median_snr_a": A[A.key.isin(set(n.key)) & (A.fine == f)].snr_db.median(),
                             "median_snr_b": n[n.fine == f].snr_db.median()})
    C = pd.DataFrame(rows)
    common.save_table(C, "thr_label_copies")
    pd.set_option("display.width", 200)
    tag("dev labels with an identical box at another dev site:\n" + C.round(2).to_string(index=False))
    big = C[C.labels_b_with_same_box_in_a == C.labels_b_of_that_fine]
    if big.empty:
        return
    r = big.iloc[0]
    phantom = set(lab[(lab.dataset == r.site_b) & (lab.fine == r.fine)].label_id)
    n = len(phantom)
    res = []
    for m in ("nave", "whalevad", "yolo"):
        x = rank[(rank.model == m) & (rank.thresholds == "loso") & np.isclose(rank.iou, 0.3)]
        hits = int(((out.model == m) & out.label_id.isin(phantom) & (out.outcome == "hit")).sum())
        P = x[x.dataset.isin(paths.SITES["validation"])].groupby("cls")[["tp", "fp", "fn"]].sum().astype(float)
        Q = P.copy()
        Q.loc["d", ["tp", "fp", "fn"]] = [P.loc["d", "tp"] - hits, P.loc["d", "fp"] + hits, P.loc["d", "fn"] - (n - hits)]
        g = x[(x.dataset == r.site_b) & (x.cls == "d")].iloc[0]
        tp2, fp2, fn2 = g.tp - hits, g.fp + hits, g.fn - (n - hits)

        def mb(P):
            p, q = (P.tp / (P.tp + P.fp)).mean(), (P.tp / (P.tp + P.fn)).mean()
            return 2 * p * q / (p + q)
        res.append({"model": m, "copies_hit": hits, "site_d_f1": 2 * g.tp / (2 * g.tp + g.fp + g.fn),
                    "site_d_f1_without": 2 * tp2 / (2 * tp2 + fp2 + fn2),
                    "dev_d_f1": 2 * P.loc["d", "tp"] / (2 * P.loc["d", "tp"] + P.loc["d", "fp"] + P.loc["d", "fn"]),
                    "dev_d_f1_without": 2 * Q.loc["d", "tp"] / (2 * Q.loc["d", "tp"] + Q.loc["d", "fp"] + Q.loc["d", "fn"]),
                    "macro_B": mb(P), "macro_B_without": mb(Q)})
    R = pd.DataFrame(res)
    common.save_table(R, "thr_label_copies_effect")
    tag(f"Phase I D with the {n} copied {r.fine} labels of {r.site_b} taken out (Phase I LOSO thresholds kept):\n"
        + R.round(3).to_string(index=False))


def copyfig(a=None) -> None:
    """Spectrograms of the same 30 s of a kerguelen2014 file and of the kerguelen2015 file its labels were copied to."""
    import soundfile as sf
    from matplotlib.patches import Rectangle
    from scipy.signal import spectrogram
    from . import slides as sl
    plt = sl.plt
    lab = pd.read_parquet(common.P1_TABLES / "labels_validation.parquet")
    pairs = [("kerguelen2014", "2014-03-25T01-00-00_000.wav"), ("kerguelen2015", "2015-03-12T11-00-00_000.wav")]
    t0, t1 = 712.0, 742.0
    fig, axes = plt.subplots(2, 1, figsize=(sl.W, sl.H + 0.6), sharex=True, gridspec_kw={"hspace": 0.28})
    for ax, (site, f) in zip(axes, pairs):
        x, sr = sf.read(str(paths.audio_dir("validation") / site / f), dtype="float64")
        seg = x[int(t0 * sr): int(t1 * sr)]
        fr, tt, P = spectrogram(seg - seg.mean(), sr, nperseg=256, noverlap=224)
        L = 10 * np.log10(P + 1e-12)
        ax.pcolormesh(tt + t0, fr, L, shading="auto", cmap="Greys", vmin=np.percentile(L, 20), vmax=np.percentile(L, 99.7))
        g = lab[(lab.dataset == site) & (lab.filename == f) & (lab.end_s > t0) & (lab.start_s < t1)]
        for r in g.itertuples():
            ax.add_patch(Rectangle((r.start_s, r.low_frequency), r.end_s - r.start_s, r.high_frequency - r.low_frequency,
                                   fill=False, lw=1.6, ec=sl.CLASS_COL[r.cls]))
        snr = g[g.fine == "bpd"].snr_db.median()
        ax.set_xlim(t0, t1)
        ax.set_ylim(10, 100)
        ax.set_ylabel("Hz")
        ax.set_title(f"{site}  {f[:-4]}  (fin downsweep boxes in red, median SNR {snr:+.1f} dB)", fontsize=13, loc="left")
    axes[-1].set_xlabel("seconds into the file")
    fig.suptitle("The same fin-downsweep boxes in 2014 and 2015: copied labels", fontsize=15, y=1.0)
    sl.save(fig, "da1_copied_labels")


# ------------------------------------------------------------------------------------------- W77

def box_level(P: np.ndarray, centre: np.ndarray, busy: np.ndarray, t0: float, t1: float, lo: float, hi: float,
              ctx_s: float = 5.0) -> float:
    """Mean band level inside the box over the mean level of the same band in ctx_s before and after (dB),
    frames inside any other labelled box left out of the context."""
    from ..phase1 import build
    band = (build.FREQS >= max(lo, 1)) & (build.FREQS <= min(hi, 124))
    if not band.any():
        return np.nan
    bp = P[band].mean(axis=0)
    inside = (centre >= t0) & (centre <= t1)
    if not inside.any():
        inside[np.clip(np.searchsorted(centre, t0), 0, len(centre) - 1)] = True
    ctx = (((centre >= t0 - ctx_s) & (centre < t0)) | ((centre > t1) & (centre <= t1 + ctx_s))) & ~busy
    if ctx.sum() < 5:
        return np.nan
    return float(10 * np.log10(bp[inside].mean() / bp[ctx].mean()))


def verify(a=None) -> None:
    import hashlib
    import soundfile as sf
    from ..phase1 import build, core
    lab = core.load_labels("validation")
    tr = core.load_labels("train")
    rng = np.random.default_rng(0)
    # (b) chance: identical boxes between every pair of train and dev sites, per fine label
    al = pd.concat([lab, tr], ignore_index=True)
    al = al.assign(key=list(zip((al.end_s - al.start_s).round(3), al.low_frequency.round(2), al.high_frequency.round(2))))
    sites = sorted(al.dataset.unique())
    pairs = []
    for i, x in enumerate(sites):
        for y in sites[i + 1:]:
            for f in sorted(set(al[al.dataset == x].fine) & set(al[al.dataset == y].fine)):
                A, B = al[(al.dataset == x) & (al.fine == f)], al[(al.dataset == y) & (al.fine == f)]
                ka, kb = set(A.key), set(B.key)
                pairs.append({"site_a": x, "site_b": y, "fine": f, "n_a": len(A), "n_b": len(B),
                              "b_with_box_in_a": int(B.key.isin(ka).sum()), "a_with_box_in_b": int(A.key.isin(kb).sum())})
    C = pd.DataFrame(pairs)
    C["share"] = C[["b_with_box_in_a", "a_with_box_in_b"]].max(axis=1) / C[["n_a", "n_b"]].min(axis=1)
    common.save_table(C, "thr_verify_pairs")
    bpd = C[(C.site_a == "kerguelen2014") & (C.site_b == "kerguelen2015") & (C.fine == "bpd")].iloc[0]
    rest = C[~((C.site_a == "kerguelen2014") & (C.site_b == "kerguelen2015") & (C.fine == "bpd"))]
    pd.set_option("display.width", 200)
    tag(f"W77 (b) kerguelen2015 bpd with an identical box at kerguelen2014: {bpd.b_with_box_in_a} of {bpd.n_b}; "
        f"largest share among the other {len(rest)} site and label pairs: {rest.share.max():.4f}\n" +
        rest.sort_values("share", ascending=False).head(8).round(4).to_string(index=False))
    # after the registered (b): matched boxes that also share a file pair and a time shift (copies, not chance)
    runs_ = []
    for x, y, f in C[C.b_with_box_in_a > 0][["site_a", "site_b", "fine"]].itertuples(index=False):
        A, B = al[(al.dataset == x) & (al.fine == f)], al[(al.dataset == y) & (al.fine == f)]
        jj = B.merge(A, on="key", suffixes=("_b", "_a"))
        jj = jj.assign(shift=(jj.start_s_b - jj.start_s_a).round(2))
        g = jj.groupby(["filename_a", "filename_b", "shift"]).size()
        runs_.append({"site_a": x, "site_b": y, "fine": f, "matched": len(jj), "in_runs_of_2plus": int(g[g >= 2].sum()),
                      "largest_run": int(g.max()), "distinct_durations_b": int(B.key.map(lambda k: k[0]).nunique()),
                      "labels_b": len(B)})
    U = pd.DataFrame(runs_).sort_values("in_runs_of_2plus", ascending=False)
    common.save_table(U, "thr_verify_runs")
    tag("W77 after (b): identical boxes that also share a file pair and a time shift with another one:\n" +
        U.head(8).to_string(index=False))
    # (c) timing: gaps between consecutive copies inside matched file pairs
    k4 = lab[(lab.dataset == "kerguelen2014") & (lab.fine == "bpd")].assign(d=lambda v: (v.end_s - v.start_s).round(3))
    k5 = lab[(lab.dataset == "kerguelen2015") & (lab.fine == "bpd")].assign(d=lambda v: (v.end_s - v.start_s).round(3))
    j = k5.merge(k4, on=["d", "low_frequency", "high_frequency"], suffixes=("_15", "_14"))
    j = j.assign(shift=(j.start_s_15 - j.start_s_14).round(3))
    same_gaps, total = 0, 0
    for (f4, f5, sh), g in j.groupby(["filename_14", "filename_15", "shift"]):
        if len(g) < 2:
            continue
        g = g.sort_values("start_s_14")
        same_gaps += int(np.isclose(np.diff(g.start_s_14), np.diff(g.start_s_15), atol=1e-3).sum())
        total += len(g) - 1
    tag(f"W77 (c) gaps between consecutive copies identical to the ms: {same_gaps} of {total} "
        f"(shifts between the years: {j['shift'].value_counts().head(6).to_dict()})")
    # (a) level under every box, both years, and a null of random boxes in the 2015 files
    rows = []
    for site in ("kerguelen2014", "kerguelen2015"):
        g_site = lab[lab.dataset == site]
        for f, g in g_site[g_site.fine == "bpd"].groupby("filename"):
            x, sr = sf.read(str(paths.audio_dir("validation") / site / f), dtype="float64")
            P = build.power_spec(x - x.mean())
            centre = np.arange(P.shape[1]) * build.HOP / 250 + build.NFFT / 500
            allf = g_site[g_site.filename == f]
            for r in g.itertuples():
                busy = np.zeros(len(centre), bool)
                for q in allf.itertuples():
                    if q.label_id != r.label_id:
                        busy |= (centre >= q.start_s) & (centre <= q.end_s)
                rows.append({"site": site, "kind": "label", "filename": f, "label_id": r.label_id,
                             "level_db": box_level(P, centre, busy, r.start_s, r.end_s, r.low_frequency, r.high_frequency)})
                if site == "kerguelen2015":
                    dur, T = r.end_s - r.start_s, len(x) / sr
                    t = rng.uniform(10, T - dur - 10)
                    busy = np.zeros(len(centre), bool)
                    for q in allf.itertuples():
                        busy |= (centre >= q.start_s) & (centre <= q.end_s)
                    rows.append({"site": site, "kind": "random box", "filename": f, "label_id": -1,
                                 "level_db": box_level(P, centre, busy, t, t + dur, r.low_frequency, r.high_frequency)})
    L = pd.DataFrame(rows)
    common.save_table(L, "thr_verify")
    s4 = L[(L.site == "kerguelen2014") & (L.kind == "label")].level_db.dropna()
    s5 = L[(L.site == "kerguelen2015") & (L.kind == "label")].level_db.dropna()
    nz = L[L.kind == "random box"].level_db.dropna()
    tag(f"W77 (a) level inside the box over 5 s around (dB): kerguelen2014 median {s4.median():+.2f} (n {len(s4)}, "
        f"above +3 dB {np.mean(s4 > 3):.0%}); kerguelen2015 median {s5.median():+.2f} (n {len(s5)}, below +1 dB "
        f"{np.mean(s5 < 1):.0%}); random boxes in the 2015 files median {nz.median():+.2f} (below +1 dB {np.mean(nz < 1):.0%})")
    md5 = {f.name: hashlib.md5(f.read_bytes()).hexdigest()
           for sp in ("validation", "train") for f in sorted(paths.annotations_dir(sp).glob("*.csv"))}
    tag("annotation files md5: " + ", ".join(f"{k} {v}" for k, v in md5.items()))
    a_ok = s4.median() >= 3 and abs(s5.median()) <= 1 and np.mean(s5 < 1) >= 0.8
    b_ok = bpd.b_with_box_in_a == bpd.n_b and rest.share.max() <= 0.01
    c_ok = total > 0 and same_gaps == total
    tag(f"W77: (a) {'yes' if a_ok else 'no'}, (b) {'yes' if b_ok else 'no'}, (c) {'yes' if c_ok else 'no'}: "
        f"{'supported' if a_ok and b_ok and c_ok else 'not supported'}{'; refuted' if s5.median() >= 3 else ''}")
    copygrid(lab, j)


def copygrid(lab: pd.DataFrame, j: pd.DataFrame, n: int = 12) -> None:
    """Spectrogram thumbnails of random copy pairs, 2014 above 2015."""
    import soundfile as sf
    from matplotlib.patches import Rectangle
    from scipy.signal import spectrogram
    from . import slides as sl
    plt = sl.plt
    pick = j.sample(n, random_state=1).sort_values(["filename_14", "start_s_14"])
    fig, axes = plt.subplots(2, n, figsize=(sl.W + 3, 4.2), gridspec_kw={"hspace": 0.12, "wspace": 0.06})
    cache = {}
    for k, r in enumerate(pick.itertuples()):
        for row, (site, f, t0, t1) in enumerate((("kerguelen2014", r.filename_14, r.start_s_14, r.end_s_14),
                                                 ("kerguelen2015", r.filename_15, r.start_s_15, r.end_s_15))):
            if (site, f) not in cache:
                x, sr = sf.read(str(paths.audio_dir("validation") / site / f), dtype="float64")
                cache[(site, f)] = (x - x.mean(), sr)
            x, sr = cache[(site, f)]
            a0, a1 = max(0, int((t0 - 3) * sr)), int((t1 + 3) * sr)
            fr, tt, P = spectrogram(x[a0:a1], sr, nperseg=128, noverlap=112)
            Lg = 10 * np.log10(P + 1e-12)
            ax = axes[row, k]
            ax.pcolormesh(tt + a0 / sr, fr, Lg, shading="auto", cmap="Greys", vmin=np.percentile(Lg, 20),
                          vmax=np.percentile(Lg, 99.5))
            ax.add_patch(Rectangle((t0, r.low_frequency), t1 - t0, r.high_frequency - r.low_frequency, fill=False,
                                   lw=1.4, ec=sl.CLASS_COL["d"]))
            ax.set_ylim(10, 100)
            ax.set_xticks([])
            ax.set_yticks([] if k else [20, 60, 100])
            ax.grid(False)
        axes[0, k].set_title(r.filename_14[5:13], fontsize=8)
    axes[0, 0].set_ylabel("2014\nHz", fontsize=11)
    axes[1, 0].set_ylabel("2015\nHz", fontsize=11)
    fig.suptitle(f"{n} random fin-downsweep boxes: kerguelen2014 (top) and its copy at kerguelen2015 (bottom)",
                 fontsize=14, y=1.02)
    sl.save(fig, "da2_copy_grid")


# ------------------------------------------------------------------------- original Raven tables (after W77)

def raven(a=None) -> None:
    """Compare the original library tables (AADC, AcousticTrends_BlueFinLibrary, downloaded to data/downloads):
    Raven session times, boxes and signal measurements of every 2015 table against every 2014 table."""
    root = paths.DATA / "downloads" / "AcousticTrends_BlueFinLibrary"
    if not root.exists():
        tag(f"{root} missing (download the Kerguelen tables from AADC first)")
        return
    rd = lambda f: pd.read_csv(f, sep="\t")
    t14 = {f.name: rd(f) for f in sorted((root / "kerguelen2014").glob("*.txt"))}
    t15 = {f.name: rd(f) for f in sorted((root / "kerguelen2015").glob("*.txt"))}
    rows = []
    for k5, v5 in t15.items():
        s5 = set(np.round(v5["Begin Time (s)"].to_numpy(), 6))
        for k4, v4 in t14.items():
            n = len(s5 & set(np.round(v4["Begin Time (s)"].to_numpy(), 6)))
            rows.append({"table_2015": k5, "rows_2015": len(v5), "table_2014": k4, "rows_2014": len(v4),
                         "shared_session_times": n})
    R = pd.DataFrame(rows)
    common.save_table(R, "thr_raven_shared")
    best = R.sort_values("shared_session_times", ascending=False).groupby("table_2015").head(1)
    pd.set_option("display.width", 200)
    tag("each 2015 table against the 2014 table it shares most Raven session times with:\n" +
        best.to_string(index=False))
    a4, b5 = t14.get("Kerguelen2014.Bp.Downsweep.selections.txt"), t15.get("Kerguelen2015.Fin.DS.selections.txt")
    if a4 is None or b5 is None or len(a4) != len(b5):
        return
    same = {c: int((np.isclose(a4[c], b5[c], atol=1e-6, rtol=0) if a4[c].dtype.kind == "f" else a4[c] == b5[c]).sum())
            for c in ("Begin Time (s)", "End Time (s)", "Delta Time (s)", "Low Freq (Hz)", "High Freq (Hz)",
                      "Freq 5% (Hz)", "Freq 95% (Hz)", "Dur 90% (s)")}
    tag(f"Bp.Downsweep 2014 against Fin.DS 2015, row by row (of {len(a4)}): " +
        ", ".join(f"{k} {v}" for k, v in same.items()) +
        f"; 2014 rows in {a4['Begin File'].nunique()} files, 2015 rows in {b5['Begin File'].nunique()} files, "
        f"2015 file names all from 2015: {bool(b5['Begin File'].astype(str).str.startswith('2015').all())}")


def library(a=None) -> None:
    """All selection tables of the library (data/downloads/AcousticTrends_BlueFinLibrary): pairs of tables that share
    Raven session times (begin and end to the microsecond), across and within site folders; and dev labels that the
    challenge holds twice (same file, class, start and end)."""
    import itertools
    root = paths.DATA / "downloads" / "AcousticTrends_BlueFinLibrary"
    tabs = {}
    for f in sorted(root.rglob("*.txt")):
        try:
            d = pd.read_csv(f, sep="\t", encoding="latin-1")
        except Exception:
            continue
        cols = {c.strip(): c for c in d.columns}
        if "Begin Time (s)" not in cols or "End Time (s)" not in cols:
            continue
        b = pd.to_numeric(d[cols["Begin Time (s)"]], errors="coerce").round(6)
        e = pd.to_numeric(d[cols["End Time (s)"]], errors="coerce").round(6)
        tabs[str(f.relative_to(root))] = set(zip(b.dropna(), e.dropna()))
    rows = []
    for x, y in itertools.combinations(tabs, 2):
        n = len(tabs[x] & tabs[y])
        if n:
            rows.append({"a": x, "b": y, "rows_a": len(tabs[x]), "rows_b": len(tabs[y]), "shared": n,
                         "same_site_folder": x.split("/")[0] == y.split("/")[0]})
    R = pd.DataFrame(rows)
    common.save_table(R, "thr_library_shared")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    tag(f"{len(tabs)} selection tables; pairs sharing session times across site folders:\n" +
        R[~R.same_site_folder].to_string(index=False))
    lab = common.load_table("labels_validation", phase=1)
    g = lab.assign(s=lab.start_s.round(3), e=lab.end_s.round(3)).groupby(["dataset", "filename", "cls", "s", "e"])
    dup = g.filter(lambda v: len(v) > 1)
    common.save_table(dup, "thr_dev_duplicates")
    tag(f"dev labels held twice (same file, class, start and end): {len(dup)}\n" +
        dup.groupby(["dataset", "cls", "fine"]).size().to_string())


def neartie(a=None) -> None:
    """How close the LOSO pick is to the runner-up (a description, not a registered test). For every NAVE seed, class
    and held-out site (table fix_sweep, unchanged audio, the 0.05 grid): pooled F1 of the best and the second-best
    threshold on the two tuning sites, and the held-out site's F1 at both. A pick decided by a margin that a handful
    of events can flip is threshold luck; the held-out difference says what the flip costs."""
    S = common.load_table("fix_sweep")
    S = S[(S.condition == "original") & S.model.str.startswith("nave")]
    S = S[np.isclose((S.thr * 20).round() / 20, S.thr) & (S.thr >= 0.05)]
    G = S.groupby(["model", "cls", "site", "thr"])[["tp", "fp", "fn"]].sum()

    def f1(r):
        return 2 * r.tp / np.maximum(2 * r.tp + r.fp + r.fn, 1)

    rows = []
    for (m, c), g in G.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        for held in sorted(g.index.get_level_values(0).unique()):
            tune = g.drop(held, level=0).groupby(level=1).sum()
            ft = f1(tune).sort_values(ascending=False, kind="stable")
            t1, t2 = float(ft.index[0]), float(ft.index[1])
            own = f1(g.loc[held])
            rows.append({"model": m, "cls": c, "held_out": held, "pick": t1, "runner_up": t2, "tuning_f1_pick": ft.iloc[0],
                         "margin": ft.iloc[0] - ft.iloc[1], "held_out_f1_pick": own[t1], "held_out_f1_runner_up": own[t2],
                         **{f"{k}_{w}": int(tune.loc[t, k]) for w, t in (("pick", t1), ("runner_up", t2)) for k in ("tp", "fp", "fn")}})
    R = pd.DataFrame(rows)
    R["held_out_change"] = R.held_out_f1_runner_up - R.held_out_f1_pick
    common.save_table(R, "thr_near_ties")
    pd.set_option("display.width", 240)
    near = R[R.margin < 0.002].sort_values("margin")
    tag(f"{len(R)} LOSO picks (5 seeds, 3 classes, 3 held-out sites); margin over the runner-up below 0.002 in {len(near)}, "
        f"below 0.005 in {int((R.margin < 0.005).sum())}; median margin {R.margin.median():.4f}\n"
        + near[["model", "cls", "held_out", "pick", "runner_up", "margin", "held_out_f1_pick", "held_out_f1_runner_up",
                "tp_pick", "fp_pick", "fn_pick", "tp_runner_up", "fp_runner_up", "fn_runner_up"]].round(4).to_string(index=False))
    tag(f"largest held-out change among them: {near.held_out_change.abs().max():.3f}; among all picks with margin below 0.005: "
        f"median {R[R.margin < 0.005].held_out_change.abs().median():.3f}")


def dclass(a=None) -> None:
    """The D class after W77 (a check, not a registered test): blue whale D-calls (bmd), the real fin downsweeps
    (bpd at kerguelen2014) and the copied labels (bpd at kerguelen2015) apart. What the copies do to the Phase I
    shares (missed by all seven models), what the short D labels of the W50 split are, the W55 pairs without copies,
    how NAVE's recall of blue whale D-calls depends on SNR and duration, and the effect of the duplicate BP labels
    on the scores. Phase I LOSO thresholds throughout."""
    T = common.P1_TABLES
    lab = pd.read_parquet(T / "labels_validation.parquet")
    out = pd.read_parquet(T / "label_outcomes_loso.parquet")
    rank = pd.read_parquet(T / "ranking.parquet")
    H = pd.read_parquet(T / "seed_agree_labels.parquet")
    copy = set(lab[(lab.dataset == "kerguelen2015") & (lab.fine == "bpd")].label_id)
    g = lab.assign(s=lab.start_s.round(3), e=lab.end_s.round(3))
    dup = set(g[g.duplicated(["dataset", "filename", "cls", "s", "e"], keep="first")].label_id)
    lab = lab.assign(kind=np.where(lab.label_id.isin(copy), "bpd_copy", lab.fine))
    hit = {m: set(out[(out.model == m) & (out.outcome == "hit")].label_id) for m in common.MODELS}
    H = H.assign(miss5=H.n_seeds_hit == 0)
    H["miss7"] = H.miss5 & ~H.hit_yolo.astype(bool) & ~H.hit_whalevad.astype(bool)
    pd.set_option("display.width", 220)

    d = lab[lab.cls == "d"]
    rows = []
    for k, x in d.groupby("kind"):
        r = {"kind": k, "labels": len(x), "median_duration_s": x.duration.median(), "median_snr_db": x.snr_db.median(),
             "share_of_d_labels_under_1.7s": len(x[x.duration < 1.7]) / (d.duration < 1.7).sum(),
             "missed_by_all_7": H[H.label_id.isin(x.label_id)].miss7.mean()}
        r.update({f"recall_{m}": x.label_id.isin(hit[m]).mean() for m in common.MODELS})
        sf = x[(x.duration < 1.7) & (x.snr_db < 6.1)]          # the leaf of the W50 tree for D
        r.update({"short_and_faint": len(sf), "short_and_faint_recall_nave": sf.label_id.isin(hit["nave"]).mean()})
        rows.append(r)
    K = pd.DataFrame(rows)
    common.save_table(K, "thr_dclass_kinds")
    tag("the three kinds of D label:\n" + K.round(3).to_string(index=False))

    rows = []
    for name, h in (("official", H), ("no_copies", H[~H.label_id.isin(copy)]), ("no_copies_no_duplicates", H[~H.label_id.isin(copy | dup)])):
        for c in list(CLASSES) + ["all"]:
            x = h if c == "all" else h[h.cls == c]
            rows.append({"labels": name, "cls": c, "n": len(x), "missed_by_all_7": x.miss7.mean(), "missed_by_all_5_seeds": x.miss5.mean(),
                         **{f"recall_{m}": x[f"hit_{m}"].mean() for m in common.MODELS}})
    M = pd.DataFrame(rows)
    common.save_table(M, "thr_dclass_missed")
    tag("missed by all seven models (5 NAVE seeds, YOLO, Whale-VAD), per class:\n" + M.round(3).to_string(index=False))

    b = d[d.kind == "bmd"].assign(hit=lambda v: v.label_id.isin(hit["nave"]))
    rows = []
    for col in ("snr_db", "duration"):
        for q, x in b.groupby(pd.qcut(b[col], 4, labels=False)):
            rows.append({"property": col, "quartile": int(q) + 1, "from": x[col].min(), "to": x[col].max(), "labels": len(x), "nave_recall": x.hit.mean()})
    Q = pd.DataFrame(rows)
    common.save_table(Q, "thr_dclass_bmd_quartiles")
    tag(f"NAVE on blue whale D-calls: recall {b.hit.mean():.3f}; missed against found, median SNR {b[~b.hit].snr_db.median():.1f} / "
        f"{b[b.hit].snr_db.median():.1f} dB, median duration {b[~b.hit].duration.median():.2f} / {b[b.hit].duration.median():.2f} s\n"
        + Q.round(2).to_string(index=False))

    f, fs = common.TABLES / "lecture_misses.parquet", common.TABLES / "lecture_misses_sets.parquet"
    if f.exists() and fs.exists():
        R, S = pd.read_parquet(f), pd.read_parquet(fs)
        kind = lab.set_index("label_id").kind
        rows = []
        for m in common.MODELS:
            r = R[R.model == m].set_index("label_id")
            s_ = S[(S.owner == m) & S.set.isin(["pair_miss", "pair_hit"])]
            s_ = s_.assign(kind=s_.label_id.map(kind), focus=s_.label_id.map(r.share_box / r.area_box), share=s_.label_id.map(r.share_box),
                           duration=s_.label_id.map(lab.set_index("label_id").duration))
            kinds = s_.groupby("pair").kind.agg(set)
            for name, keep in (("all pairs", kinds.index), ("no copy in the pair", kinds[kinds.map(lambda v: "bpd_copy" not in v)].index),
                               ("both blue whale D-calls", kinds[kinds.map(lambda v: v == {"bmd"})].index)):
                x = s_[s_.pair.isin(keep)]
                a_, b_ = x[x.set == "pair_miss"], x[x.set == "pair_hit"]
                rows.append({"model": m, "pairs": name, "n": len(a_), "copies_among_missed": int((a_.kind == "bpd_copy").sum()),
                             "fin_downsweeps_among_missed": int(a_.kind.isin(["bpd", "bpd_copy"]).sum()),
                             "focus_missed": a_.focus.median(), "focus_found": b_.focus.median(),
                             "box_share_missed": a_.share.median(), "box_share_found": b_.share.median(),
                             "duration_missed": a_.duration.median(), "duration_found": b_.duration.median()})
        W = pd.DataFrame(rows)
        common.save_table(W, "thr_dclass_w55")
        tag("the W55 pairs (missed against found D-calls of the same SNR), medians; focus = saliency share in the box over the box's "
            "share of the region:\n" + W.round(2).to_string(index=False))

    def f1(P, c):
        return 2 * P.loc[c, "tp"] / (2 * P.loc[c, "tp"] + P.loc[c, "fp"] + P.loc[c, "fn"])

    def macro_b(P):
        p_, q_ = (P.tp / (P.tp + P.fp)).mean(), (P.tp / (P.tp + P.fn)).mean()
        return 2 * p_ * q_ / (p_ + q_)

    groups = [list(v.label_id) for _, v in g[g.label_id.isin(dup) | g.duplicated(["dataset", "filename", "cls", "s", "e"], keep="last")]
              .groupby(["dataset", "filename", "cls", "s", "e"])]
    cls_of = lab.set_index("label_id").cls
    rows = []
    for m in common.MODELS:
        x = rank[(rank.model == m) & (rank.thresholds == "loso") & np.isclose(rank.iou, 0.3) & rank.dataset.isin(paths.SITES["validation"])]
        P = x.groupby("cls")[["tp", "fp", "fn"]].sum().astype(float)
        Q_ = P.copy()                      # the copies out of class D
        h = len(copy & hit[m])
        Q_.loc["d"] = [P.loc["d", "tp"] - h, P.loc["d", "fp"] + h, P.loc["d", "fn"] - (len(copy) - h)]
        R_ = Q_.copy()                     # and one label of every duplicate group out (a hit one is kept)
        for ids in groups:
            n_hit, c = sum(i in hit[m] for i in ids), cls_of[ids[0]]
            extra_hits = max(n_hit - 1, 0)
            R_.loc[c] = [R_.loc[c, "tp"] - extra_hits, R_.loc[c, "fp"] + extra_hits, R_.loc[c, "fn"] - (len(ids) - 1 - extra_hits)]
        rows.append({"model": m, "d_f1": f1(P, "d"), "d_f1_no_copies": f1(Q_, "d"), "bp_f1": f1(P, "bp"), "bp_f1_no_duplicates": f1(R_, "bp"),
                     "macro_b": macro_b(P), "macro_b_no_copies": macro_b(Q_), "macro_b_no_copies_no_duplicates": macro_b(R_)})
    E = pd.DataFrame(rows)
    common.save_table(E, "thr_dclass_scores")
    tag(f"dev scores without the {len(copy)} copies and without one label of each of the {len(groups)} duplicate groups:\n"
        + E.round(3).to_string(index=False))


STEPS = {"run": run, "report": report, "local": local, "labelfree": labelfree, "calib": calib, "calib_d": calib_d, "copies": copies, "copyfig": copyfig, "verify": verify, "raven": raven, "library": library, "dclass": dclass, "neartie": neartie}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("steps", nargs="+", choices=list(STEPS))
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = p.parse_args(argv)
    for s in a.steps:
        STEPS[s](a)


if __name__ == "__main__":
    main()
