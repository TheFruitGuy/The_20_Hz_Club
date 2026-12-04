"""W63: a test-time fix for the 26 Hz cue; W69: are NAVE's sub-2 Hz detections false alarms; W70: removing sub-2 Hz
energy as a fix; W71: the Z/A/B gain from mean removal in the other NAVE seeds; W73: the DC offset set to 130, 550
and 1500 counts (ai-interactions/preregistration.md).

    python -m aivis.phase2.fix run --device cuda    # per site and condition: changed copy, predict, threshold sweep
    python -m aivis.phase2.fix run --conditions osc_0p6 shift_0_2 --device cuda    # only the W69 conditions
    python -m aivis.phase2.fix run --conditions hp_2 demean --device cuda          # only the W70 conditions
    python -m aivis.phase2.fix run --conditions original demean --models nave_s0 nave_s1 nave_s42 nave_s1337 --device cuda
    python -m aivis.phase2.fix report               # LOSO thresholds, F1, bootstrap, hybrid macro, W69 and W70 verdicts
    python -m aivis.phase2.fix dc                   # DC offset of every recording (W69, table fix_dc)
    python -m aivis.phase2.fix run --conditions dc_130 dc_550 dc_1500 --device cuda    # only the W73 conditions
    python -m aivis.phase2.fix figures              # slides sc6_fix, sc7_dc, sc8_highpass, sc9_seeds, sc10_offset
    python -m aivis.phase2.fix all --device cuda

Conditions on the three dev sites (whole recordings): original audio, 24 to 28 Hz flattened (the W48 flattening with
no box kept) and, for NAVE only, 100 to 104 Hz flattened (W63); a 0.6 Hz oscillation added, amplitude 1.19 times the
recording's standard deviation, and 0 to 2 Hz moved up 0.6 Hz, NAVE only (W69); everything below 2 Hz removed, and
only the mean removed, NAVE only (W70). Every condition goes through the
published predict pipeline of the model, so the original is scored exactly like the others. Frame models: events on
the Phase I grid (25-frame median filter, thresholds 0.05 to 0.95); YOLO: its detections on the Phase I confidence
grid. Official matching at IoU 0.3 per threshold with counts per file (table fix_sweep), then LOSO thresholds per
class (best pooled F1 on the other two sites, Phase I rule) and 1000 bootstrap resamples of files within sites. The
audio copies and frame probabilities are deleted after each site unless --keep.
"""
from __future__ import annotations

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths, predict
from ..phase1 import build, core
from . import common
from .common import CLASSES, say

OUT = common.ROOT / "fix"
OSC_HZ, OSC_AMP, LOW_HZ = 0.6, 1.19, 2.0
CONDITIONS = {"original": None, "flat_24_28": ("flat", (24.0, 28.0)), "flat_100_104": ("flat", (100.0, 104.0)),
              "osc_0p6": ("osc", OSC_HZ), "shift_0_2": ("shift", OSC_HZ), "hp_2": ("hp", LOW_HZ),
              "demean": ("demean", None), "dc_130": ("dcset", 130), "dc_550": ("dcset", 550),
              "dc_1500": ("dcset", 1500)}
MODELS_FOR = {"original": ("nave", "whalevad", "yolo"), "flat_24_28": ("nave", "whalevad", "yolo"),
              "flat_100_104": ("nave",), "osc_0p6": ("nave", "whalevad", "yolo"), "shift_0_2": ("nave",),
              "hp_2": ("nave", "whalevad", "yolo"), "demean": ("nave",), "dc_130": ("nave",), "dc_550": ("nave",),
              "dc_1500": ("nave", "whalevad", "yolo")}
SEED_MODELS = ("nave_s0", "nave_s1", "nave_s42", "nave_s1337")      # the four unreleased seeds; "nave" is seed 666
for _c in ("original", "demean"):
    MODELS_FOR[_c] = MODELS_FOR[_c] + SEED_MODELS
MODELS = ("nave", "whalevad", "yolo") + SEED_MODELS
N_BOOT, MIN_GAIN, CTRL_MAX = 1000, 0.02, 0.01
W69_FA_RISE, W69_TP_BAND = 0.5, 0.10
W70_MIN_GAIN = 0.01
W71_MIN_GAIN = 0.02
W73_SAT, W73_REFUTE, W73_CTRL, COUNTS = 0.01, 0.02, 0.005, 32768.0
DC_TRAIN_FILES = 50


def tag(msg):
    say("fix", msg)


# =============================================================================== audio

def ssb(x: np.ndarray, hz: float, sr: int) -> np.ndarray:
    from scipy.signal import hilbert
    return np.real(hilbert(x) * np.exp(2j * np.pi * hz * np.arange(len(x)) / sr))


def transform(x: np.ndarray, spec: tuple, sr: int) -> np.ndarray:
    """One recording under a condition: flatten a band, add the 0.6 Hz oscillation, move 0 to 2 Hz up, remove
    everything below 2 Hz, remove the mean, or set the DC offset to a number of 16-bit counts."""
    kind, arg = spec
    if kind == "flat":
        from . import lecture
        from .adapters import Box
        return lecture.flatten(x, arg, Box(0.0, 0.0, 999.0, -1.0, "d"))
    if kind == "osc":
        return x + OSC_AMP * x.std() * np.cos(2 * np.pi * arg * np.arange(len(x)) / sr)
    if kind == "shift":
        X = np.fft.rfft(x)
        xb = np.fft.irfft(X * (np.fft.rfftfreq(len(x), 1.0 / sr) < LOW_HZ), len(x))
        return x - xb + ssb(xb, arg, sr)
    if kind == "hp":
        X = np.fft.rfft(x)
        return np.fft.irfft(X * (np.fft.rfftfreq(len(x), 1.0 / sr) >= arg), len(x))
    if kind == "demean":
        return x - x.mean()
    if kind == "dcset":
        return x - x.mean() + arg / COUNTS
    raise ValueError(kind)


def flatten_file(args) -> None:
    import soundfile as sf
    import torch
    torch.set_num_threads(1)
    src, dst, spec = args
    if dst.exists():
        return
    x, sr = sf.read(str(src), dtype="float64", always_2d=True)
    y = transform(x[:, 0], spec, sr)
    tmp = dst.with_name(dst.name + ".part")
    sf.write(str(tmp), y.astype(np.float32), sr, subtype="FLOAT", format="WAV")
    tmp.rename(dst)


def make_audio(cond: str, site: str, workers: int, limit: int | None) -> Path:
    src = sorted((paths.audio_dir("validation") / site).glob("*.wav"))[:limit]
    out = OUT / "audio" / cond / site
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(w, out / w.name, CONDITIONS[cond]) for w in src if not (out / w.name).exists()]
    tag(f"{cond} {site}: writing {len(jobs)} of {len(src)} files")
    if jobs:
        import multiprocessing as mp
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            for i, _ in enumerate(ex.map(flatten_file, jobs, chunksize=2), 1):
                if i % 50 == 0:
                    tag(f"{cond} {site}: {i}/{len(jobs)}")
    return out


# =============================================================================== runs and sweep

def run_dir(model: str, cond: str, site: str) -> Path:
    return OUT / "runs" / model / f"{site}_{cond}"


def seed_weights(seed: int) -> Path:
    from ..phase1 import seeds
    return seeds.ckpt(seed)


def model_args(model: str) -> list[str]:
    """predict arguments of a model name; nave_s<seed> is NAVE with that seed's checkpoint (sha256 checked)."""
    if model.startswith("nave_s"):
        return ["nave", "--weights", str(seed_weights(int(model[len("nave_s"):])))]
    return [model]


def predict_run(model: str, cond: str, site: str, audio: Path | None, device: str, limit: int | None) -> Path:
    out = run_dir(model, cond, site)
    if (out / "run.json").exists():
        return out
    src = ["--audio-dir", str(audio), "--dataset", site] if audio is not None else ["--split", "validation", "--sites", site]
    if limit:
        src += ["--limit-files", str(limit)]
    base = "nave" if model.startswith("nave") else model
    thr = (["--conf", "0.01"] if model == "yolo" else
           ["--thresholds", ",".join(str(t) for t in build.thr_for(base, site, "loso"))])
    tag(f"predict {model} {cond} {site}")
    predict.main([*model_args(model), *src, "--out", str(out), "--overwrite", "--tag", "fix", "--device", device, *thr])
    return out


def events_grid(model: str, out: Path, site: str) -> pd.DataFrame:
    """All events of a run on the threshold grid, with absolute times."""
    if model == "yolo":
        d = pd.read_csv(out / "detections.csv").rename(columns={"annotation": "cls", "confidence": "conf"})
        d["dataset"] = site
        d["cls_order"] = d.cls.map({c: i for i, c in enumerate(CLASSES)})
        return core.add_abs(d.reset_index(drop=True))
    parts = []
    for f in sorted((out / "frame_probs" / site).glob("*.npz")):
        with np.load(f) as z:
            sm = core.smooth(z["probs"].astype(np.float32))
        for ci, c in enumerate(CLASSES):
            for thr in core.GRID:
                st, en, cf = core.runs_to_events(sm[:, ci], thr)
                if len(st):
                    parts.append(pd.DataFrame({"dataset": site, "filename": f.stem + ".wav", "cls": c, "cls_order": ci,
                                               "thr": thr, "start_s": st, "end_s": en, "conf": cf}))
    if not parts:
        return pd.DataFrame(columns=["dataset", "filename", "cls", "cls_order", "thr", "start_s", "end_s", "conf", "t0", "t1"])
    return core.add_abs(pd.concat(parts, ignore_index=True).sort_values(["filename", "cls_order", "start_s"], kind="stable"))


def sweep_site(model: str, cond: str, site: str, ev: pd.DataFrame, gt: pd.DataFrame, files: list[str]) -> list[dict]:
    """Counts per file, class and threshold with the official matching (IoU 0.3)."""
    rows = []
    g = gt[gt.dataset == site].reset_index(drop=True)
    grid = core.YOLO_GRID if model == "yolo" else core.GRID
    for c in CLASSES:
        gc = g[g.cls == c].reset_index(drop=True)
        ec = ev[ev.cls == c]
        for thr in grid:
            p = (ec[ec.conf >= thr] if model == "yolo" else ec[np.isclose(ec.thr, thr)]).reset_index(drop=True)
            pm, gm = core.official_match(p, gc, 0.3)
            tp = pd.Series(gm >= 0).groupby(gc.filename.to_numpy()).sum() if len(gc) else pd.Series(dtype=float)
            fn = pd.Series(gm < 0).groupby(gc.filename.to_numpy()).sum() if len(gc) else pd.Series(dtype=float)
            fp = pd.Series(pm < 0).groupby(p.filename.to_numpy()).sum() if len(p) else pd.Series(dtype=float)
            for f in files:
                t_, n_, p_ = int(tp.get(f, 0)), int(fn.get(f, 0)), int(fp.get(f, 0))
                if t_ or n_ or p_:
                    rows.append({"model": model, "condition": cond, "site": site, "cls": c, "thr": float(thr),
                                 "filename": f, "tp": t_, "fp": p_, "fn": n_})
    return rows


def run(a) -> None:
    gt = core.load_labels("validation")
    sites = paths.SITES["validation"]
    f = common.TABLES / "fix_sweep.parquet"
    have = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["model", "condition", "site"])
    done = set(zip(have.model, have.condition, have.site))
    models = set(a.models)
    for cond in a.conditions:
        for site in sites:
            todo = [m for m in MODELS_FOR[cond] if m in models and (m, cond, site) not in done]
            if not todo:
                continue
            audio = make_audio(cond, site, a.workers, a.limit) if CONDITIONS[cond] else None
            files = sorted(p.name for p in (audio or paths.audio_dir("validation") / site).glob("*.wav"))[:a.limit]
            for m in todo:
                out = predict_run(m, cond, site, audio, a.device, a.limit)
                ev = events_grid(m, out, site)
                rows = sweep_site(m, cond, site, ev, gt, files)
                have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
                common.save_table(have, "fix_sweep")
                tag(f"sweep {m} {cond} {site}: {len(ev)} events on the grid")
                if not a.keep:
                    shutil.rmtree(out / "frame_probs", ignore_errors=True)
            if audio is not None and not a.keep:
                shutil.rmtree(audio, ignore_errors=True)
    tag("run: done")


# =============================================================================== report

def loso(sw: pd.DataFrame, site: str, cls: str) -> float:
    return build.best_thr(sw[(sw.cls == cls) & (sw.site != site)])


def counts_at(sw: pd.DataFrame, thr: dict) -> pd.DataFrame:
    """Per file and class: tp, fp, fn at the given threshold per (site, class)."""
    parts = []
    for (site, c), t in thr.items():
        parts.append(sw[(sw.site == site) & (sw.cls == c) & np.isclose(sw.thr, t)])
    return pd.concat(parts, ignore_index=True) if parts else sw.iloc[:0]


def prf(t: pd.DataFrame) -> tuple[float, float, float]:
    tp, fp, fn = float(t.tp.sum()), float(t.fp.sum()), float(t.fn.sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)


def boot_diff(a: pd.DataFrame, b: pd.DataFrame, cls: str, seed: int, n: int = N_BOOT) -> tuple[float, float]:
    """95 % interval of F1(b) - F1(a) for one class, resampling files within sites (paired)."""
    rng = np.random.default_rng(seed)
    A = a[a.cls == cls].groupby(["site", "filename"])[["tp", "fp", "fn"]].sum()
    B = b[b.cls == cls].groupby(["site", "filename"])[["tp", "fp", "fn"]].sum()
    idx = A.index.union(B.index)
    A, B = A.reindex(idx, fill_value=0), B.reindex(idx, fill_value=0)
    sites = idx.get_level_values(0).to_numpy()
    groups = [np.nonzero(sites == s)[0] for s in np.unique(sites)]
    Av, Bv = A.to_numpy(float), B.to_numpy(float)

    def f1(v):
        return 2 * v[0] / max(2 * v[0] + v[1] + v[2], 1e-9)
    out = []
    for _ in range(n):
        pick = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        out.append(f1(Bv[pick].sum(0)) - f1(Av[pick].sum(0)))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def report(a) -> None:
    f = common.TABLES / "fix_sweep.parquet"
    if not f.exists():
        tag("report: no fix_sweep yet")
        return
    S = pd.read_parquet(f)
    sites = sorted(S.site.unique())
    rows = []
    base_thr = {}
    for m in sorted(S.model.unique()):
        o = S[(S.model == m) & (S.condition == "original")]
        if o.empty:
            continue
        t_o = {(s, c): loso(o, s, c) for s in sites for c in CLASSES}
        base_thr[m] = t_o
        try:
            ref = build.thresholds()[m]["loso_iou0.3"]
            same = sum(np.isclose(t_o[(s, c)], ref[s][k]) for s in sites for k, c in enumerate(CLASSES) if s in ref)
            tag(f"{m}: original LOSO thresholds here {[[t_o[(s, c)] for c in CLASSES] for s in sites]}, Phase I "
                f"{[ref.get(s) for s in sites]} ({same} of {len(sites) * 3} equal)")
        except (FileNotFoundError, KeyError):
            pass
        C_o = counts_at(o, t_o)
        for cond in CONDITIONS:
            x = S[(S.model == m) & (S.condition == cond)]
            if x.empty:
                continue
            for variant, thr in (("retuned", {(s, c): loso(x, s, c) for s in sites for c in CLASSES}),
                                 ("original thresholds", t_o)):
                if cond == "original" and variant != "retuned":
                    continue
                C = counts_at(x, thr)
                for c in CLASSES:
                    p, r, f1 = prf(C[C.cls == c])
                    p0, r0, f0 = prf(C_o[C_o.cls == c])
                    lo, hi = boot_diff(C_o, C, c, a.seed) if cond != "original" else (np.nan, np.nan)
                    rows.append({"model": m, "condition": cond, "thresholds": variant, "cls": c, "precision": p,
                                 "recall": r, "f1": f1, "f1_original": f0, "diff": f1 - f0, "lo": lo, "hi": hi,
                                 "thr": ";".join(f"{s}:{thr[(s, c)]:g}" for s in sites),
                                 "tp": int(C[C.cls == c].tp.sum()), "fp": int(C[C.cls == c].fp.sum()),
                                 "fn": int(C[C.cls == c].fn.sum())})
    R = pd.DataFrame(rows)
    hyb = []
    for m in R.model.unique():
        o = R[(R.model == m) & (R.condition == "original")].set_index("cls").f1
        z = R[(R.model == m) & (R.condition == "flat_24_28") & (R.thresholds == "retuned")].set_index("cls").f1
        if len(o) == 3 and "d" in z:
            hyb.append({"model": m, "macro_original": float(o.mean()),
                        "macro_hybrid": float((o["bmabz"] + z["d"] + o["bp"]) / 3)})
    common.save_table(R, "fix_scores")
    pd.set_option("display.width", 220)
    tag("W63 scores:\n" + R[["model", "condition", "thresholds", "cls", "precision", "recall", "f1", "diff", "lo", "hi",
                              "tp", "fp", "fn", "thr"]].round(3).to_string(index=False))
    if hyb:
        tag("W63 hybrid (BMABZ and BP original, D flattened):\n" + pd.DataFrame(hyb).round(4).to_string(index=False))
    z = R[(R.model == "nave") & (R.condition == "flat_24_28") & (R.thresholds == "retuned") & (R.cls == "d")]
    k = R[(R.model == "nave") & (R.condition == "flat_100_104") & (R.thresholds == "retuned") & (R.cls == "d")]
    if len(z):
        z = z.iloc[0]
        ok = z["diff"] >= MIN_GAIN and z.lo > 0
        ctrl = "" if k.empty else f"; control {k.iloc[0]['diff']:+.3f} (below 0.01: {'yes' if abs(k.iloc[0]['diff']) < CTRL_MAX else 'no'})"
        tag(f"W63 NAVE D F1 {z.f1_original:.3f} -> {z.f1:.3f} ({z['diff']:+.3f}, 95 % {z.lo:+.3f} to {z.hi:+.3f}){ctrl}: "
            f"{'supported' if ok and (k.empty or abs(k.iloc[0]['diff']) < CTRL_MAX) else 'not supported'}"
            f"{'; refuted' if z['diff'] <= 0 else ''}")
    report_w69(S, base_thr, a.seed)
    report_w70(S, R)
    report_w71(S, R, a.seed)
    report_w73(S, R, a.seed)
    threshold_check(S)


# =============================================================================== W69

def paired(a: pd.DataFrame, b: pd.DataFrame, cls: str):
    """Per-file tp, fp, fn of two conditions on the same files, and the file indices per site."""
    A = a[a.cls == cls].groupby(["site", "filename"])[["tp", "fp", "fn"]].sum()
    B = b[b.cls == cls].groupby(["site", "filename"])[["tp", "fp", "fn"]].sum()
    idx = A.index.union(B.index)
    A, B = A.reindex(idx, fill_value=0), B.reindex(idx, fill_value=0)
    sites = idx.get_level_values(0).to_numpy()
    return A.to_numpy(float), B.to_numpy(float), [np.nonzero(sites == s)[0] for s in np.unique(sites)]


def extra_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: summed (tp, fp, fn). Extra events, their hit share, change of false alarms and of hits."""
    extra = (b[0] + b[1]) - (a[0] + a[1])
    return {"extra": extra, "hit_share": (b[0] - a[0]) / extra if extra else np.nan,
            "fa_change": (b[1] - a[1]) / a[1] if a[1] else np.nan,
            "hit_change": (b[0] - a[0]) / a[0] if a[0] else np.nan}


def report_w69(S: pd.DataFrame, base_thr: dict, seed: int = 0) -> None:
    rows = []
    for m, t_o in base_thr.items():
        C_o = counts_at(S[(S.model == m) & (S.condition == "original")], t_o)
        for cond in ("osc_0p6", "shift_0_2"):
            x = S[(S.model == m) & (S.condition == cond)]
            if x.empty:
                continue
            C = counts_at(x, t_o)
            for c in CLASSES:
                A, B, groups = paired(C_o, C, c)
                a0, b0 = A.sum(0), B.sum(0)
                st = extra_stats(a0, b0)
                rng = np.random.default_rng(seed)
                bs = []
                for _ in range(N_BOOT):
                    pick = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
                    bs.append(extra_stats(A[pick].sum(0), B[pick].sum(0)))
                bs = pd.DataFrame(bs)
                row = {"model": m, "condition": cond, "cls": c, "tp_original": int(a0[0]), "fp_original": int(a0[1]),
                       "tp": int(b0[0]), "fp": int(b0[1]),
                       "precision_original": a0[0] / (a0[0] + a0[1]) if a0[0] + a0[1] else np.nan, **st}
                for k in ("hit_share", "fa_change", "hit_change"):
                    v = bs[k].dropna()
                    row[f"{k}_lo"] = float(np.percentile(v, 2.5)) if len(v) else np.nan
                    row[f"{k}_hi"] = float(np.percentile(v, 97.5)) if len(v) else np.nan
                rows.append(row)
    if not rows:
        return
    R = pd.DataFrame(rows)
    common.save_table(R, "fix_w69")
    tag("W69 at the original LOSO thresholds (extra events = events under the condition minus original events):\n" +
        R[["model", "condition", "cls", "tp_original", "fp_original", "tp", "fp", "extra", "hit_share",
           "precision_original", "fa_change", "fa_change_lo", "fa_change_hi", "hit_change", "hit_change_lo",
           "hit_change_hi"]].round(3).to_string(index=False))

    def ok(r):
        return (r.extra > 0 and r.hit_share < r.precision_original and r.fa_change >= W69_FA_RISE
                and abs(r.hit_change) < W69_TP_BAND)
    n = R[(R.model == "nave") & (R.condition == "osc_0p6")].set_index("cls")
    if {"d", "bp"} <= set(n.index):
        d, b = n.loc["d"], n.loc["bp"]
        refuted = d.extra > 0 and d.hit_share >= d.precision_original
        tag(f"W69 NAVE D: {d.extra:+.0f} events, hit share {d.hit_share:.2f} (original precision "
            f"{d.precision_original:.2f}), false alarms {d.fa_change:+.0%}, hits {d.hit_change:+.0%}; BP: {b.extra:+.0f} "
            f"events, hit share {b.hit_share:.2f} (precision {b.precision_original:.2f}), false alarms "
            f"{b.fa_change:+.0%}, hits {b.hit_change:+.0%}: D {'yes' if ok(d) else 'no'}, BP {'yes' if ok(b) else 'no'}: "
            f"{'supported' if ok(d) and ok(b) else 'not supported'}{'; refuted' if refuted else ''}")


# =============================================================================== W70

def site_f1(sw: pd.DataFrame, sites: list[str]) -> dict:
    """F1 per (site, class) at the LOSO threshold of that site."""
    out = {}
    for s_ in sites:
        for c in CLASSES:
            t = loso(sw, s_, c)
            out[(s_, c)] = prf(sw[(sw.site == s_) & (sw.cls == c) & np.isclose(sw.thr, t)])[2]
    return out


def report_w70(S: pd.DataFrame, R: pd.DataFrame) -> None:
    conds = [c for c in ("hp_2", "demean") if c in set(S.condition)]
    if not conds:
        return
    sites = sorted(S.site.unique())
    rows = []
    for m in sorted(S.model.unique()):
        o = S[(S.model == m) & (S.condition == "original")]
        if o.empty:
            continue
        f_o = site_f1(o, sites)
        for cond in conds:
            x = S[(S.model == m) & (S.condition == cond)]
            if x.empty:
                continue
            f_x = site_f1(x, sites)
            for c in CLASSES:
                r = R[(R.model == m) & (R.condition == cond) & (R.thresholds == "retuned") & (R.cls == c)]
                if len(r):
                    r = r.iloc[0]
                    rows.append({"model": m, "condition": cond, "cls": c, "site": "all", "f1_original": r.f1_original,
                                 "f1": r.f1, "diff": r["diff"], "lo": r.lo, "hi": r.hi, "precision": r.precision,
                                 "recall": r.recall, "tp": r.tp, "fp": r.fp, "fn": r.fn})
                for s_ in sites:
                    rows.append({"model": m, "condition": cond, "cls": c, "site": s_, "f1_original": f_o[(s_, c)],
                                 "f1": f_x[(s_, c)], "diff": f_x[(s_, c)] - f_o[(s_, c)]})
    W = pd.DataFrame(rows)
    common.save_table(W, "fix_w70")
    tag("W70 F1 at retuned LOSO thresholds, all sites and per site:\n" +
        W[["model", "condition", "cls", "site", "f1_original", "f1", "diff", "lo", "hi", "tp", "fp", "fn"]]
        .round(3).to_string(index=False))
    a = W[(W.site == "all") & (W.condition == "hp_2")].set_index(["model", "cls"])
    if ("nave", "d") not in a.index or ("nave", "bp") not in a.index:
        return
    d, b = a.loc[("nave", "d")], a.loc[("nave", "bp")]
    per = W[(W.model == "nave") & (W.condition == "hp_2") & (W.cls == "d") & (W.site != "all")].set_index("site")["diff"]
    dose = all(k in per for k in ("casey2017", "kerguelen2015", "kerguelen2014")) and \
        min(per["casey2017"], per["kerguelen2015"]) > per["kerguelen2014"]
    ctrl = a.loc["yolo"]["diff"].abs().max() if "yolo" in a.index.get_level_values(0) else np.nan
    ok_d = d["diff"] >= W70_MIN_GAIN and d.lo > 0
    ok_b = b["diff"] >= W70_MIN_GAIN and b.lo > 0
    ok_c = np.isfinite(ctrl) and ctrl < CTRL_MAX
    tag(f"W70 NAVE D F1 {d.f1_original:.3f} -> {d.f1:.3f} ({d['diff']:+.3f}, 95 % {d.lo:+.3f} to {d.hi:+.3f}): "
        f"{'yes' if ok_d else 'no'}; BP {b.f1_original:.3f} -> {b.f1:.3f} ({b['diff']:+.3f}, {b.lo:+.3f} to "
        f"{b.hi:+.3f}): {'yes' if ok_b else 'no'}; D per site " +
        ", ".join(f"{k} {v:+.3f}" for k, v in per.items()) + f" (larger at casey2017 and kerguelen2015: "
        f"{'yes' if dose else 'no'}); YOLO largest change {ctrl:.3f} (below 0.01: {'yes' if ok_c else 'no'}): "
        f"{'supported' if ok_d and ok_b and dose and ok_c else 'not supported'}"
        f"{'; refuted' if d['diff'] <= 0 else ''}")


# =============================================================================== W71

def seed_of(model: str) -> int:
    return 666 if model == "nave" else int(model[len("nave_s"):])


def report_w71(S: pd.DataFrame, R: pd.DataFrame, seed: int = 0) -> None:
    models = [m for m in ("nave",) + SEED_MODELS if m in set(S.model) and
              {"original", "demean"} <= set(S[S.model == m].condition)]
    if not any(m in SEED_MODELS for m in models):
        return
    sites = sorted(S.site.unique())
    rows = []
    for m in models:
        o = S[(S.model == m) & (S.condition == "original")]
        x = S[(S.model == m) & (S.condition == "demean")]
        f_o, f_x = site_f1(o, sites), site_f1(x, sites)
        for c in CLASSES:
            r = R[(R.model == m) & (R.condition == "demean") & (R.thresholds == "retuned") & (R.cls == c)]
            r0 = R[(R.model == m) & (R.condition == "original") & (R.thresholds == "retuned") & (R.cls == c)]
            if r.empty or r0.empty:
                continue
            r, r0 = r.iloc[0], r0.iloc[0]
            rows.append({"model": m, "seed": seed_of(m), "cls": c, "site": "all", "f1_original": r.f1_original,
                         "f1": r.f1, "diff": r["diff"], "lo": r.lo, "hi": r.hi, "precision_original": r0.precision,
                         "precision": r.precision, "recall_original": r0.recall, "recall": r.recall})
            for s_ in sites:
                rows.append({"model": m, "seed": seed_of(m), "cls": c, "site": s_, "f1_original": f_o[(s_, c)],
                             "f1": f_x[(s_, c)], "diff": f_x[(s_, c)] - f_o[(s_, c)]})
    W = pd.DataFrame(rows)
    common.save_table(W, "fix_w71")
    a = W[W.site == "all"]
    tag("W71 mean removed, retuned LOSO thresholds, per seed (666 is the released seed of W70):\n" +
        a[["seed", "cls", "f1_original", "f1", "diff", "lo", "hi", "precision_original", "precision",
           "recall_original", "recall"]].sort_values(["cls", "seed"]).round(3).to_string(index=False))
    p = W[(W.site != "all") & (W.cls == "bmabz")].pivot_table(index="seed", columns="site", values="diff")
    tag("W71 Z/A/B F1 change per site:\n" + p.round(3).to_string())
    z = a[(a.cls == "bmabz") & (a.model.isin(SEED_MODELS))].set_index("seed")
    if len(z) < len(SEED_MODELS):
        tag(f"W71: only seeds {sorted(z.index)} so far, no verdict")
        return
    rise = int((z["diff"] > 0).sum())
    strong = int(((z["diff"] >= W71_MIN_GAIN) & (z.lo > 0)).sum())
    fall = int((z["diff"] <= 0).sum())
    tag("W71 Z/A/B F1 change per seed " + ", ".join(f"{k} {v:+.3f}" for k, v in z["diff"].items()) +
        f": rises in {rise} of 4 (all four needed), by 0.02 or more with the interval above 0 in {strong} (three "
        f"needed): {'supported' if rise == 4 and strong >= 3 else 'not supported'}{'; refuted' if fall >= 2 else ''}")


# =============================================================================== W73

W73_LEVELS = (("demean", 0), ("dc_130", 130), ("dc_550", 550), ("dc_1500", 1500))


def report_w73(S: pd.DataFrame, R: pd.DataFrame, seed: int = 0) -> None:
    n = S[S.model == "nave"]
    if not {"dc_130", "dc_1500"} <= set(n.condition):
        return
    sites = sorted(S.site.unique())
    C = {}
    for cond, _ in W73_LEVELS:
        x = n[n.condition == cond]
        if not x.empty:
            C[cond] = counts_at(x, {(s_, c): loso(x, s_, c) for s_ in sites for c in CLASSES})
    rows = []
    for cond, counts in W73_LEVELS:
        if cond not in C:
            continue
        for c in CLASSES:
            p, r, f1 = prf(C[cond][C[cond].cls == c])
            p0, r0, f0 = prf(C["dc_130"][C["dc_130"].cls == c])
            lo, hi = boot_diff(C["dc_130"], C[cond], c, seed) if cond != "dc_130" else (np.nan, np.nan)
            o = R[(R.model == "nave") & (R.condition == cond) & (R.thresholds == "original thresholds") & (R.cls == c)]
            rows.append({"model": "nave", "condition": cond, "counts": counts, "cls": c, "precision": p, "recall": r,
                         "f1": f1, "diff_vs_130": f1 - f0, "lo": lo, "hi": hi,
                         "events_original_thr": int(o.tp.iloc[0] + o.fp.iloc[0]) if len(o) else np.nan})
    for m in ("whalevad", "yolo"):
        for c in CLASSES:
            r = R[(R.model == m) & (R.condition == "dc_1500") & (R.thresholds == "retuned") & (R.cls == c)]
            if len(r):
                r = r.iloc[0]
                rows.append({"model": m, "condition": "dc_1500", "counts": 1500, "cls": c, "precision": r.precision,
                             "recall": r.recall, "f1": r.f1, "diff_vs_original": r["diff"], "lo": r.lo, "hi": r.hi})
    W = pd.DataFrame(rows)
    common.save_table(W, "fix_w73")
    pd.set_option("display.width", 200)
    tag("W73 F1 at retuned LOSO thresholds by DC offset (NAVE against 130 counts; controls against their original):\n"
        + W.round(3).to_string(index=False))
    a = W[W.model == "nave"].set_index(["condition", "cls"])
    if not all((k, c) in a.index for k in ("dc_550", "dc_1500", "demean") for c in CLASSES):
        return
    d = {k: {c: a.loc[(k, c), "diff_vs_130"] for c in CLASSES} for k in ("demean", "dc_550", "dc_1500")}
    sat = all(abs(d[k][c]) < W73_SAT for k in ("dc_550", "dc_1500") for c in CLASSES)
    zero = all(abs(d["demean"][c]) > max(abs(d["dc_550"][c]), abs(d["dc_1500"][c])) for c in ("bmabz", "d"))
    ctl = W[W.model.isin(["whalevad", "yolo"])]
    ctrl = len(ctl) == 6 and ctl.diff_vs_original.abs().max() < W73_CTRL
    refuted = any(abs(d["dc_1500"][c]) >= W73_REFUTE for c in CLASSES)
    tag("W73 NAVE F1 change against 130 counts, " + "; ".join(
        f"{sl}: " + ", ".join(f"{c} {d[k][c]:+.3f}" for c in CLASSES)
        for k, sl in (("dc_550", "550"), ("dc_1500", "1500"), ("demean", "0"))) +
        f" | saturation (all below 0.01): {'yes' if sat else 'no'}; mean removed moves Z/A/B and D more: "
        f"{'yes' if zero else 'no'}; controls below 0.005: "
        f"{'yes' if ctrl else 'no'} ({ctl.diff_vs_original.abs().max():.4f}): "
        f"{'supported' if sat and zero and ctrl else 'not supported'}{'; refuted' if refuted else ''}")


# =============================================================================== threshold check (after W73)

def best_row(g: pd.DataFrame) -> pd.Series:
    """The sweep row (tp, fp, fn) with the best F1; ties, as at a site where every threshold gives F1 0, go to the
    fewest false alarms, so a site the model cannot do does not flood the pooled count."""
    f = 2 * g.tp / (2 * g.tp + g.fp + g.fn).clip(lower=1)
    k = pd.DataFrame({"f": f.round(12), "fp": g.fp}).sort_values(["f", "fp"], ascending=[False, True]).index[0]
    return g.loc[k, ["tp", "fp", "fn"]]


def oracle_f1(x: pd.DataFrame, sites: list[str]) -> dict:
    """Pooled F1 per class with the best threshold of each site on that site (in-sample, no transfer)."""
    out = {}
    for c in CLASSES:
        tot = np.zeros(3)
        for s_ in sites:
            g = x[(x.site == s_) & (x.cls == c)].groupby("thr")[["tp", "fp", "fn"]].sum()
            if g.empty:
                continue
            tot += best_row(g).to_numpy(float)
        out[c] = 2 * tot[0] / max(2 * tot[0] + tot[1] + tot[2], 1e-9)
    return out


def threshold_check(S: pd.DataFrame) -> None:
    """F1 of every model and condition three ways: at the original LOSO thresholds (fixed), at LOSO thresholds
    retuned on the condition (the registered measure), and with the best threshold of each site (no transfer between
    sites). With three dev sites, a LOSO threshold is tuned on the other two, so a change at one site moves the
    thresholds, and F1, of the others; the best-threshold F1 shows the change in the scores alone."""
    sites = sorted(S.site.unique())
    rows = []
    for m in sorted(S.model.unique()):
        o = S[(S.model == m) & (S.condition == "original")]
        if o.empty:
            continue
        t_o = {(s_, c): loso(o, s_, c) for s_ in sites for c in CLASSES}
        for cond in CONDITIONS:
            x = S[(S.model == m) & (S.condition == cond)]
            if x.empty:
                continue
            fixed = counts_at(x, t_o)
            ret = counts_at(x, {(s_, c): loso(x, s_, c) for s_ in sites for c in CLASSES})
            orc = oracle_f1(x, sites)
            for c in CLASSES:
                rows.append({"model": m, "condition": cond, "cls": c, "fixed": prf(fixed[fixed.cls == c])[2],
                             "retuned": prf(ret[ret.cls == c])[2], "best_per_site": orc[c]})
    T = pd.DataFrame(rows)
    for k in ("fixed", "retuned", "best_per_site"):
        base = T[T.condition == "original"].set_index(["model", "cls"])[k]
        T[f"{k}_diff"] = T[k] - [base.get((m, c), np.nan) for m, c in zip(T.model, T.cls)]
    common.save_table(T, "fix_thr_check")
    pd.set_option("display.width", 200)
    tag("F1 change against the original audio, three ways (fixed: original LOSO thresholds; retuned: LOSO on the "
        "condition; best_per_site: each site's best threshold):\n" +
        T[T.condition != "original"][["model", "condition", "cls", "fixed_diff", "retuned_diff", "best_per_site_diff"]]
        .round(3).to_string(index=False))


def dc(a) -> None:
    """|mean| over standard deviation of whole recordings: every dev file, up to 50 per training site, every
    evaluation file."""
    import soundfile as sf
    rows = []
    for split in ("validation", "train", "evaluation"):
        for site in paths.SITES[split]:
            files = sorted((paths.audio_dir(split) / site).glob("*.wav"))
            if split == "train" and len(files) > DC_TRAIN_FILES:
                pick = np.random.default_rng(a.seed).choice(len(files), DC_TRAIN_FILES, replace=False)
                files = [files[i] for i in sorted(pick)]
            for w in files[:a.limit]:
                x, sr = sf.read(str(w), dtype="float64", always_2d=True)
                x = x[:, 0]
                rows.append({"split": split, "site": site, "filename": w.name, "seconds": len(x) / sr,
                             "mean": float(x.mean()), "std": float(x.std()),
                             "dc_over_std": float(abs(x.mean()) / max(x.std(), 1e-12))})
            tag(f"dc: {split} {site} {len(files[:a.limit])} files")
    D = pd.DataFrame(rows)
    common.save_table(D, "fix_dc")
    if not D.empty:
        g = D.groupby(["split", "site"]).dc_over_std.agg(["count", "median", lambda v: v.quantile(0.9), "max"])
        g.columns = ["files", "median", "p90", "max"]
        tag("W69 DC offset (|mean| over standard deviation) per site:\n" + g.round(4).to_string())


# =============================================================================== figure

def figures(a=None) -> None:
    from . import slides as sl
    R = sl.table("fix_scores")
    if R is None or R.empty:
        return
    plt = sl.plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(sl.W + 2, sl.H), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.3})
    models = [m for m in ("nave", "whalevad", "yolo") if m in set(R.model)]
    w = 0.26
    for j, m in enumerate(models):
        g = R[(R.model == m) & (R.cls == "d") & (R.thresholds == "retuned")].set_index("condition")
        for i, (cond, lab) in enumerate((("original", "original"), ("flat_24_28", "24-28 Hz hidden"),
                                         ("flat_100_104", "100-104 Hz hidden"))):
            if cond not in g.index:
                continue
            r = g.loc[cond]
            x = j + (i - 1) * w
            ax.bar(x, r.f1, w * 0.92, color=sl.COLOURS[m], alpha={0: 0.45, 1: 1.0, 2: 0.25}[i])
            if cond != "original":
                ax.errorbar(x, r.f1, yerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], color=sl.INK, lw=1, capsize=2)
                ax.text(x, r.f1 + (r.hi - r["diff"]) + 0.006, f"{r['diff']:+.2f}", ha="center", va="bottom", fontsize=11)
    ax.set_xticks(range(len(models)), [sl.MODEL_NAMES[m] for m in models])
    ax.set_ylabel("D-call F1 (dev, LOSO thresholds)")
    ax.set_title("Hiding 24-28 Hz lowers NAVE's D F1\n(light: original, dark: hidden, faint: 100-104 Hz hidden)", fontsize=14)
    ax.grid(axis="x", visible=False)
    for m in models:
        g = R[(R.model == m) & (R.cls == "d")]
        o = g[(g.condition == "original") & (g.thresholds == "retuned")]
        z = g[(g.condition == "flat_24_28") & (g.thresholds == "original thresholds")]
        if len(o) and len(z):
            o, z = o.iloc[0], z.iloc[0]
            bx.annotate("", xy=(z.recall, z.precision), xytext=(o.recall, o.precision),
                        arrowprops=dict(arrowstyle="-|>", color=sl.COLOURS[m], lw=2.2))
            bx.plot(o.recall, o.precision, "o", color=sl.COLOURS[m], ms=9, mfc="white", mew=2)
            bx.plot(z.recall, z.precision, "o", color=sl.COLOURS[m], ms=9, label=sl.MODEL_NAMES[m])
    bx.set_xlabel("recall")
    bx.set_ylabel("precision")
    bx.set_title("same thresholds: half the false alarms,\nbut a fifth of the hits gone too (open: original)", fontsize=14)
    bx.legend(loc="best")
    sl.save(fig, "sc6_fix")
    figure_dc()
    figure_highpass()
    figure_seeds()
    figure_offset()


def figure_dc() -> None:
    """W69: change of hits and false alarms with the 0.6 Hz oscillation; DC offset per site."""
    from . import slides as sl
    R, D = sl.table("fix_w69"), sl.table("fix_dc")
    if R is None or R.empty:
        return
    plt = sl.plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(sl.W + 2, sl.H), gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.3})
    g = R[R.condition == "osc_0p6"]
    models = [m for m in ("nave", "whalevad", "yolo") if m in set(g.model)]
    w = 0.13
    for j, m in enumerate(models):
        for i, c in enumerate(CLASSES):
            r = g[(g.model == m) & (g.cls == c)]
            if r.empty:
                continue
            r = r.iloc[0]
            for k, (col, alpha) in enumerate((("hit_change", 0.45), ("fa_change", 1.0))):
                x = j + (i - 1) * 2.2 * w + (k - 0.5) * w
                v = 100 * r[col]
                ax.bar(x, v, w * 0.92, color=sl.CLASS_COL[c], alpha=alpha)
                lo, hi = 100 * r[f"{col}_lo"], 100 * r[f"{col}_hi"]
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.errorbar(x, v, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], color=sl.INK, lw=1, capsize=2)
    ax.axhline(0, color=sl.INK, lw=0.8)
    ax.set_xticks(range(len(models)), [sl.MODEL_NAMES[m] for m in models])
    ax.set_ylabel("change at the original thresholds (%)")
    ax.set_title("A 0.6 Hz oscillation added to the dev recordings\n(light: hits, dark: false alarms; "
                 + ", ".join(f"{sl.CLASS_SHORT[c]}" for c in CLASSES) + " left to right)", fontsize=14)
    ax.grid(axis="x", visible=False)
    if D is not None and not D.empty:
        order = [(s, sp) for sp in ("validation", "train", "evaluation") for s in paths.SITES[sp] if s in set(D.site)]
        vals = [D[D.site == s].dc_over_std.to_numpy() for s, _ in order]
        import matplotlib
        horiz = ({"orientation": "horizontal"} if tuple(int(v) for v in matplotlib.__version__.split(".")[:2]) >= (3, 10)
                 else {"vert": False})
        bp = bx.boxplot(vals, widths=0.6, patch_artist=True, showfliers=False,
                        medianprops={"color": sl.INK, "lw": 1.5}, **horiz)
        for patch, (_, sp) in zip(bp["boxes"], order):
            patch.set_facecolor({"validation": "#BFD7E3", "train": "#E3E3E3", "evaluation": "#F3D2BE"}[sp])
        bx.set_xscale("log")
        bx.axvline(OSC_AMP, color=sl.COLOURS["nave"], lw=1.5, ls="--")
        bx.set_yticks(range(1, len(order) + 1), [f"{s} ({ {'validation': 'dev', 'train': 'train', 'evaluation': 'eval'}[sp]})" for s, sp in order], fontsize=10)
        bx.set_xlabel("|mean| / standard deviation per recording")
        bx.set_title(f"DC offset per site\n(dashed: the {OSC_AMP} used above)", fontsize=14)
    sl.save(fig, "sc7_dc")


def figure_highpass() -> None:
    """W70: F1 with everything below 2 Hz removed; NAVE's change per site against the site's DC offset."""
    from . import slides as sl
    W, D = sl.table("fix_w70"), sl.table("fix_dc")
    if W is None or W.empty:
        return
    plt = sl.plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(sl.W + 2, sl.H), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})
    A = W[W.site == "all"]
    models = [m for m in ("nave", "whalevad", "yolo") if m in set(A.model)]
    w = 0.13
    for j, m in enumerate(models):
        for i, c in enumerate(CLASSES):
            r = A[(A.model == m) & (A.cls == c) & (A.condition == "hp_2")]
            if r.empty:
                continue
            r = r.iloc[0]
            x0 = j + (i - 1) * 2.4 * w
            ax.bar(x0 - w / 2, r.f1_original, w * 0.92, color=sl.CLASS_COL[c], alpha=0.4)
            ax.bar(x0 + w / 2, r.f1, w * 0.92, color=sl.CLASS_COL[c])
            if np.isfinite(r.lo):
                ax.errorbar(x0 + w / 2, r.f1, yerr=[[max(r["diff"] - r.lo, 0)], [max(r.hi - r["diff"], 0)]],
                            color=sl.INK, lw=1, capsize=2)
            top = max(r.f1, r.f1_original, r.f1 + (r.hi - r["diff"]) if np.isfinite(r.hi) else 0)
            ax.text(x0, top + 0.015, f"{r['diff']:+.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(len(models)), [sl.MODEL_NAMES[m] for m in models])
    ax.set_ylabel("F1 (dev, retuned LOSO thresholds)")
    ax.set_title("Everything below 2 Hz removed before prediction\n(light: original, dark: removed; "
                 + ", ".join(sl.CLASS_SHORT[c] for c in CLASSES) + " left to right)", fontsize=14)
    ax.grid(axis="x", visible=False)
    tops = [max(r.f1, r.f1_original) for r in A.itertuples()]
    ax.set_ylim(0, max(tops) + 0.1)
    P = W[(W.model == "nave") & (W.site != "all")]
    if D is not None and not D.empty and not P.empty:
        med = D[D.split == "validation"].groupby("site").dc_over_std.median()
        order = [s_ for s_ in med.sort_values().index if s_ in set(P.site)]
        for k, c in enumerate(CLASSES):
            for cond, mk in (("hp_2", "o"), ("demean", "s")):
                g = P[(P.condition == cond) & (P.cls == c)].set_index("site").reindex(order)
                if g["diff"].isna().all():
                    continue
                xs = np.arange(len(order)) + (k - 1) * 0.22 + (0.06 if cond == "demean" else -0.06)
                bx.plot(xs, g["diff"].to_numpy(), mk, color=sl.CLASS_COL[c], ms=10,
                        mfc=sl.CLASS_COL[c] if cond == "hp_2" else "white", mew=2,
                        label=f"{sl.CLASS_SHORT[c]}, {'below 2 Hz removed' if cond == 'hp_2' else 'mean removed'}")
        bx.axhline(0, color=sl.INK, lw=0.8)
        bx.set_xticks(range(len(order)), [f"{s_}\n(DC {med[s_]:.2f})" for s_ in order], fontsize=11)
        bx.set_xlim(-0.6, len(order) - 0.4)
        bx.set_ylabel("NAVE F1 change")
        bx.set_title("NAVE per dev site, by DC offset\n(filled: below 2 Hz removed, open: mean removed)", fontsize=14)
        bx.grid(axis="x", visible=False)
        h, lab = bx.get_legend_handles_labels()
        keep = [j for j, t in enumerate(lab) if "below 2 Hz" in t]
        bx.legend([h[j] for j in keep], [lab[j].split(",")[0] for j in keep], loc="upper right", fontsize=10)
    sl.save(fig, "sc8_highpass")


def figure_seeds() -> None:
    """W71: F1 change with each recording's mean removed, per NAVE seed and class."""
    from . import slides as sl
    W = sl.table("fix_w71")
    if W is None or W.empty:
        return
    plt = sl.plt
    a = W[W.site == "all"]
    seeds_ = sorted(a.seed.unique(), key=lambda v: (v == 666, v))
    fig, ax = plt.subplots(figsize=(sl.W, sl.H))
    for k, c in enumerate(CLASSES):
        g = a[a.cls == c].set_index("seed").reindex(seeds_)
        xs = np.arange(len(seeds_)) + (k - 1) * 0.22
        lo = (g["diff"] - g.lo).clip(lower=0).to_numpy()
        hi = (g.hi - g["diff"]).clip(lower=0).to_numpy()
        ax.errorbar(xs, g["diff"], yerr=[lo, hi], fmt="o", color=sl.CLASS_COL[c], ms=10, capsize=3, lw=1.5,
                    label=sl.CLASS_SHORT[c])
    ax.axhline(0, color=sl.INK, lw=0.8)
    ax.set_xticks(range(len(seeds_)), [f"seed {v}" + ("\n(released, W70)" if v == 666 else "") for v in seeds_])
    ax.set_ylabel("F1 change, mean removed (dev, retuned LOSO)")
    ax.set_title("Removing each recording's mean, NAVE by seed", fontsize=15)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="best")
    sl.save(fig, "sc9_seeds")


def figure_offset() -> None:
    """W73: NAVE's F1 by DC offset; the offset of every site in 16-bit counts."""
    from . import slides as sl
    W, D = sl.table("fix_w73"), sl.table("fix_dc")
    if W is None or W.empty:
        return
    plt = sl.plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(sl.W + 2, sl.H), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.32})
    n = W[W.model == "nave"]
    levels = [k for k, _ in W73_LEVELS if k in set(n.condition)]
    xs = np.arange(len(levels))
    T = sl.table("fix_thr_check")
    for c in CLASSES:
        g = n[n.cls == c].set_index("condition").reindex(levels)
        if T is not None and not T.empty:
            b = T[(T.model == "nave") & (T.cls == c)].set_index("condition").reindex(levels)
            ax.plot(xs, b.best_per_site, "-o", color=sl.CLASS_COL[c], ms=9, lw=2, label=sl.CLASS_SHORT[c])
            ax.plot(xs, g.f1, "--", color=sl.CLASS_COL[c], lw=1.5, alpha=0.45)
        else:
            ax.plot(xs, g.f1, "-o", color=sl.CLASS_COL[c], ms=9, lw=2, label=sl.CLASS_SHORT[c])
    if T is not None and not T.empty:
        ax.text(0.02, 0.02, "solid: best threshold per site\ndashed: LOSO thresholds retuned (registered)",
                transform=ax.transAxes, fontsize=10, color=sl.INK, va="bottom")
    ax.set_xticks(xs, [f"{dict(W73_LEVELS)[k]}" for k in levels])
    ax.set_xlabel("DC offset set on every dev recording (16-bit counts)")
    ax.set_ylabel("NAVE F1 (dev)")
    ax.set_title("NAVE by DC offset (0 = mean removed)", fontsize=14)
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.33), ncol=3, fontsize=11)
    ax.grid(axis="x", visible=False)
    if D is not None and not D.empty:
        g = D.assign(counts=D["mean"] * COUNTS).groupby(["split", "site"]).counts.median().reset_index()
        order = {"train": 0, "validation": 1, "evaluation": 2}
        g = g.sort_values(["split", "counts"], key=lambda v: v.map(order) if v.name == "split" else v.abs())
        col = {"train": "#9AA3AA", "validation": sl.COLOURS["whalevad"], "evaluation": sl.COLOURS["nave"]}
        y = np.arange(len(g))
        bx.barh(y, g.counts.abs().clip(lower=1), color=[col[s_] for s_ in g.split])
        for yy, v in zip(y, g.counts):
            bx.text(abs(v) * 1.15 if abs(v) >= 1 else 1.15, yy, f"{v:+.0f}", va="center", fontsize=9)
        bx.set_xscale("log")
        bx.set_xlim(1, 8000)
        bx.set_yticks(y, [f"{s_} ({ {'train': 'train', 'validation': 'dev', 'evaluation': 'eval'}[sp]})"
                          for s_, sp in zip(g.site, g.split)], fontsize=10)
        for k in (130, 550, 1500):
            bx.axvline(k, color=sl.INK, lw=0.8, ls=":")
        bx.set_xlabel("|DC offset| per site, median (16-bit counts)")
        bx.set_title("Every deployment has its own offset", fontsize=14)
        bx.grid(axis="y", visible=False)
    sl.save(fig, "sc10_offset")


STEPS = {"dc": dc, "run": run, "report": report, "figures": figures}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+", choices=list(STEPS) + ["all"], metavar="step")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--models", nargs="+", default=["nave", "whalevad", "yolo"], choices=list(MODELS),
                   help="nave is the released seed 666; nave_s0 to nave_s1337 the other seeds (W71)")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS),
                   help="conditions for run (the original is needed for the report)")
    p.add_argument("--workers", type=int, default=8, help="processes for the flattened audio copies")
    p.add_argument("--limit", type=int, help="first N files per site, for the synthetic test data")
    p.add_argument("--keep", action="store_true", help="keep the audio copies and frame probabilities")
    a = p.parse_args(argv)
    for s in (list(STEPS) if "all" in a.what else a.what):
        STEPS[s](a)


if __name__ == "__main__":
    main()
