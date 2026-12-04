"""What the models take from the context beyond W7: misses and false alarms without context (W32), call neighbours
next to a faint call (W33), and the level of the context (W34). ai-interactions/preregistration.md, 14.11.2026.

    python -m aivis.phase2.context misses          # W32, from the W7 runs (table span_context), CPU, seconds
    python -m aivis.phase2.context make            # W33 clips (CPU): outputs/phase2/context/clips, manifest.parquet
    python -m aivis.phase2.context run             # W33, the three models on them (GPU)
    python -m aivis.phase2.context report          # W33 table ctx_neighbours
    python -m aivis.phase2.context level           # W34 (GPU)
    python -m aivis.phase2.context all

W32: events all three models miss (categories miss_all_clear, miss_all_faint, d_lowsnr_miss) and the models' own
false alarms (fa_only_<model>, fa_shared), with everything outside the event replaced by its call-free
background (both0 of span_context). Table ctx_misses.

W33: the Phase I probe calls (outputs/phase1/probes/calls.parquet) are the targets: cut out as in the Phase I
probes and pasted into one call-free background of their own site at -6, -3, 0 and +3 dB (call / noise), the
target centred at 37.5 s. Variants: alone; with two other probe calls of the same class at their own SNR before
and after it (centres 13 s away for BP; for BMABZ and D at least 10 s and with a 2 s gap); with two calls of
another class at the same places (BMABZ and D get BP calls, BP gets BMABZ calls; a place moves out only as far
as needed to keep the 2 s gap). Neighbours are probe calls of at most 10 s. Detection of the target with the rule
and in-sample thresholds of the Phase I probes (aivis.phase2.stimuli). Table ctx_neighbours.

W34: every event of the set that a model hits (orig): everything more than 1 s outside the event scaled by -10,
+10 and +20 dB, with a 0.5 s raised-cosine transition, the event and 1 s around it untouched; retention as W7,
(score - score of the background clip) / (score of the original - score of the background clip). Table ctx_level.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from ..phase1 import probes as p1
from . import adapters, common, events, stimuli
from .common import CENTRE_S, CLIP_S, MODELS, SR, say

OUT = common.ROOT / "context"
CLIPS = OUT / "clips"
SNRS = (-6.0, -3.0, 0.0, 3.0)
OTHER = {"bmabz": "bp", "d": "bp", "bp": "bmabz"}
LEVELS = (-10.0, 10.0, 20.0)
MISS_CATS = ("miss_all_clear", "miss_all_faint", "d_lowsnr_miss")


def tag(msg):
    say("context", msg)


# ------------------------------------------------------------------------------- W32

def misses(a) -> None:
    C = common.load_table("span_context")
    o = C[C.context == "both0"].copy()
    o["gain"] = o.score - o.score_orig
    rows = []
    for m in MODELS:
        g = o[(o.model == m) & o.category.isin(MISS_CATS)]
        f = o[(o.model == m) & o.category.isin([f"fa_only_{m}", "fa_shared"])]
        rows.append({"model": m, "n_misses": len(g), "misses_gain_above_0.1": float((g.gain > 0.1).mean()) if len(g) else np.nan,
                     "misses_median_gain": float(g.gain.median()) if len(g) else np.nan,
                     "n_false_alarms": len(f), "false_alarms_median_retention": float(f.retention.median()) if len(f) else np.nan})
    T = pd.DataFrame(rows)
    common.save_table(T, "ctx_misses")
    pd.set_option("display.width", 200)
    tag("W32, everything outside the event replaced by its background:\n" + T.round(3).to_string(index=False))


# ------------------------------------------------------------------------------- W33

def cutout(call):
    """Cut-out of a probe call as in the Phase I probes: (padded signal, n_pad, call power p_call, duration)."""
    lo, hi = float(call.low_frequency), float(call.high_frequency)
    dur = float(call.end_s - call.start_s)
    seg = p1.read("validation", call.dataset, call.filename, call.start_s - stimuli.PAD_S, dur + 2 * stimuli.PAD_S)
    cut = p1.bandpass(seg, lo, hi) * p1.taper(len(seg), int(stimuli.RAMP_S * SR))
    n_pad = int(stimuli.PAD_S * SR)
    n_noise = p1.band_noise(p1.read("validation", call.dataset, call.filename, call.start_s - 20, 15), lo, hi)
    p_call = max(p1.band_power(cut[n_pad:len(cut) - n_pad], lo, hi) - n_noise, 1e-30)
    return cut, n_pad, p_call, dur


def paste_at(x: np.ndarray, call, cut: np.ndarray, p_call: float, dur: float, centre: float, ratio: float) -> None:
    """Add the cut-out to x (in place) with its call centred at `centre`, scaled to call / noise `ratio` in x's
    own band noise."""
    lo, hi = float(call.low_frequency), float(call.high_frequency)
    gain = np.sqrt(ratio * p1.band_noise(x, lo, hi) / p_call)
    at = int(round((centre - dur / 2 - stimuli.PAD_S) * SR))
    s0, e0 = max(at, 0), min(at + len(cut), len(x))
    if e0 > s0:
        x[s0:e0] += gain * cut[s0 - at:e0 - at]


def make(a) -> None:
    if (OUT / "manifest.parquet").exists() and not a.force:
        tag("make: done")
        return
    calls, bgs = stimuli.calls_and_backgrounds(a)
    common.ensure(CLIPS)
    w = p1.Writer(CLIPS, CLIP_S)
    rng = np.random.default_rng(a.seed)
    cache = {}

    def cut_of(r):
        if r.label_id not in cache:
            cache[r.label_id] = cutout(r)
        return cache[r.label_id]

    short = calls[(calls.end_s - calls.start_s) <= 10]
    for k, t in enumerate(calls.itertuples()):
        cand = bgs[bgs.dataset == t.dataset]
        if cand.empty:
            continue
        b = cand.iloc[int(rng.integers(len(cand)))]
        bg = p1.read(b.split, b.dataset, b.filename, float(b.t0), CLIP_S)
        cut_t, _, p_t, dur_t = cut_of(t)
        same = short[(short.cls == t.cls) & (short.label_id != t.label_id)]
        other = short[short.cls == OTHER[t.cls]]
        if len(same) < 2 or len(other) < 2:
            continue
        nb_same = same.sample(2, random_state=int(rng.integers(1 << 31)))
        nb_other = other.sample(2, random_state=int(rng.integers(1 << 31)))
        places = []
        for side, r in zip((-1, 1), nb_same.itertuples()):
            d = 13.0 if t.cls == "bp" else max(10.0, (dur_t + cut_of(r)[3]) / 2 + 2)
            places.append(side * d)
        variants = {"alone": [], "same class": list(zip(places, nb_same.itertuples())),
                    "other class": [(np.sign(pl) * max(abs(pl), (dur_t + cut_of(r)[3]) / 2 + 2), r)
                                    for pl, r in zip(places, nb_other.itertuples())]}
        for snr in SNRS:
            for v, nbs in variants.items():
                x = bg.copy()
                for pl, r in nbs:
                    cut_n, _, p_n, dur_n = cut_of(r)
                    paste_at(x, r, cut_n, p_n, dur_n, CENTRE_S + pl, p1.snr_to_call_ratio(r.snr_db))
                paste_at(x, t, cut_t, p_t, dur_t, CENTRE_S, 10 ** (snr / 10))
                w.add(x, call_id=int(t.label_id), cls=t.cls, fine=t.fine, site=t.dataset, snr=snr, variant=v,
                      call_t0=CENTRE_S - dur_t / 2, call_t1=CENTRE_S + dur_t / 2,
                      neighbours=",".join(f"{r.label_id}@{pl:+.1f}" for pl, r in nbs))
        if k % 20 == 0:
            tag(f"make: {k + 1}/{len(calls)} targets, {w.n} clips")
    man = pd.DataFrame(w.rows)
    man.to_parquet(OUT / "manifest.parquet")
    tag(f"make: {len(man)} clips -> {CLIPS}")


def run(a) -> None:
    man = pd.read_parquet(OUT / "manifest.parquet")
    if a.limit:
        man = man.groupby(["cls", "variant"], group_keys=False).head(a.limit)
    stimuli.run_models(man, CLIPS, OUT / "runs", list(a.models), a)


def report(a) -> None:
    man = pd.read_parquet(OUT / "manifest.parquet")
    parts = [pd.read_parquet(f) for f in sorted((OUT / "runs").glob("*.parquet"))]
    if not parts:
        raise SystemExit("no model runs (python -m aivis.phase2.context run)")
    R = man.merge(pd.concat(parts, ignore_index=True), on="filename")
    R["detected"] = [bool(getattr(r, f"det_{r.cls}")) for r in R.itertuples()]
    common.save_table(R, "ctx_neighbours")
    pd.set_option("display.width", 200)
    t = R.groupby(["model", "cls", "variant"]).detected.mean().unstack("variant")
    t["same - alone"] = t["same class"] - t["alone"]
    t["other - alone"] = t["other class"] - t["alone"]
    tag("W33, detection of the target pooled over the four SNRs:\n" + t.round(3).to_string())
    tag("per SNR:\n" + R.pivot_table(index=["model", "cls", "snr"], columns="variant", values="detected").round(2).to_string())


# ------------------------------------------------------------------------------- W34

def envelope(box: adapters.Box, n: int, gain_db: float) -> np.ndarray:
    t = np.arange(n) / SR
    g_out = 10 ** (gain_db / 20)
    a0, a1 = box.t0 - 1.0, box.t1 + 1.0
    d = np.maximum(a0 - t, t - a1)                       # distance outside the kept span (negative inside)
    ramp = np.clip(d / 0.5, 0, 1)
    ramp = 0.5 - 0.5 * np.cos(np.pi * ramp)
    return 1 + (g_out - 1) * ramp


def level(a) -> None:
    ev = events.load()
    ads = {m: adapters.load(m, a.device, a.test) for m in a.models}
    if "yolo" in ads and a.workers:
        ads["yolo"].start_pool(a.workers)
    rows = []
    timer = common.Timer("level", 60)
    for i, r in enumerate(ev.itertuples(), 1):
        hit = [m for m in ads if getattr(r, f"out_{m}", None) == "hit"]
        if not hit:
            continue
        c = events.clip(r, "orig")
        x, b, box = c["audio"], c["background"], c["box"]
        audio = np.stack([x, b] + [x * envelope(box, len(x), g) for g in LEVELS]).astype(np.float32)
        for m in hit:
            ad = ads[m]
            if m == "yolo":
                sc = ad.score(audio, box, batch=a.batch, workers=a.workers)
            else:
                sc = ad.score(torch.from_numpy(audio).to(ad.device), box, batch=a.batch)
            for g, v in zip(LEVELS, sc[2:]):
                den = sc[0] - sc[1]
                rows.append({"event_id": r.event_id, "model": m, "cls": r.cls, "category": r.category, "level_db": g,
                             "score": float(v), "score_orig": float(sc[0]), "score_bg": float(sc[1]),
                             "retention": float((v - sc[1]) / den) if abs(den) > 1e-6 else np.nan})
        timer.tick(i, len(ev), r.event_id)
    T = pd.DataFrame(rows)
    common.save_table(T, "ctx_level")
    pd.set_option("display.width", 200)
    tag("W34, median retention of hits with the context (more than 1 s outside the event) scaled:\n"
        + T.pivot_table(index="level_db", columns="model", values="retention", aggfunc="median").round(3).to_string()
        + "\n  hits per model: " + ", ".join(f"{m} {T[T.model == m].event_id.nunique()}" for m in a.models))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["misses", "make", "run", "report", "level", "all"])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--calls-per-class", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--limit", type=int, help="test: at most this many clips per class and variant")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    steps = ["misses", "make", "run", "report", "level"] if a.step == "all" else [a.step]
    for s in steps:
        {"misses": misses, "make": make, "run": run, "report": report, "level": level}[s](a)


if __name__ == "__main__":
    main()
