"""Tones and reversed calls: does a model answer to the call itself or to energy at its pitch? (W26,
ai-interactions/preregistration.md, 14.11.2026)

    python -m aivis.phase2.stimuli make      # the clips (CPU): outputs/phase2/stimuli/clips/*.wav and manifest.parquet
    python -m aivis.phase2.stimuli run       # every model on them through the Phase II adapters (GPU), resumable
    python -m aivis.phase2.stimuli report    # tables stimuli_results, stimuli_rates, stimuli_window and a summary
    python -m aivis.phase2.stimuli all

Calls and backgrounds: the Phase I probe calls (outputs/phase1/probes/calls.parquet, 40 per class) and their
call-free backgrounds (backgrounds.parquet). Without them (test mode) the calls are picked with the Phase I rule
and the backgrounds from stretches with no label and no model event. Each call gets one background of its own
site (fixed seed) and all its variants use it. Clips are 60 s with the call centred at 37.5 s.

Variants, all built from the cut-out call of the Phase I probes (band-pass to the label band, 0.5 s padding,
0.3 s ramps):
    paste       the cut-out at its own SNR (the Phase I shift probe at 0 Hz)
    reversed    the same cut-out reversed in time with the same gain: same spectrum, energy and duration
    shift o     the cut-out shifted by o Hz (single sideband, Phase I), BMABZ only
    tone o      a pure tone at the call's pitch plus o Hz, the call's duration with 0.3 s ramps, and the mean power
                the call has in paste (cut-out power times its call share: band power minus noise over band power);
                every offset of OFFSETS for BMABZ, only 0 for D and BP
Pitch of a call: the peak of the cut-out's power spectrum (Hann, 16384-point FFT), 23 to 29 Hz for BMABZ (as the
Phase I Z-call pitch), inside the label band otherwise.

Models: YOLO, Whale-VAD and NAVE (seed 666) with the in-sample thresholds of the Phase I probes; the other four
NAVE seeds with the in-sample thresholds of their best epoch (aivis.phase2.epochs, else the checkpoint's own);
the augmented runs (AUG, aivis.phase1.train_aug) with the thresholds stored in their best checkpoint. Detection as
in the Phase I probes: frame models, median-filtered probabilities, events at the threshold, IoU above 0.3 with
the call; YOLO, boxes after the baseline's NMS (conf 0.01) of the class with IoU above 0.3 and confidence at or
above the threshold. Every class is checked, so a tone found as BP shows up too.
Tables: stimuli_results (clip x model: det_<class>, peak_<class>, detected = the call's own class),
stimuli_rates (model, class, variant, offset: detection rate) and stimuli_window (model, variant: offsets where
BMABZ detection stays at or above half its value at 0, as aivis.phase2.epochs.window).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from .. import paths
from ..phase1 import probes as p1
from . import adapters, common, events
from .common import CENTRE_S, CLASSES, CLIP_S, SR, say

OUT = common.ROOT / "stimuli"
CLIPS = OUT / "clips"
OFFSETS = [-3.0, -2.5, -2.0, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
N_FFT = 16384
PAD_S, RAMP_S = 0.5, 0.3
SEEDS = (0, 1, 42, 1337)


def tag(msg):
    say("stimuli", msg)


# -------------------------------------------------------------------------------- make

def own_backgrounds(n_per_site: int, seed: int) -> pd.DataFrame:
    """60 s stretches of every dev site with no label within 5 s and no model event (when the Phase I
    probe backgrounds are missing, e.g. in test mode). Falls back to the start of a file if nothing is free."""
    busy = events.busy_intervals()
    by_file = {k: g for k, g in busy.groupby(["dataset", "filename"])}
    durs = events.file_durations()
    rng = np.random.default_rng(seed)
    rows = []
    for site in paths.SITES["validation"]:
        files = sorted(fn for (d, fn) in durs if d == site)
        got = 0
        for _ in range(500 * n_per_site):
            if got >= n_per_site or not files:
                break
            fn = files[int(rng.integers(len(files)))]
            fd = durs[(site, fn)]
            if fd < CLIP_S + 10:
                continue
            t0 = float(rng.uniform(0, fd - CLIP_S))
            b = by_file.get((site, fn))
            if b is not None and ((b.start_s < t0 + CLIP_S + 5) & (b.end_s > t0 - 5)).any():
                continue
            rows.append({"bg_id": len(rows), "dataset": site, "split": "validation", "filename": fn, "t0": t0})
            got += 1
        if got == 0 and files:
            tag(f"{site}: no free 60 s stretch, using the start of a file (test data only)")
            rows.append({"bg_id": len(rows), "dataset": site, "split": "validation", "filename": files[0], "t0": 0.0})
    return pd.DataFrame(rows)


def calls_and_backgrounds(a) -> tuple[pd.DataFrame, pd.DataFrame]:
    c, b = p1.PROBE_ROOT / "calls.parquet", p1.PROBE_ROOT / "backgrounds.parquet"
    if c.exists() and b.exists():
        calls, bgs = pd.read_parquet(c), pd.read_parquet(b)
        tag(f"Phase I probe calls ({len(calls)}) and backgrounds ({len(bgs)})")
    else:
        tag("no Phase I probe calls: picking calls with the Phase I rule")
        try:
            calls = p1.pick_calls(a.calls_per_class)
        except ValueError:                      # a class without isolated clear calls (short test files)
            tag("Phase I rule found no calls for a class: any dev label whose clip fits (test data only)")
            lab = common.load_table("labels_validation", phase=1)
            durs = events.file_durations()
            centre = (lab.start_s + lab.end_s) / 2
            fd = np.array([durs.get((d, f), 3600.0) for d, f in zip(lab.dataset, lab.filename)])
            ok = events.fits(centre.to_numpy(), fd) & (lab.duration <= 25) & (lab.start_s >= 20)
            calls = lab[ok].sample(frac=1, random_state=a.seed).groupby("cls").head(a.calls_per_class).reset_index(drop=True)
        bgs = own_backgrounds(4, a.seed)
    calls = calls.groupby("cls", group_keys=False).head(a.calls_per_class).reset_index(drop=True)
    return calls, bgs


def call_pitch(core: np.ndarray, cls: str, lo: float, hi: float) -> float:
    X = np.abs(np.fft.rfft(core * np.hanning(len(core)), n=max(N_FFT, len(core)))) ** 2
    fr = np.fft.rfftfreq(max(N_FFT, len(core)), 1 / SR)
    a, b = (23.0, 29.0) if cls == "bmabz" else (lo, hi)
    sel = (fr >= a) & (fr <= b)
    if not sel.any():
        sel = (fr >= lo) & (fr <= hi)
    return float(fr[sel][np.argmax(X[sel])])


def tone(n: int, n_pad: int, hz: float, power: float) -> np.ndarray:
    """A pure tone in the core of an n-sample buffer (n_pad zeros at both ends), 0.3 s ramps, mean power `power`
    over the core."""
    m = n - 2 * n_pad
    t = np.arange(m) / SR
    x = np.sin(2 * np.pi * hz * t) * p1.taper(m, int(RAMP_S * SR))
    x *= np.sqrt(power / max(float(np.mean(x ** 2)), 1e-30))
    out = np.zeros(n)
    out[n_pad:n_pad + m] = x
    return out


def make(a) -> None:
    if (OUT / "manifest.parquet").exists() and not a.force:
        tag("make: done")
        return
    calls, bgs = calls_and_backgrounds(a)
    common.ensure(CLIPS)
    w = p1.Writer(CLIPS, CLIP_S)
    rng = np.random.default_rng(a.seed)
    for k, call in enumerate(calls.itertuples()):
        lo, hi = float(call.low_frequency), float(call.high_frequency)
        dur = float(call.end_s - call.start_s)
        cand = bgs[bgs.dataset == call.dataset]
        if cand.empty:
            tag(f"call {call.label_id}: no background of {call.dataset}, skipped")
            continue
        b = cand.iloc[int(rng.integers(len(cand)))]
        bg = p1.read(b.split, b.dataset, b.filename, float(b.t0), CLIP_S)
        seg = p1.read("validation", call.dataset, call.filename, call.start_s - PAD_S, dur + 2 * PAD_S)
        cut = p1.bandpass(seg, lo, hi) * p1.taper(len(seg), int(RAMP_S * SR))
        n_pad = int(PAD_S * SR)
        core = cut[n_pad:len(cut) - n_pad]
        n_noise = p1.band_noise(p1.read("validation", call.dataset, call.filename, call.start_s - 20, 15), lo, hi)
        bp_core = p1.band_power(core, lo, hi)
        p_call = max(bp_core - n_noise, 1e-30)
        gain = np.sqrt(p1.snr_to_call_ratio(call.snr_db) * p1.band_noise(bg, lo, hi) / p_call)
        power = gain ** 2 * float(np.mean(core ** 2)) * min(max(p_call / max(bp_core, 1e-30), 0.0), 1.0)
        pitch = call_pitch(core, call.cls, lo, hi)
        at = int(round((CENTRE_S - dur / 2 - PAD_S) * SR))

        def put(sig):
            x = bg.copy()
            e = min(at + len(sig), len(x))
            x[at:e] += sig[:e - at]
            return x

        meta = {"call_id": int(call.label_id), "cls": call.cls, "fine": call.fine, "site": call.dataset,
                "call_t0": CENTRE_S - dur / 2, "call_t1": CENTRE_S + dur / 2, "orig_snr_db": float(call.snr_db),
                "pitch_hz": pitch, "bg_id": int(b.bg_id)}
        w.add(put(gain * cut), variant="paste", offset=0.0, **meta)
        w.add(put(gain * cut[::-1].copy()), variant="reversed", offset=0.0, **meta)
        for o in (OFFSETS if call.cls == "bmabz" else [0.0]):
            if call.cls == "bmabz" and o != 0.0:
                w.add(put(gain * p1.ssb_shift(cut, o)), variant="shift", offset=o, **meta)
            w.add(put(tone(len(cut), n_pad, pitch + o, power)), variant="tone", offset=o, tone_hz=pitch + o, **meta)
        if k % 20 == 0:
            tag(f"make: {k + 1}/{len(calls)} calls, {w.n} clips")
    man = pd.DataFrame(w.rows)
    man.to_parquet(OUT / "manifest.parquet")
    tag(f"make: {len(man)} clips -> {CLIPS}")


# --------------------------------------------------------------------------------- run

def model_list(a) -> list[str]:
    from . import epochs
    out = list(a.models)
    if a.seeds:
        out += [f"nave_s{s}" for s in SEEDS]
    if a.aug:
        out += [f"aug_s{epochs.info(r)['seed']}" for r in epochs.find_runs("aug")]
    return out


def checkpoint(m: str):
    from . import epochs
    from ..phase1 import seeds
    if m.startswith("nave_s"):
        return seeds.ckpt(int(m[6:]))
    for r in epochs.find_runs("aug"):
        if f"aug_s{epochs.info(r)['seed']}" == m:
            return r / "nave_best.pt"
    raise FileNotFoundError(m)


def model_thresholds(m: str) -> list[float]:
    """In-sample thresholds [bmabz, d, bp] for the detection rule."""
    if m in common.MODELS:
        t = json.loads((common.P1_TABLES / "thresholds.json").read_text())[m]
        return [float(x) for x in t.get("insample_iou0.3", t.get("default"))]
    from . import epochs
    if m.startswith("nave_s"):
        seed = int(m[6:])
        for r in epochs.find_runs("base"):
            ri = epochs.info(r)
            if ri["seed"] == seed and ri["best_epoch"] is not None:
                f = epochs.epoch_dir(ri["run"], ri["best_epoch"]) / "thresholds.json"
                if f.exists() and json.loads(f.read_text()).get("insample"):
                    return [float(x) for x in json.loads(f.read_text())["insample"]]
    ck = torch.load(checkpoint(m), map_location="cpu", weights_only=False)
    return [float(x) for x in (ck.get("thresholds") or [0.5, 0.5, 0.5])]


def iou(t0: float, t1: float, s: np.ndarray, e: np.ndarray) -> np.ndarray:
    inter = np.clip(np.minimum(t1, e) - np.maximum(t0, s), 0, None)
    return inter / np.maximum((t1 - t0) + (e - s) - inter, 1e-9)


def frame_rows(P: np.ndarray, chunk: pd.DataFrame, thr: list[float]) -> list[dict]:
    from ..phase1 import core
    rows = []
    for j, r in enumerate(chunk.itertuples()):
        sm = core.smooth(P[j])
        f0 = int(max(0, np.floor(r.call_t0 / core.HOP_S)))
        f1 = int(min(len(sm), np.ceil(r.call_t1 / core.HOP_S)))
        res = {"filename": r.filename}
        for k, c in enumerate(CLASSES):
            t = float(core.GRID[np.argmin(np.abs(core.GRID - thr[k]))])
            s, e, _ = core.runs_to_events(sm[:, k], t)
            res[f"det_{c}"] = bool(len(s) and (iou(r.call_t0, r.call_t1, s, e) > 0.3).any())
            res[f"peak_{c}"] = float(sm[f0:max(f1, f0 + 1), k].max())
        rows.append(res)
    return rows


def yolo_rows(ad, audio: np.ndarray, chunk: pd.DataFrame, thr: list[float], dets: list | None = None) -> list[dict]:
    """Detection rows of YOLO; dets (one list of boxes per clip) replaces ad.detections when given."""
    rows = []
    for j, (x, r) in enumerate(zip(audio, chunk.itertuples())):
        d = pd.DataFrame(ad.detections(x, conf=0.01) if dets is None else dets[j])
        res = {"filename": r.filename}
        for k, c in enumerate(CLASSES):
            g = d[d.cls == c] if len(d) else d
            if len(g):
                v = iou(r.call_t0, r.call_t1, g.t0.to_numpy(), g.t1.to_numpy())
                conf = g.conf.to_numpy()
                res[f"det_{c}"] = bool(((v > 0.3) & (conf >= thr[k])).any())
                res[f"peak_{c}"] = float(conf[v > 0.1].max()) if (v > 0.1).any() else 0.0
            else:
                res[f"det_{c}"], res[f"peak_{c}"] = False, 0.0
        rows.append(res)
    return rows


def run_models(man: pd.DataFrame, clips, runs, models: list[str], a) -> None:
    """Every model on the clips of a manifest (Phase I detection rule); one table per model in runs/."""
    common.ensure(runs)
    for m in models:
        out = runs / f"{m}.parquet"
        if out.exists() and not a.force:
            tag(f"run {m}: done")
            continue
        try:
            if m == "yolo":
                ad = adapters.YoloAdapter(a.device, test=a.test)
            elif m in common.MODELS:
                ad = adapters.load(m, a.device, a.test)
            else:
                ad = adapters.FrameAdapter("nave", a.device, weights=checkpoint(m))
            thr = model_thresholds(m)
        except (FileNotFoundError, SystemExit, KeyError) as e:
            tag(f"run {m}: skipped ({type(e).__name__}: {e})")
            continue
        rows = []
        timer = common.Timer(f"run {m}", 120)
        for i in range(0, len(man), a.batch):
            chunk = man.iloc[i:i + a.batch]
            audio = np.stack([sf.read(str(clips / f), dtype="float32")[0] for f in chunk.filename])
            if m == "yolo":
                rows += yolo_rows(ad, audio, chunk, thr)
            else:
                with torch.no_grad():
                    P = ad.probs(torch.from_numpy(audio).to(ad.device)).float().cpu().numpy()
                rows += frame_rows(P, chunk, thr)
            timer.tick(min(i + a.batch, len(man)), len(man))
        t = pd.DataFrame(rows).assign(model=m, thr_bmabz=thr[0], thr_d=thr[1], thr_bp=thr[2])
        t.to_parquet(out)
        tag(f"run {m}: {len(t)} clips, thresholds {thr}")


def run(a) -> None:
    man = pd.read_parquet(OUT / "manifest.parquet")
    if a.limit:
        man = man.groupby(["cls", "variant"], group_keys=False).head(a.limit)
    run_models(man, CLIPS, OUT / "runs", model_list(a), a)


# ------------------------------------------------------------------------------ report

def report(a) -> None:
    from .epochs import window
    man = pd.read_parquet(OUT / "manifest.parquet")
    parts = [pd.read_parquet(f) for f in sorted((OUT / "runs").glob("*.parquet"))]
    if not parts:
        raise SystemExit("no model runs (python -m aivis.phase2.stimuli run)")
    R = man.merge(pd.concat(parts, ignore_index=True), on="filename")
    R["detected"] = [bool(getattr(r, f"det_{r.cls}")) for r in R.itertuples()]
    R["peak"] = [float(getattr(r, f"peak_{r.cls}")) for r in R.itertuples()]
    common.save_table(R, "stimuli_results")
    rates = (R.groupby(["model", "cls", "variant", "offset"])
             .agg(n=("detected", "size"), detected=("detected", "mean"), peak=("peak", "mean"),
                  as_bmabz=("det_bmabz", "mean"), as_d=("det_d", "mean"), as_bp=("det_bp", "mean")).reset_index())
    common.save_table(rates, "stimuli_rates")
    win = []
    z = R[R.cls == "bmabz"]
    for m, g in z.groupby("model"):
        paste0 = g[g.variant == "paste"].detected.mean()
        sh = g[g.variant.isin(["shift", "paste"])].groupby("offset").detected.mean()
        tn = g[g.variant == "tone"].groupby("offset").detected.mean()
        for name, s in (("shift", sh), ("tone", tn)):
            if 0.0 in s.index:
                win.append({"model": m, "variant": name, "paste": float(paste0), **window(s)})
    W = pd.DataFrame(win)
    common.save_table(W, "stimuli_window")
    pd.set_option("display.width", 200)
    base = rates[rates.variant.isin(["paste", "reversed"]) | ((rates.variant == "tone") & (rates.offset == 0))]
    base = base.assign(v=np.where(base.variant == "tone", "tone 0", base.variant))
    tag("detection of the call's own class: paste, reversed, tone at the call's pitch:\n"
        + base.pivot_table(index=["model"], columns=["cls", "v"], values="detected").round(2).to_string())
    if len(W):
        tag("BMABZ: offsets where detection stays at or above half its value at 0 (Hz):\n"
            + W.set_index(["model", "variant"])[["det0", "lo", "hi", "width"]].round(2).to_string())
    t = base[(base.model == "nave")].set_index(["cls", "v"]).detected
    msg = []
    if ("bmabz", "tone 0") in t.index and ("bmabz", "paste") in t.index and t[("bmabz", "paste")] > 0:
        msg.append(f"(a) tone 0 / paste = {t[('bmabz', 'tone 0')]:.2f} / {t[('bmabz', 'paste')]:.2f} = "
                   f"{t[('bmabz', 'tone 0')] / t[('bmabz', 'paste')]:.2f}")
    if len(W) and {"tone", "shift"} <= set(W[W.model == "nave"].variant):
        wn = W[W.model == "nave"].set_index("variant")
        msg.append(f"(b) edges tone {wn.loc['tone', 'lo']:+.2f} / {wn.loc['tone', 'hi']:+.2f}, shift "
                   f"{wn.loc['shift', 'lo']:+.2f} / {wn.loc['shift', 'hi']:+.2f} Hz")
    for m in ("nave", "yolo"):
        u = base[base.model == m].set_index(["cls", "v"]).detected
        if ("d", "reversed") in u.index and ("d", "paste") in u.index and u[("d", "paste")] > 0:
            msg.append(f"(c) {m} D reversed / paste = {u[('d', 'reversed')]:.2f} / {u[('d', 'paste')]:.2f} = "
                       f"{u[('d', 'reversed')] / u[('d', 'paste')]:.2f}")
    if msg:
        tag("W26, NAVE (seed 666) unless named: " + "; ".join(msg))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["make", "run", "report", "all"])
    p.add_argument("--calls-per-class", type=int, default=40)
    p.add_argument("--models", nargs="+", default=list(common.MODELS), choices=list(common.MODELS))
    p.add_argument("--no-seeds", dest="seeds", action="store_false", help="leave out the other four NAVE seeds")
    p.add_argument("--no-aug", dest="aug", action="store_false", help="leave out the augmented runs")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, help="test: at most this many clips per class and variant")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    for s in (["make", "run", "report"] if a.step == "all" else [a.step]):
        {"make": make, "run": run, "report": report}[s](a)


if __name__ == "__main__":
    main()
