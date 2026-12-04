"""Animations for the final presentation. They illustrate findings that are already tested (no new test):

    training   NAVE learning, epoch by epoch: pitch window, training paths, parts switching off (W14 to W19, W28, W43)
    level      one fin whale pulse, its surroundings turned from -10 to +20 dB: the scores of the three models, and
               NAVE with its two 60 s averages frozen (W34, W35)
    slide      a 10 s stretch 20 dB louder moving towards the same pulse: NAVE reacts as soon as it is inside its
               60 s tile, Whale-VAD only when it is close (W38)
    pitch      a Z-call (A unit) and a pure tone shifted from -3 to +3 Hz: where NAVE finds them, against the pitch of
               its training calls and of the 2019/20 calls (W14, W26)

    python -m aivis.phase2.animate compute --device cuda   # level, slide, pitch (GPU, dev audio, a few minutes)
    python -m aivis.phase2.animate render                  # every animation whose data exist (CPU)
    python -m aivis.phase2.animate render --only training

compute writes outputs/phase2/animate/<name>.npz; render writes results/phase2/animations/<name>.mp4 (if ffmpeg
is installed) and <name>.gif. The event of level and slide is the example of fig 15b (outputs/phase2/norm/
example.npz); the Z-call of pitch is the BMABZ probe call (A unit) with the highest SNR that NAVE finds unshifted
and misses at -2 and +2 Hz. Scores: event score as in W34 (mean class probability over the event box) for the
frame models, adapters.YoloAdapter.score for YOLO; traces are the smoothed class probabilities (Phase I median
filter); thresholds are the Phase I in-sample thresholds.
"""
from __future__ import annotations

import argparse
import shutil
from types import SimpleNamespace

import numpy as np

from . import common
from .common import CENTRE_S, CLIP_S, MODELS, SR, say

OUT = common.ROOT / "animate"
ANIM = common.RESULTS / "animations"
GAINS = np.arange(-10.0, 20.5, 1.0)
SHIFTS = np.round(np.arange(-3.0, 3.001, 0.1), 2)
STRETCH_S, STRETCH_DB = 10.0, 20.0


def tag(msg):
    say("animate", msg)


# =============================================================================== compute (server)

def example_event() -> str:
    f = common.ROOT / "norm" / "example.npz"
    if f.exists():
        return str(np.load(f)["event_id"])
    from .norm import pick_example
    return pick_example(common.load_table("norm_freeze"))


def frame_scores(ad, audio: np.ndarray, box, ref: np.ndarray | None = None, fz: set = frozenset(), batch: int = 8):
    """Event scores (mean raw class probability over the box) and smoothed class traces of a frame model."""
    import torch
    from ..phase1 import core as p1core
    from . import adapters
    from .norm import frame_probs
    sc, tr = [], []
    for i in range(0, len(audio), batch):
        x = torch.from_numpy(np.asarray(audio[i:i + batch], np.float32))
        r = None if ref is None else torch.from_numpy(np.asarray(ref, np.float32)[None])
        P = frame_probs(ad, x, r, set(fz)).float().cpu().numpy()
        f0, f1 = adapters.frame_span(box, P.shape[1])
        sc += list(P[:, f0:f1, box.ci].mean(1))
        tr += [p1core.smooth(p)[:, box.ci] for p in P]
    return np.array(sc, np.float32), np.stack(tr).astype(np.float16)


def yolo_scores(ad, audio: np.ndarray, box) -> np.ndarray:
    return np.concatenate([np.atleast_1d(ad.score(np.asarray(audio[i:i + 1], np.float32), box))
                           for i in range(len(audio))]).astype(np.float32)


def load_models(a) -> dict:
    from . import adapters
    from .norm import check_front
    ads = {}
    for m in MODELS:
        ads[m] = adapters.load(m, a.device, a.test)
        if m != "yolo":
            check_front(ads[m])
    return ads


def thresholds() -> dict:
    from .stimuli import model_thresholds
    return {m: np.array(model_thresholds(m), np.float32) for m in MODELS}


def compute_level(a, ads) -> None:
    from . import context, events
    from .norm import FREEZES
    eid = example_event()
    r = next(e for e in events.load().itertuples() if str(e.event_id) == eid)
    c = events.clip(r, "orig")
    x, box = c["audio"], c["box"]
    audio = np.stack([x * context.envelope(box, len(x), g) for g in GAINS]).astype(np.float32)
    out = dict(event_id=eid, cls=r.cls, t0=box.t0, t1=box.t1, f0=box.f0, f1=box.f1, gains=GAINS,
               spec=np.stack([common.power_db(v) for v in audio]).astype(np.float16))
    for m in ("whalevad", "nave"):
        out[f"score_{m}"], out[f"trace_{m}"] = frame_scores(ads[m], audio, box)
    out["score_nave_frozen"], out["trace_nave_frozen"] = frame_scores(ads["nave"], audio, box, ref=x,
                                                                      fz=FREEZES["nave"]["input+global"])
    out["score_yolo"] = yolo_scores(ads["yolo"], audio, box)
    for m, t in thresholds().items():
        out[f"thr_{m}"] = t[box.ci]
    common.ensure(OUT)
    np.savez_compressed(OUT / "level.npz", **out)
    tag(f"level: event {eid} ({r.cls}), {len(GAINS)} levels; NAVE score {out['score_nave'][0]:.2f} at -10 dB, "
        f"{out['score_nave'][-1]:.2f} at +20 dB, frozen {out['score_nave_frozen'][-1]:.2f}")


def compute_slide(a, ads) -> None:
    from . import events
    from .level import stretch_env
    eid = example_event()
    r = next(e for e in events.load().itertuples() if str(e.event_id) == eid)
    c = events.clip(r, "orig")
    x, box = c["audio"], c["box"]
    starts = [s for s in np.arange(0.0, CLIP_S - STRETCH_S + 0.01, 1.0)
              if s + STRETCH_S < box.t0 - 0.5 or s > box.t1 + 0.5]
    before = sorted([s for s in starts if s < box.t0], key=lambda s: s)
    after = sorted([s for s in starts if s > box.t1], key=lambda s: -s)
    order = np.array(before + after)
    audio = np.stack([x] + [x * stretch_env(len(x), s, s + STRETCH_S, STRETCH_DB) for s in order]).astype(np.float32)
    out = dict(event_id=eid, cls=r.cls, t0=box.t0, t1=box.t1, f0=box.f0, f1=box.f1, starts=order,
               n_before=len(before), spec=np.stack([common.power_db(v) for v in audio]).astype(np.float16))
    for m in ("whalevad", "nave"):
        out[f"score_{m}"], out[f"trace_{m}"] = frame_scores(ads[m], audio, box)
    out["score_yolo"] = yolo_scores(ads["yolo"], audio, box)
    for m, t in thresholds().items():
        out[f"thr_{m}"] = t[box.ci]
    np.savez_compressed(OUT / "slide.npz", **out)
    tag(f"slide: {len(order)} positions ({len(before)} before the event)")


def pick_zcall(allowed) -> int:
    R = common.load_table("stimuli_results")
    g = R[(R.model == "nave") & (R.cls == "bmabz") & R.call_id.isin(set(allowed))]
    det = g.pivot_table(index="call_id", columns=["variant", "offset"], values="detected", aggfunc="first")
    ok = det[(det[("paste", 0.0)] == True) & (det[("shift", -2.0)] == False)            # noqa: E712
             & (det[("shift", 2.0)] == False)].index                                     # noqa: E712
    snr = g.drop_duplicates("call_id").set_index("call_id").orig_snr_db
    fine = g.drop_duplicates("call_id").set_index("call_id").fine
    cand = [c for c in ok if fine.get(c) == "bma"] or list(ok) or list(snr.index)
    if not cand:
        raise SystemExit("animate pitch: no BMABZ probe call in the stimuli results")
    return int(snr.loc[cand].idxmax())


def compute_pitch(a, ads) -> None:
    from ..phase1 import probes as p1
    from . import stimuli
    from .adapters import Box
    calls, bgs = stimuli.calls_and_backgrounds(SimpleNamespace(calls_per_class=a.calls_per_class, seed=0, test=a.test))
    cid = pick_zcall(calls.label_id)
    call = calls[calls.label_id == cid].iloc[0]
    R = common.load_table("stimuli_results")
    bg_id = int(R[(R.call_id == cid)].bg_id.iloc[0])
    b = bgs[bgs.bg_id == bg_id].iloc[0]
    lo, hi = float(call.low_frequency), float(call.high_frequency)
    dur = float(call.end_s - call.start_s)
    bg = p1.read(b.split, b.dataset, b.filename, float(b.t0), CLIP_S)
    seg = p1.read("validation", call.dataset, call.filename, call.start_s - stimuli.PAD_S, dur + 2 * stimuli.PAD_S)
    cut = p1.bandpass(seg, lo, hi) * p1.taper(len(seg), int(stimuli.RAMP_S * SR))
    n_pad = int(stimuli.PAD_S * SR)
    core = cut[n_pad:len(cut) - n_pad]
    n_noise = p1.band_noise(p1.read("validation", call.dataset, call.filename, call.start_s - 20, 15), lo, hi)
    bp_core = p1.band_power(core, lo, hi)
    p_call = max(bp_core - n_noise, 1e-30)
    gain = np.sqrt(p1.snr_to_call_ratio(call.snr_db) * p1.band_noise(bg, lo, hi) / p_call)
    power = gain ** 2 * float(np.mean(core ** 2)) * min(max(p_call / max(bp_core, 1e-30), 0.0), 1.0)
    pitch = stimuli.call_pitch(core, "bmabz", lo, hi)
    at = int(round((CENTRE_S - dur / 2 - stimuli.PAD_S) * SR))

    def put(sig):
        x = bg.copy()
        e = min(at + len(sig), len(x))
        x[at:e] += sig[:e - at]
        return x

    calls_a = np.stack([put(gain * (p1.ssb_shift(cut, o) if o else cut)) for o in SHIFTS]).astype(np.float32)
    tones_a = np.stack([put(stimuli.tone(len(cut), n_pad, pitch + o, power)) for o in SHIFTS]).astype(np.float32)
    box = Box(CENTRE_S - dur / 2, CENTRE_S + dur / 2, lo, hi, "bmabz")
    n = 1 << 16
    spec = np.abs(np.fft.rfft(core * np.hanning(len(core)), n=n)) ** 2
    fr = np.fft.rfftfreq(n, 1 / SR)
    keep = (fr >= 15) & (fr <= 35)
    out = dict(call_id=cid, site=call.dataset, fine=call.fine, pitch=pitch, shifts=SHIFTS, t0=box.t0, t1=box.t1,
               spec_hz=fr[keep].astype(np.float32), spec_power=(spec[keep] / spec[keep].max()).astype(np.float32),
               spec_clip=common.power_db(calls_a[len(SHIFTS) // 2]).astype(np.float16))
    for kind, audio in (("call", calls_a), ("tone", tones_a)):
        for m in ("whalevad", "nave"):
            _, tr = frame_scores(ads[m], audio, box)
            f0, f1 = int(box.t0 / common.FRAME_HOP_S), int(box.t1 / common.FRAME_HOP_S) + 1
            out[f"peak_{m}_{kind}"] = tr[:, f0:f1].astype(np.float32).max(1)
        out[f"peak_yolo_{kind}"] = yolo_scores(ads["yolo"], audio, box)
    for m, t in thresholds().items():
        out[f"thr_{m}"] = t[0]
    np.savez_compressed(OUT / "pitch.npz", **out)
    tag(f"pitch: call {cid} ({call.fine}, {call.dataset}), pitch {pitch:.2f} Hz; NAVE peak at 0 Hz "
        f"{out['peak_nave_call'][len(SHIFTS) // 2]:.2f}")


def compute(a) -> None:
    ads = load_models(a)
    common.ensure(OUT)
    for name, fn in (("level", compute_level), ("slide", compute_slide), ("pitch", compute_pitch)):
        if a.only and name not in a.only:
            continue
        fn(a, ads)


# =============================================================================== render (anywhere)

def _style():
    from . import slides
    import matplotlib.pyplot as plt
    assert slides.OUT                # importing slides sets the slide style
    return plt


def save_anim(fig, update, n: int, name: str, fps: float, hold: int = 6) -> None:
    """Save as mp4 (ffmpeg) and gif; the last frame is held for `hold` extra frames."""
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    frames = list(range(n)) + [n - 1] * hold
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    common.ensure(ANIM)
    if shutil.which("ffmpeg"):
        anim.save(ANIM / f"{name}.mp4", writer=FFMpegWriter(fps=fps, bitrate=4000), dpi=150)
    anim.save(ANIM / f"{name}.gif", writer=PillowWriter(fps=fps), dpi=80)
    say("animate", f"{name}: {n} frames -> {ANIM}")


def render_training() -> None:
    P, T, Wt = common.load_table("epochs_probes"), common.load_table("atlas_paths"), common.load_table("nave_weights")
    if P is None or T is None or Wt is None:
        return
    plt = _style()
    from matplotlib.gridspec import GridSpec
    from .slides import DARK_ORANGE, INK, MID, ORANGE, PALE, TEAL
    wf = common.TABLES / "train_zcall_window.parquet"
    Wn = __import__("pandas").read_parquet(wf) if wf.exists() else None
    dev_hz = float(Wn.dev_hz.iloc[0]) if Wn is not None else 26.0
    s = P[(P.probe == "shift") & (P.cls == "bmabz")]
    curve = s.groupby(["variant", "epoch", "value"]).detected.mean()
    found = P[(P.probe == "base")].groupby(["variant", "epoch"]).detected.mean()
    seed = 666 if 666 in set(Wt[Wt.source == "base"].seed) else int(Wt[Wt.source == "base"].seed.min())
    w = Wt[(Wt.source == "base") & (Wt.seed == seed)]
    parts = [("attn_gain", "attention"), ("ffn1_in", "feed-forward"), ("conv_dw", "convolution")]
    W0 = {(blk, col): float(w[(w.block == blk) & (w.epoch == w.epoch.min())][col].iloc[0])
          for blk in sorted(w.block.unique()) for col, _ in parts}
    all_ep = sorted(T.epoch.unique())
    epochs = [e for e in all_ep if e <= 12 or e % 4 == 0 or e == all_ep[-1]]
    fig = plt.figure(figsize=(15, 6.0))
    gs = GridSpec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.28, figure=fig, top=0.82, bottom=0.2)
    ax, bx, cx = (fig.add_subplot(gs[k]) for k in range(3))
    title = fig.suptitle("", x=0.02, ha="left", fontsize=20, fontweight="bold", y=0.97)
    xr = (T.pc1.min() - 0.05 * np.ptp(T.pc1), T.pc1.max() + 0.05 * np.ptp(T.pc1))
    yr = (T.pc2.min() - 0.08 * np.ptp(T.pc2), T.pc2.max() + 0.08 * np.ptp(T.pc2))
    blocks = sorted(w.block.unique())

    def update(k):
        e = epochs[k]
        title.set_text(f"NAVE learning, epoch {e} of {epochs[-1]}")
        ax.clear()
        for v, col, lab in (("base", ORANGE, "as trained"), ("aug", MID, "with pitch shifts")):
            if (v, e) in curve.index.droplevel(2):
                c = curve.loc[(v, e)]
                ax.fill_between(dev_hz + c.index, 0, c.values, color=col, alpha=0.18 if v == "base" else 0.08)
                ax.plot(dev_hz + c.index, c.values, color=col, lw=3, label=lab)
        ax.axvspan(25.3, 25.5, color="#BFE0EC", zorder=0)
        ax.text(25.25, 1.0, "2019/20\ncalls", color=TEAL, fontsize=11, ha="right", va="top", fontweight="bold")
        ax.set_xlim(dev_hz - 3, dev_hz + 3)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("pitch of a Z-call (Hz)")
        ax.set_ylabel("found")
        ax.set_title("Where NAVE listens", loc="left")
        ax.legend(loc="upper right", fontsize=11)
        bx.clear()
        for (v, sd), g in T.groupby(["variant", "seed"]):
            g = g[g.epoch <= e].sort_values("epoch")
            col = ORANGE if v == "base" else MID
            bx.plot(g.pc1, g.pc2, color=col, lw=1.8, alpha=0.55)
            bx.scatter(g.pc1.iloc[-1:], g.pc2.iloc[-1:], s=70, color=DARK_ORANGE if v == "base" else INK, zorder=3)
        bx.set_xlim(*xr)
        bx.set_ylim(*yr)
        bx.set_xticks([])
        bx.set_yticks([])
        bx.set_xlabel("finds more calls  ->")
        bx.set_ylabel("wider pitch window  ->")
        bx.set_title("10 training runs", loc="left")
        fb = found.get(("base", e), np.nan)
        bx.text(0.02, 0.04, f"probe calls found: {fb:.0%}", transform=bx.transAxes, fontsize=13,
                color=DARK_ORANGE, fontweight="bold")
        cx.clear()
        cur = w[w.epoch == e]
        for i, blk in enumerate(blocks):
            for j, (col, lab) in enumerate(parts):
                v = float(cur[cur.block == blk][col].iloc[0]) / max(W0[(blk, col)], 1e-12) if len(cur) else np.nan
                colour = [ORANGE, "#C62828", TEAL][j]
                cx.barh(i * 4 + j, max(v, 1e-3), color=colour if v > 1e-3 else PALE, height=0.8)
                if v <= 1e-3:
                    cx.text(1.3e-3, i * 4 + j, "off", va="center", fontsize=10, color="#C62828", fontweight="bold")
        cx.set_xscale("log")
        cx.set_xlim(1e-3, 2)
        cx.set_yticks([i * 4 + 1 for i in range(len(blocks))], [f"block {b}" for b in blocks])
        cx.invert_yaxis()
        cx.set_xlabel("weights, relative to epoch 1")
        cx.set_title("Which parts stay on", loc="left")
        from matplotlib.patches import Patch
        cx.legend([Patch(color=c) for c in (ORANGE, "#C62828", TEAL)], [p[1] for p in parts], fontsize=11,
                  loc="upper left", bbox_to_anchor=(-0.05, -0.2), ncol=3, handlelength=1, columnspacing=0.8)
        cx.grid(axis="y", visible=False)

    save_anim(fig, update, len(epochs), "training", fps=4, hold=8)
    plt.close(fig)


def score_panel(ax, names_scores: list, thr: dict, title: str):
    from .slides import GREY, INK
    ax.clear()
    for i, (lab, m, v, col) in enumerate(names_scores):
        y = len(names_scores) - 1 - i
        ax.barh(y, v, color=col, height=0.6)
        t = thr.get(m)
        if t is not None:
            ax.plot([t, t], [y - 0.38, y + 0.38], color=INK, lw=2)
        found = t is not None and v >= t
        ax.text(1.02, y, "found" if found else "missed", va="center", fontsize=13, fontweight="bold",
                color=INK if found else "#C62828", transform=ax.get_yaxis_transform())
        ax.text(-0.02, y, lab, va="center", ha="right", fontsize=13, fontweight="bold", color=col,
                transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(names_scores) - 0.4)
    ax.set_yticks([])
    ax.set_xlabel("score (black tick: threshold)", color=GREY)
    ax.set_title(title, loc="left")


def render_level() -> None:
    f = OUT / "level.npz"
    if not f.exists():
        return
    plt = _style()
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle
    from .slides import DARK_ORANGE, ORANGE, TEAL
    z = np.load(f)
    t0, t1 = float(z["t0"]), float(z["t1"])
    lo_t, hi_t = max(0, t0 - 12), min(60, t1 + 12)
    spec = z["spec"].astype(np.float32)
    vmin, vmax = np.percentile(spec[GAINS.tolist().index(0.0)], [35, 99.5])
    thr = {m: float(z[f"thr_{m}"]) for m in MODELS}
    fig = plt.figure(figsize=(14, 6.4))
    gs = GridSpec(2, 2, width_ratios=[1.5, 1], height_ratios=[1, 0.8], hspace=0.3, wspace=0.35, figure=fig, top=0.86)
    ax, tx, sx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    title = fig.suptitle("", x=0.02, ha="left", fontsize=20, fontweight="bold", y=0.99)
    hop = common.FRAME_HOP_S

    def update(k):
        g = float(z["gains"][k])
        title.set_text(f"Surroundings {g:+.0f} dB, the fin whale pulse itself unchanged")
        ax.clear()
        ax.imshow(spec[k], origin="lower", aspect="auto", cmap="Greys", vmin=vmin, vmax=vmax, extent=[0, 60, 0, 125])
        ax.add_patch(Rectangle((t0 - 0.3, 12), t1 - t0 + 0.6, 30, fill=False, ec=ORANGE, lw=2.5))
        ax.axvspan(t0 - 1, t1 + 1, color=TEAL, alpha=0.08)
        ax.set_xlim(lo_t, hi_t)
        ax.set_ylim(0, 80)
        ax.grid(False)
        ax.set_ylabel("Hz")
        ax.set_xticks([])
        ax.text(t1 + 0.6, 45, "fin whale pulse", color=ORANGE, fontsize=12, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        tx.clear()
        y = z["trace_nave"][k].astype(np.float32)
        yf = z["trace_nave_frozen"][k].astype(np.float32)
        t = np.arange(len(y)) * hop
        tx.fill_between(t, 0, y, color=ORANGE, alpha=0.25, lw=0)
        tx.plot(t, y, color=ORANGE, lw=2, label="NAVE")
        tx.plot(np.arange(len(yf)) * hop, yf, color=DARK_ORANGE, lw=2, ls=(0, (3, 2)), label="NAVE, 60 s averages frozen")
        tx.axhline(thr["nave"], color="black", lw=1, ls=(0, (2, 2)))
        tx.set_xlim(lo_t, hi_t)
        tx.set_ylim(0, 1.05)
        tx.set_xlabel("s")
        tx.set_ylabel("fin whale score")
        tx.legend(loc="upper left", fontsize=11)
        score_panel(sx, [("YOLO", "yolo", float(z["score_yolo"][k]), common.COLOURS["yolo"]),
                         ("Whale-VAD", "whalevad", float(z["score_whalevad"][k]), common.COLOURS["whalevad"]),
                         ("NAVE", "nave", float(z["score_nave"][k]), common.COLOURS["nave"]),
                         ("NAVE frozen", "nave", float(z["score_nave_frozen"][k]), DARK_ORANGE)], thr,
                    "Fin whale score of the pulse")

    save_anim(fig, update, len(z["gains"]), "context_level", fps=3, hold=6)
    plt.close(fig)


def render_slide() -> None:
    f = OUT / "slide.npz"
    if not f.exists():
        return
    plt = _style()
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle
    from .slides import ORANGE, TEAL
    z = np.load(f)
    t0, t1 = float(z["t0"]), float(z["t1"])
    starts = z["starts"]
    spec = z["spec"].astype(np.float32)
    vmin, vmax = np.percentile(spec[0], [35, 99.5])
    thr = {m: float(z[f"thr_{m}"]) for m in MODELS}
    fig = plt.figure(figsize=(14, 6.4))
    gs = GridSpec(2, 2, width_ratios=[1.6, 1], height_ratios=[1, 0.9], hspace=0.35, wspace=0.35, figure=fig, top=0.86)
    ax, hx, sx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    title = fig.suptitle("", x=0.02, ha="left", fontsize=20, fontweight="bold", y=0.99)
    gap = np.where(starts < t0, t0 - (starts + STRETCH_S), starts - t1)

    def update(k):
        s = float(starts[k])
        title.set_text(f"A loud stretch {gap[k]:.0f} s from the pulse")
        ax.clear()
        ax.imshow(spec[k + 1], origin="lower", aspect="auto", cmap="Greys", vmin=vmin, vmax=vmax, extent=[0, 60, 0, 125])
        ax.add_patch(Rectangle((s, 1), STRETCH_S, 78, fill=False, ec=TEAL, lw=2.5))
        ax.text(s + STRETCH_S / 2, 72, "+20 dB", color=TEAL, ha="center", fontsize=13, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
        ax.add_patch(Rectangle((t0 - 0.3, 12), t1 - t0 + 0.6, 30, fill=False, ec=ORANGE, lw=2.5))
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 80)
        ax.grid(False)
        ax.set_ylabel("Hz")
        ax.set_xlabel("s (NAVE sees all 60 s at once, Whale-VAD 30 s at a time)")
        hx.clear()
        idx = np.arange(k + 1)
        for m in ("whalevad", "nave"):
            base = float(z[f"score_{m}"][0])
            ret = z[f"score_{m}"][1:][idx] / max(base, 1e-6)
            hx.plot(gap[idx], ret, color=common.COLOURS[m], lw=0, marker="o", ms=6, label=common.MODEL_NAMES[m])
        hx.set_xlim(max(gap) + 1, -1)
        hx.set_ylim(0, 1.15)
        hx.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        hx.set_xlabel("gap to the pulse (s)")
        hx.set_ylabel("score kept")
        hx.legend(loc="lower left", fontsize=11)
        score_panel(sx, [("YOLO", "yolo", float(z["score_yolo"][k + 1]), common.COLOURS["yolo"]),
                         ("Whale-VAD", "whalevad", float(z["score_whalevad"][k + 1]), common.COLOURS["whalevad"]),
                         ("NAVE", "nave", float(z["score_nave"][k + 1]), common.COLOURS["nave"])], thr,
                    "Fin whale score of the pulse")

    save_anim(fig, update, int(z["n_before"]), "context_slide", fps=3, hold=6)
    plt.close(fig)


def render_pitch() -> None:
    f = OUT / "pitch.npz"
    if not f.exists():
        return
    plt = _style()
    from matplotlib.gridspec import GridSpec
    from .slides import DARK_ORANGE, GREY, ORANGE, TEAL
    z = np.load(f)
    sh, pitch = z["shifts"], float(z["pitch"])
    hz, pw = z["spec_hz"], z["spec_power"]
    zf = common.TABLES / "train_zcall_pitch.parquet"
    Z = __import__("pandas").read_parquet(zf) if zf.exists() else None
    thr = float(z["thr_nave"])
    fig = plt.figure(figsize=(14, 6.2))
    gs = GridSpec(2, 2, height_ratios=[1, 0.45], width_ratios=[1.35, 1], hspace=0.08, wspace=0.25, figure=fig, top=0.86)
    ax, hx, sx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    title = fig.suptitle("", x=0.02, ha="left", fontsize=20, fontweight="bold", y=0.99)
    xl = (pitch - 3.3, pitch + 3.3)

    def update(k):
        o = float(sh[k])
        title.set_text(f"The same Z-call (A unit), {o:+.1f} Hz: {pitch + o:.1f} Hz")
        ax.clear()
        ax.fill_between(hz + o, 0, pw, color=ORANGE, alpha=0.35, lw=0)
        ax.plot(hz + o, pw, color=ORANGE, lw=2)
        ax.axvspan(25.3, 25.5, color="#BFE0EC", zorder=0)
        ax.text(25.25, 0.95, "2019/20\ncalls", color=TEAL, fontsize=12, ha="right", va="top", fontweight="bold")
        ax.set_xlim(*xl)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([])
        ax.tick_params(labelbottom=False)
        ax.set_title("Pitch of the call (spectrum)", loc="left")
        found = float(z["peak_nave_call"][k]) >= thr
        ax.text(0.98, 0.9, "NAVE finds it" if found else "NAVE misses it", transform=ax.transAxes, ha="right",
                fontsize=18, fontweight="bold", color=DARK_ORANGE if found else GREY)
        hx.clear()
        if Z is not None:
            hx.hist(Z[Z.split == "train"].hz, bins=np.arange(xl[0], xl[1], 0.1), color=GREY, lw=0)
        hx.axvline(pitch + o, color=ORANGE, lw=2.5)
        hx.set_xlim(*xl)
        hx.set_yticks([])
        hx.set_xlabel("Hz")
        hx.set_ylabel("training\ncalls", fontsize=12)
        sx.clear()
        for kind, col, lab in (("call", ORANGE, "the Z-call"), ("tone", DARK_ORANGE, "a pure tone at that pitch")):
            y = z[f"peak_nave_{kind}"]
            sx.plot(sh[:k + 1], y[:k + 1], color=col, lw=2.5, ls="-" if kind == "call" else (0, (3, 2)), label=lab)
            sx.scatter(sh[k], y[k], s=80, color=col, zorder=3)
        sx.axhline(thr, color="black", lw=1, ls=(0, (2, 2)))
        sx.text(-2.95, thr + 0.02, "threshold", fontsize=11)
        sx.set_xlim(sh[0] - 0.1, sh[-1] + 0.1)
        sx.set_ylim(0, 1.05)
        sx.set_xlabel("shift (Hz)")
        sx.set_ylabel("NAVE score")
        sx.set_title("NAVE's score", loc="left")
        sx.legend(loc="upper right", fontsize=11)

    save_anim(fig, update, len(sh), "pitch_sweep", fps=6, hold=10)
    plt.close(fig)


def render_neurons() -> None:
    """Playhead over the W46 figure: the neurons light up as the recording plays (illustration of slide 16)."""
    _style()
    from .slides import neurons_figure
    got = neurons_figure()
    if got is None:
        return
    fig, cols = got
    lines = [ax.axvline(0, color="#111111", lw=2.0, alpha=0.85) for axs in cols for ax in axs]
    n = 120

    def update(i):
        t = 60 * i / (n - 1)
        for ln in lines:
            ln.set_xdata([t, t])
        return lines
    save_anim(fig, update, n, "neurons_playhead", fps=10, hold=10)


def render_depth() -> None:
    """NAVE's dev items moving through the layers (W52 projections, aligned), with the call-type separation."""
    f = common.ROOT / "lecture" / "depth.npz"
    tf = common.TABLES / "lecture_depth.parquet"
    if not f.exists() or not tf.exists():
        return
    import pandas as pd
    plt = _style()
    from .common import CLASSES
    from .slides import CLASS_COL, CLASS_SHORT, DEPTH_NAMES, GREY, INK, PALE
    z = np.load(f, allow_pickle=True)
    T = pd.read_parquet(tf)
    models = [m for m in ("nave", "whalevad", "yolo") if f"{m}|xy" in z.files]
    fig, axs = plt.subplots(1, len(models), figsize=(6.2 * len(models), 6.4), squeeze=False)
    steps, hold = 24, 14
    plan = {}
    for m in models:
        XY, ds = z[f"{m}|xy"], [str(d) for d in z[f"{m}|depths"]]
        seq = []
        for j in range(len(ds)):
            seq += [(j, 0.0)] * hold
            if j < len(ds) - 1:
                seq += [(j, (k + 1) / steps) for k in range(steps)]
        plan[m] = seq
    n = max(len(v) for v in plan.values())
    arts = {}
    for ax, m in zip(axs[0], models):
        XY, cls = z[f"{m}|xy"], z[f"{m}|cls"].astype(str)
        lim = np.percentile(np.abs(XY), 99.5) * 1.05
        order = np.r_[np.nonzero(cls == "background")[0], np.nonzero(cls != "background")[0]]
        cols = np.array([CLASS_COL.get(c, PALE) for c in cls])[order]
        sc = ax.scatter(XY[0][order, 0], XY[0][order, 1], s=6, c=cols, alpha=0.55, lw=0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        title = ax.set_title("", fontsize=17, loc="left", color=common.COLOURS[m])
        txt = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=13, color=GREY)
        arts[m] = (sc, title, txt, XY, order, [str(d) for d in z[f"{m}|depths"]],
                   T[T.model == m].set_index("depth").silhouette)
    for c in CLASSES:
        axs[0, -1].scatter([], [], color=CLASS_COL[c], s=40, label=CLASS_SHORT[c])
    axs[0, -1].scatter([], [], color=PALE, s=40, label="no call")
    axs[0, -1].legend(loc="upper right", fontsize=12)
    fig.suptitle("Dev calls moving through the layers (UMAP, aligned)", fontsize=18, color=INK, x=0.02, ha="left")

    def update(i):
        out = []
        for m, (sc, title, txt, XY, order, ds, sil) in arts.items():
            j, a = plan[m][min(i, len(plan[m]) - 1)]
            a = a * a * (3 - 2 * a)
            P = XY[j] if a == 0 else (1 - a) * XY[j] + a * XY[j + 1]
            sc.set_offsets(P[order])
            k = j if a < 0.5 else j + 1
            title.set_text(f"{common.MODEL_NAMES[m]}: {DEPTH_NAMES.get(ds[k], ds[k])}")
            s0 = float(sil.loc[ds[j]])
            s1 = float(sil.loc[ds[min(j + 1, len(ds) - 1)]])
            txt.set_text(f"call types apart: {(1 - a) * s0 + a * s1:.2f}")
            out += [sc, title, txt]
        return out
    save_anim(fig, update, n, "depth_morph", fps=20, hold=20)


RENDER = {"training": render_training, "level": render_level, "slide": render_slide, "pitch": render_pitch,
          "neurons": render_neurons, "depth": render_depth}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["compute", "render", "all"])
    p.add_argument("--only", nargs="+", choices=list(RENDER))
    p.add_argument("--calls-per-class", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    if a.step in ("compute", "all"):
        compute(a)
    if a.step in ("render", "all"):
        for k, fn in RENDER.items():
            if not a.only or k in a.only:
                fn()


if __name__ == "__main__":
    main()
