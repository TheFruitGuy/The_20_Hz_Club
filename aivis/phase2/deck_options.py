"""Option figures for the final slide deck: a second, more visual version of seven slides, drawn from the saved data.

    python -m aivis.phase2.deck_options             all of them
    python -m aivis.phase2.deck_options <name>      one of: minute, calltypes, models, fail, pitch, loudness, cue,
                                                    retrain, summary, threshold_rule, and for deck v3 (the example
                                                    window EXAMPLE) example_task, example_video, example_video_gs,
                                                    example_chorus, models_v3

Needs the Phase I tables labels_wide_loso, label_outcomes_loso, event_outcomes_loso, probe_results and
zcall_peak_by_year, outputs/phase2/lecture (hero.npz, saliency.npz) and the tables cue_retrained and
cue_retrained_trans. minute and calltypes also need two dev recordings (see MINUTE and FIN) and are skipped
without them.
No model code is imported, so this runs without torch.

Files go to results/phase2/slides/deck_opt_*.png (AIVIS_DECK_OUT names another folder). Every figure is drawn at
the size it has on the 1920 x 1080 slide, 144 px per inch, so a font size in points is its size on a 13.33 inch
slide; the smallest text is 13 pt, which is the 26 px of the deck's captions. Colours: the deck's blue, orange, grey and ink, with tints of them.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from matplotlib import patheffects as pe   # noqa: E402
from matplotlib.patches import Rectangle   # noqa: E402

REPO = Path(__file__).resolve().parents[2]
P1 = REPO / "outputs" / "phase1" / "tables"
P2 = REPO / "outputs" / "phase2"
OUT = Path(os.environ.get("AIVIS_DECK_OUT") or REPO / "results" / "phase2" / "slides")
BLUE, ORANGE, GREY, INK = "#026E97", "#E8702A", "#5B6770", "#1F2327"
L_BLUE, L_ORANGE, L_GREY, TINT, RULE = "#8FBFD3", "#F4B58E", "#C3CDD4", "#E8F2F6", "#C9D0D5"
MODELS = ("yolo", "whalevad", "nave")
MODEL_COL = {"yolo": GREY, "whalevad": BLUE, "nave": ORANGE}
MODEL_NAME = {"yolo": "YOLO", "whalevad": "Whale-VAD", "nave": "NAVE"}
CLS = ("bmabz", "d", "bp")
CLS_COL = {"bmabz": BLUE, "d": ORANGE, "bp": GREY}
PX = 144.0          # pixels per inch on the slide
S, M, L = 13, 15, 20  # 26, 30 and 40 px on the slide, the scale of the deck's captions
MINUTE = ("casey2017", "2017-05-21T00-00-00_000.wav", 236.0)   # a Z-call, four blue whale D-calls, a clear chorus
CHECK = None        # a function(fig, name) called before a figure is closed, for layout checks

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": S, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
                     "axes.edgecolor": RULE, "axes.labelcolor": GREY, "axes.labelsize": S, "xtick.color": GREY,
                     "ytick.color": GREY, "xtick.labelsize": S, "ytick.labelsize": S, "text.color": INK,
                     "axes.titlesize": M, "axes.titleweight": "regular", "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": S, "figure.dpi": 100,
                     "savefig.bbox": None})


def canvas(w: float, h: float):
    """A figure of w x h slide pixels."""
    return plt.figure(figsize=(w / PX, h / PX))


def box(fig, x: float, y: float, w: float, h: float):
    """Axes at a pixel box, origin top left."""
    W, H = fig.get_size_inches() * PX
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def put(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"deck_opt_{name}.png", dpi=2 * PX, facecolor="white", bbox_inches=None)
    if CHECK is not None:
        CHECK(fig, name)
    plt.close(fig)
    print("deck_options", name)


def halo(lw: float = 4.0):
    return [pe.withStroke(linewidth=lw, foreground="white")]


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------------------- the example minute

def minute_spec(pad: float = 1.0):
    """Spectrogram of the example minute on the deck's shared grid (1.024 s window, 0.1 s hop), or None without the audio."""
    import soundfile as sf
    from scipy.signal import stft

    from .. import paths
    site, fn, t0 = MINUTE
    f = paths.audio_dir("validation") / site / fn
    if not f.exists():
        return None
    sr = sf.info(str(f)).samplerate
    x, _ = sf.read(str(f), start=int((t0 - pad) * sr), frames=int((60 + 2 * pad) * sr), dtype="float64")
    x = x - x.mean()
    fr, tt, Z = stft(x, sr, nperseg=256, noverlap=256 - 25, boundary=None, padded=False)
    tt = tt - pad
    k = (tt >= 0) & (tt <= 60)
    return fr, tt[k], 10 * np.log10(np.abs(Z[:, k]) ** 2 + 1e-20)


def minute_tables():
    """Labels (with each model's outcome) and events of the three models in the example minute, times from its start."""
    site, fn, t0 = MINUTE
    lab = pd.read_parquet(P1 / "labels_wide_loso.parquet")
    ev = pd.read_parquet(P1 / "event_outcomes_loso.parquet")
    lab = lab[(lab.dataset == site) & (lab.filename == fn) & (lab.end_s > t0) & (lab.start_s < t0 + 60)].copy()
    ev = ev[(ev.dataset == site) & (ev.filename == fn) & (ev.end_s > t0) & (ev.start_s < t0 + 60)].copy()
    for d in (lab, ev):
        d["a"], d["b"] = (d.start_s - t0).clip(lower=0), (d.end_s - t0).clip(upper=60)
    return lab.sort_values("a"), ev.sort_values("a")


def show_spec(ax, fr, tt, P, f0: float = 0.0, f1: float = 100.0, pct=(35, 99.6), lim=None):
    m = (fr >= f0) & (fr <= f1)
    lo, hi = lim if lim is not None else np.percentile(P[m], pct)
    ax.imshow(P[m], origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi,
              extent=[tt[0], tt[-1], fr[m][0], fr[m][-1]], interpolation="bilinear")
    ax.set_xlim(tt[0], tt[-1])
    ax.set_ylim(f0, f1)
    return lo, hi


def minute() -> None:
    """The example minute as input and output: the spectrogram with the experts' boxes, and below it what each model
    reports. Filled bars are detections that count as a hit, pale bars are second detections of a call or
    false alarms; a filled dot is a labelled call the model found, an open dot one it did not."""
    sp = minute_spec()
    if sp is None:
        return
    fr, tt, P = sp
    lab, ev = minute_tables()
    fig = canvas(1040, 558)
    x0, w = 84, 950
    ax = box(fig, x0, 8, w, 230)
    show_spec(ax, fr, tt, P)
    for r in lab.itertuples():
        ax.add_patch(Rectangle((r.a, r.low_frequency), r.b - r.a, min(r.high_frequency, 99) - r.low_frequency, fill=False,
                               ec=CLS_COL[r.cls], lw=1.5, path_effects=halo(3.0), zorder=4))
    ax.set_xticks([])
    ax.set_yticks([26, 50, 80], ["26 Hz", "50", "80"])
    ax.tick_params(length=4, color=RULE)
    for j, m in enumerate(MODELS):
        ax = box(fig, x0, 254 + j * 88, w, 76)
        ax.set_facecolor("#F7F8F9")
        for r in lab.itertuples():
            ax.axvspan(r.a, r.b, color=CLS_COL[r.cls], alpha=0.10, lw=0)
            found = getattr(r, f"out_{m}") == "hit"
            ax.scatter([0.5 * (r.a + r.b)], [0.80], s=120, marker="o", facecolor=CLS_COL[r.cls] if found else "white",
                       edgecolor=CLS_COL[r.cls], lw=2.4, zorder=6)
        for e in ev[ev.model == m].itertuples():
            hit = e.outcome == "tp"
            y, h = (0.30, 0.28) if hit else (0.05, 0.19)
            ax.add_patch(Rectangle((e.a, y), e.b - e.a, h, facecolor=CLS_COL[e.cls] if hit else "white",
                                   edgecolor=CLS_COL[e.cls], lw=1.8, alpha=1.0 if hit else 0.9, zorder=4))
        ax.set_xlim(tt[0], tt[-1])
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        if j == 2:
            ax.set_xticks([0, 10, 20, 30, 40, 50, 59.4], ["0", "10", "20", "30", "40", "50", "60 s"])
            ax.tick_params(length=0, pad=8)
            ax.get_xticklabels()[-1].set_ha("right")
        else:
            ax.set_xticks([])
    put(fig, "minute")


# ------------------------------------------------------------------------------- the three call types

FIN = ("kerguelen2014", "2014-03-25T01-00-00_000.wav")
# (name, class, site, file, start in s, length in s, low Hz, high Hz, STFT window in samples): one clear labelled
# call of each type; the short calls get the shorter window
CALLS = (("z", "bmabz", *MINUTE[:2], 245.5, 26.0, 8.0, 40.0, 256), ("d", "d", *MINUTE[:2], 239.0, 8.0, 35.0, 95.0, 128),
         ("fin", "bp", *FIN, 80.0, 9.0, 8.0, 45.0, 128))


def clip_spec(site: str, fn: str, t0: float, dur: float, nper: int = 256, pad: float = 1.0):
    import soundfile as sf
    from scipy.signal import stft

    from .. import paths
    f = paths.audio_dir("validation") / site / fn
    if not f.exists():
        return None
    sr = sf.info(str(f)).samplerate
    x, _ = sf.read(str(f), start=int((t0 - pad) * sr), frames=int((dur + 2 * pad) * sr), dtype="float64")
    x = x - x.mean()
    fr, tt, Z = stft(x, sr, nperseg=nper, noverlap=nper - 6, nfft=512, boundary=None, padded=False)
    tt = tt - pad
    k = (tt >= 0) & (tt <= dur)
    return fr, tt[k], 10 * np.log10(np.abs(Z[:, k]) ** 2 + 1e-20)


def calltypes() -> None:
    """One clear labelled example of each call type as a small spectrogram, each in its own time and pitch window,
    framed in the colour of its class: a Z-call (26 s, 8 to 40 Hz), a blue whale D-call (8 s, 35 to 95 Hz) and
    fin whale 20 Hz pulses (9 s, 8 to 45 Hz)."""
    for name, cls, site, fn, t0, dur, f0, f1, nper in CALLS:
        sp = clip_spec(site, fn, t0, dur, nper)
        if sp is None:
            return
        fr, tt, P = sp
        fig = canvas(240, 124)
        ax = box(fig, 4, 4, 232, 116)
        show_spec(ax, fr, tt, P, f0, f1, pct=(40, 99.7))
        bare(ax)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(CLS_COL[cls])
            s.set_linewidth(4.0)
        put(fig, f"call_{name}")


# ------------------------------------------------------------------------------- the three models, input and output

def models(src: str = "hero", tag: str = "") -> None:
    """One strip per model on the same recording (outputs/phase2/lecture/<src>.npz; deck v3 uses the example window): the stretch of sound it takes in at once (30 s or 60 s, to scale)
    and what it gives back, YOLO's boxes with their scores and the score curves of Whale-VAD and NAVE (hero.npz).
    YOLO's 30 s are one of its half-overlapping windows (15 to 45 s), Whale-VAD's its second tile (30 to 60 s).
    The arrow sits at the same place in all three strips: input right-aligned to it, output left-aligned, so the
    lengths can be compared from strip to strip."""
    f = P2 / "lecture" / f"{src}.npz"
    if not f.exists():
        return
    z = np.load(f)
    P = z["spec"].astype(np.float32)
    fr, tt = np.linspace(0, 125, P.shape[0]), np.linspace(0, 60, P.shape[1])
    lim = np.percentile(P[fr <= 100], [35, 99.6])
    cut = tt >= 30
    w30, w60, gap, top, hgt, H = 290, 580, 56, 40, 128, 176
    W = 2 * w60 + gap
    text = {"yolo": ("30 s, image", "boxes (t₀, t₁, f₀, f₁, score)"),
            "whalevad": ("30 s + phase", "p(call type) every 20 ms"),
            "nave": ("60 s + phase, level-normalised", "p(call type) every 20 ms")}
    xa = w60 + gap / 2        # the arrow, the same in every strip
    for m in MODELS:
        fig = canvas(W, H)
        w = w60 if m == "nave" else w30
        sel = np.ones_like(cut) if m == "nave" else cut if m == "whalevad" else (tt >= 15) & (tt <= 45)
        a = box(fig, w60 - w, top, w, hgt)
        show_spec(a, fr, tt[sel], P[:, sel], lim=lim)
        b = box(fig, w60 + gap, top, w, hgt)
        if m == "yolo":
            show_spec(b, fr, tt[sel], P[:, sel], lim=lim)
            b.images[0].set_alpha(0.45)
            B = z["boxes_yolo"]
            B = B[(B[:, 0] > 15.3) & (B[:, 1] < 44.7) & (B[:, 5] >= 0.03)]
            for t0, t1, f0, f1, k, c in B[np.argsort(B[:, 5])]:
                b.add_patch(Rectangle((t0, f0), t1 - t0, min(f1, 98) - f0, fill=False,
                                      ec=CLS_COL[CLS[int(k)]], lw=0.7 + 1.5 * c, alpha=min(1.0, 0.3 + 2.5 * c)))
            t0, t1, f0, f1, k, c = B[np.argmax(B[:, 5])]
            b.text(t1 + 0.6, 0.5 * (f0 + min(f1, 98)), f"{c:.2f}", fontsize=S, color=CLS_COL[CLS[int(k)]],
                   fontweight="bold", va="center", ha="left", path_effects=halo())
        else:
            T = np.asarray(z[f"track_{m}"], np.float32)
            t = np.arange(T.shape[0]) * 60.0 / T.shape[0]
            k = t >= (0 if m == "nave" else 30)
            b.axhline(0, color=RULE, lw=1.2)
            b.axhline(1, color=RULE, lw=1.2, ls=(0, (2, 3)))
            for j in (2, 1, 0):
                b.plot(t[k], T[k, j], color=CLS_COL[CLS[j]], lw=3.0)
            b.set_xlim(t[k][0], 60)
            b.set_ylim(-0.04, 1.1)
        for ax in (a, b):
            bare(ax)
            if ax is a or m == "yolo":
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_color(GREY if m == "yolo" else RULE)
                    s.set_linewidth(3.0 if m == "yolo" else 1.2)
        fig.text(w60 / W, 1 - 26 / H, text[m][0], fontsize=S, color=GREY, va="baseline", ha="right")
        fig.text((w60 + gap) / W, 1 - 26 / H, text[m][1], fontsize=S, color=GREY, va="baseline")
        fig.text((xa + 1) / W, 1 - (top + hgt / 2) / H, "→", fontsize=L, color=GREY, ha="center", va="center")
        put(fig, f"models_{m}{tag}")


# ------------------------------------------------------------------------------- how they fail, as shares

def fail_shares():
    """Per model, the share of labelled calls by outcome and the share of detections by outcome, in per cent."""
    lab = pd.read_parquet(P1 / "label_outcomes_loso.parquet")
    ev = pd.read_parquet(P1 / "event_outcomes_loso.parquet")
    a = lab.groupby("model").outcome.value_counts(normalize=True).unstack(fill_value=0) * 100
    b = ev.groupby("model").outcome.value_counts(normalize=True).unstack(fill_value=0) * 100
    calls = pd.DataFrame({"found": a["hit"], "merged with a neighbour": a["merged"],
                          "almost": a[["missed_almost", "near_miss", "wrong_class", "fragmented"]].sum(1),
                          "no response": a["missed_silent"]})
    dets = pd.DataFrame({"a hit": b["tp"], "the same call again": b["duplicate"],
                         "next to a call": b[["boundary", "near_call", "cross_class"]].sum(1), "noise": b["background"]})
    return calls, dets


def _icon(ax, kind: str, colour: str) -> None:
    """A pictogram in the style of the Phase I sketch: an outlined box is a labelled call (top), a filled bar a
    detection (bottom), dashed where there is none."""
    ax.set_xlim(0, 56)
    ax.set_ylim(34, 0)
    bare(ax)

    def call(x0, x1):
        ax.add_patch(Rectangle((x0, 2), x1 - x0, 11, facecolor="white", edgecolor=GREY, lw=1.6))

    def bar(x0, x1, y=19, dashed=False, c=colour):
        ax.add_patch(Rectangle((x0, y), x1 - x0, 11, facecolor="none" if dashed else c,
                               edgecolor=c if dashed else "white", lw=1.8 if dashed else 1.0,
                               ls=(0, (3, 2)) if dashed else "-"))

    if kind in ("found", "hit"):
        call(10, 46); bar(10, 46)
    elif kind == "merged":
        call(2, 24); call(32, 54); bar(2, 54)
    elif kind == "almost":
        call(4, 34); bar(24, 54)
    elif kind == "no response":
        call(10, 46); bar(10, 46, dashed=True)
    elif kind == "same call again":
        call(10, 46); bar(6, 38, y=17); bar(16, 48, y=22)
    elif kind == "next to a call":
        call(2, 24); bar(32, 54)
    elif kind == "noise":
        bar(18, 46)


def fail() -> None:
    """What happens to 100 labelled calls and what 100 detections are, one stacked bar per model (released NAVE
    seed, Whale-VAD and YOLO at the Phase I leave-one-site-out thresholds). Each colour has a pictogram in the style
    of the Phase I sketch, so the sketch itself is not needed next to it. The number is printed on the first segment
    and on the segment that is each model's typical failure."""
    calls, dets = fail_shares()
    calls.columns = ["found", "merged", "almost", "no response"]
    dets.columns = ["hit", "same call again", "next to a call", "noise"]
    colours = [BLUE, L_BLUE, "#A9B2B9", ORANGE]
    ink_on = ["white", INK, INK, INK]
    head = {("yolo", "no response"), ("nave", "merged"), ("whalevad", "noise"), ("yolo", "same call again")}
    W, H = 1040, 440
    fig = canvas(W, H)
    r = fig.canvas.get_renderer()
    for i, (D, title) in enumerate(((calls, "100 labelled calls"), (dets, "100 detections"))):
        y = 2 + i * 222
        fig.text(0, 1 - (y + 26) / H, title, fontsize=M, color=INK, fontweight="bold", va="baseline")
        lx = 150
        for k, c in enumerate(D.columns):
            _icon(box(fig, lx, y + 40, 56, 34), c, colours[k])
            t = fig.text((lx + 64) / W, 1 - (y + 64) / H, c, fontsize=S, color=GREY, va="baseline")
            lx += 64 + t.get_window_extent(r).width / fig.dpi * PX + 34
        ax = box(fig, 150, y + 88, 880, 124)
        for j, m in enumerate(MODELS):
            left = 0.0
            for k, c in enumerate(D.columns):
                v = float(D.loc[m, c])
                ax.barh(2 - j, v, left=left, height=0.76, color=colours[k], edgecolor="white", lw=1.5)
                if k == 0 or (m, c) in head:
                    ax.text(left + v / 2, 2 - j, f"{v:.0f}", ha="center", va="center", fontsize=M, fontweight="bold",
                            color=ink_on[k])
                left += v
            ax.text(-1.4, 2 - j, MODEL_NAME[m], ha="right", va="center", fontsize=S, fontweight="bold", color=INK)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.5, 2.5)
        bare(ax)
    put(fig, "fail")


# ------------------------------------------------------------------------------- pitch per year and loudness

def pitch() -> None:
    """Measured Z-call pitch at Kerguelen per year, every dot one call, with NAVE's listening range (25.4 to 27.0 Hz,
    the pitches where it still finds at least half as many probe calls) and the line through the yearly medians."""
    z = pd.read_parquet(P1 / "zcall_peak_by_year.parquet")
    rng = np.random.default_rng(0)
    med = z.groupby("year").hz.median()
    slope, icpt = np.polyfit(med.index.to_numpy(float), med.to_numpy(), 1)
    fig = canvas(900, 470)
    ax = box(fig, 84, 14, 806, 404)
    ax.axhspan(25.4, 27.0, color=TINT, lw=0, zorder=0)
    for y in (25.4, 27.0):
        ax.axhline(y, color=BLUE, lw=1.6, ls=(0, (4, 3)), zorder=1)
    xs = np.array([2003.6, 2021.4])
    ax.plot(xs, icpt + slope * xs, color=INK, lw=2.0, zorder=2)
    for y, g in z.groupby("year"):
        new = g.source.iloc[0] != "labels"
        ax.scatter(y + rng.uniform(-0.32, 0.32, len(g)), g.hz, s=22, color=ORANGE if new else BLUE, alpha=0.45, lw=0, zorder=3)
        ax.plot([y - 0.44, y + 0.44], [med[y], med[y]], color=INK, lw=3.4, zorder=4, solid_capstyle="butt")
    ax.text(2021.2, 26.86, "where NAVE listens", fontsize=M, fontweight="bold", color=BLUE, va="center", ha="right")
    ax.text(2006.6, 26.22, f"{slope:+.2f} Hz per year".replace("-", "−"), fontsize=M, fontweight="bold", color=INK,
            va="center", ha="left")
    ax.text(2018.3, 24.86, "2019/20: at the lower edge", fontsize=M, fontweight="bold", color=ORANGE, ha="right", va="center")
    ax.set_xlim(2003.6, 2021.4)
    ax.set_ylim(24.36, 27.85)
    ax.set_xticks([2005, 2010, 2015, 2020])
    ax.set_yticks([25, 26, 27])
    ax.set_ylabel("Z-call pitch (Hz)")
    ax.tick_params(length=4, color=RULE)
    put(fig, "pitch")


def loudness() -> None:
    """Level probe of Phase I, all 112 probe calls: share of calls found and false alarms per clip against the
    change in loudness, one line per model."""
    P = pd.read_parquet(P1 / "probe_results.parquet")
    D = pd.concat([P[P.probe == "level"], P[P.probe == "base"].assign(value=0.0)])
    found = D.groupby(["model", "value"]).detected.mean().unstack("model") * 100
    fa = D.groupby(["model", "value"]).false_alarms.mean().unstack("model")
    fig = canvas(720, 300)
    for i, (T, title, x0, w) in enumerate(((found, "calls found (%)", 68, 250), (fa, "false alarms per clip", 392, 176))):
        ax = box(fig, x0, 46, w, 200)
        for m in MODELS:
            ax.plot(T.index, T[m], color=MODEL_COL[m], lw=1.8, marker="o", ms=4.5)
        ax.set_title(title, fontsize=S, color=INK, pad=10)
        ax.set_xticks([-20, 0, 20], ["−20", "0", "+20 dB"])
        ax.set_xlim(-22, 22)
        ax.tick_params(length=4, color=RULE)
        if i == 0:
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 50, 100])
        else:
            ax.set_ylim(0, 2.6)
            ax.set_yticks([0, 1, 2])
            ends = {m: float(T[m].iloc[-1]) for m in MODELS}
            ends["yolo"] += 0.14
            for m in MODELS:
                ax.text(23.8, ends[m], MODEL_NAME[m], color=MODEL_COL[m], fontsize=S, fontweight="bold", va="center",
                        clip_on=False)
    put(fig, "loudness")


# ------------------------------------------------------------------------------- the chorus check

# Median share of the D score lost when 24 to 28 Hz is flattened outside the call, over 60 found D-calls per model
# (ai-interactions/preregistration.md W48 and W53; the per-call table is on the server). NAVE's seeds come from cue_retrained.
BAND_LOSS = {"whalevad": 5.3, "yolo": -0.2, "control": 0.3}


def cue_pair() -> None:
    """One D-call clip as recorded and with the 24 to 28 Hz band replaced by its neighbours per frame, which is what
    'taking the band away' means in the check (display only; the test does it on the audio)."""
    f = P2 / "lecture" / "saliency.npz"
    if not f.exists():
        return
    z = np.load(f)
    P = z["ex2|spec"].astype(np.float32)
    t0, t1, f0, f1 = (float(v) for v in z["ex2|box"])
    fr, tt = np.linspace(0, 125, P.shape[0]), np.linspace(-10, 10, P.shape[1])
    Q = P.copy()
    band, side = (fr >= 24) & (fr <= 28), ((fr >= 20) & (fr < 24)) | ((fr > 28) & (fr <= 32))
    Q[band] = np.median(P[side], axis=0)[None, :]
    lim = np.percentile(P[fr <= 95], [35, 99.6])
    fig = canvas(600, 340)
    for i, (A, title) in enumerate(((P, "a D-call as recorded"), (Q, "24 to 28 Hz taken away"))):
        ax = box(fig, 92, 38 + i * 170, 502, 124)
        show_spec(ax, fr, tt, A, 8, 92, lim=lim)
        ax.add_patch(Rectangle((t0, f0), t1 - t0, f1 - f0, fill=False, ec=ORANGE, lw=2.4, path_effects=halo(4.5)))
        if i == 1:
            for y in (24, 28):
                for x in ((-10, -9.2), (9.2, 10)):
                    ax.plot(x, (y, y), color=BLUE, lw=2.4, solid_capstyle="butt")
        ax.set_xticks([])
        ax.set_yticks([26, 80], ["26 Hz", "80"])
        ax.tick_params(length=4, color=RULE)
        ax.set_title(title, fontsize=S, color=INK if i == 0 else BLUE, fontweight="bold", pad=7)
    put(fig, "cue_pair")


def cue_dots() -> None:
    """Share of the D score lost without the band: NAVE's five seeds (released seed filled), Whale-VAD, YOLO, and the
    control band at 100 Hz for NAVE."""
    T = pd.read_parquet(P2 / "tables" / "cue_retrained_trans.parquet")
    seeds = (T[(T.rung == "base") & (T.cls == "d")].set_index("seed").chorus * 100).sort_index()
    rows = ["NAVE, 5 seeds", "Whale-VAD", "YOLO", "NAVE, at 100 Hz"]
    fig = canvas(600, 250)
    ax = box(fig, 236, 8, 346, 190)
    ax.axvline(0, color=RULE, lw=1.6)
    for i in range(4):
        ax.axhline(3 - i, color="#EEF0F2", lw=1.2, zorder=0)
    ax.scatter(seeds.drop(666), [3] * (len(seeds) - 1), s=170, facecolor="white", edgecolor=ORANGE, lw=2.6, zorder=3)
    ax.scatter([seeds[666]], [3], s=190, color=ORANGE, zorder=4)
    ax.text(seeds[666], 3.36, f"{seeds[666]:.1f} %", fontsize=S, fontweight="bold", color=ORANGE, ha="center", va="bottom")
    ax.scatter([BAND_LOSS["whalevad"]], [2], s=190, color=BLUE, zorder=4)
    ax.text(BAND_LOSS["whalevad"] + 0.7, 2, f"{BAND_LOSS['whalevad']:.1f} %", fontsize=S, fontweight="bold", color=BLUE, va="center")
    ax.scatter([BAND_LOSS["yolo"]], [1], s=190, color=GREY, zorder=4)
    ax.text(BAND_LOSS["yolo"] + 0.7, 1, "0 %", fontsize=S, fontweight="bold", color=GREY, va="center")
    ax.scatter([BAND_LOSS["control"]], [0], s=170, facecolor="white", edgecolor=ORANGE, lw=2.6, zorder=4)
    ax.text(BAND_LOSS["control"] + 0.7, 0, f"{BAND_LOSS['control']:.1f} %", fontsize=S, fontweight="bold", color=ORANGE, va="center")
    ax.set_yticks([3, 2, 1, 0], rows)
    for lab_, c in zip(ax.get_yticklabels(), (ORANGE, BLUE, GREY, ORANGE)):
        lab_.set_color(c)
        lab_.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(axis="x", length=4, color=RULE)
    ax.set_xlim(-1.2, 10.4)
    ax.set_ylim(-0.6, 4.2)
    ax.set_xticks([0, 5, 10], ["0", "5", "10 %"])
    ax.spines["left"].set_visible(False)
    put(fig, "cue_dots")


# ------------------------------------------------------------------------------- retraining, in three steps

def retrain() -> None:
    """The per-seed D F1 plot of deck.retrain in three states for a click animation: base seeds, plus the seeds
    retrained with the band flattened, plus the seeds retrained with a transplanted band and the arrows. F1 with
    each site's best threshold, as in the static figure; the axis says so."""
    from matplotlib.lines import Line2D
    R = pd.read_parquet(P2 / "tables" / "cue_retrained.parquet")
    T = pd.read_parquet(P2 / "tables" / "cue_retrained_trans.parquet")
    D = pd.concat([T, R[R.rung == "band"]], ignore_index=True)
    D = D[D.cls == "d"]
    rungs = ["base", "band", "trans"]
    cue = {r: 100 * D[D.rung == r].chorus.mean() for r in rungs}
    Pv = D.pivot_table(index="seed", columns="rung", values="f1_best")
    rows = list(Pv.index) + ["mean"]
    Pv.loc["mean"] = Pv.mean()
    look = {"base": dict(color="#9AA3AA", s=300), "band": dict(facecolor="white", edgecolor=ORANGE, s=270, lw=3.2),
            "trans": dict(color=BLUE, s=300)}
    name = {"base": "base seeds", "band": "band flattened", "trans": "band transplanted"}
    ys = [len(rows) - 1 - i + (-0.4 if r == "mean" else 0) for i, r in enumerate(rows)]
    lo, hi = float(Pv.min().min()) - 0.012, float(Pv.max().max()) + 0.012
    for step in range(3):
        fig = canvas(968, 540)
        ax = box(fig, 150, 96, 806, 356)
        for y, row in zip(ys, rows):
            ax.plot([lo, hi], [y, y], color="#EEF0F2", lw=1.2, zorder=0)
            if step == 2:
                b0, t1 = Pv.loc[row, "base"], Pv.loc[row, "trans"]
                ax.annotate("", xy=(t1 + 0.003, y), xytext=(b0 - 0.003, y),
                            arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=4.0 if row == "mean" else 2.2, alpha=0.85,
                                            mutation_scale=26))
                if row == "mean":
                    ax.text(b0 + 0.006, y, f"{t1 - b0:+.3f}".replace("-", "−"), va="center", ha="left", fontsize=L,
                            fontweight="bold", color=BLUE)
            for r in rungs[:step + 1]:
                ax.scatter(Pv.loc[row, r], y, zorder=3, **look[r])
        ax.set_yticks(ys, [f"seed {r}" if r != "mean" else "mean" for r in rows])
        for lab_ in ax.get_yticklabels():
            lab_.set_color(INK)
            if lab_.get_text() == "mean":
                lab_.set_fontweight("bold")
        ax.tick_params(axis="y", length=0, pad=10)
        ax.tick_params(axis="x", length=4, color=RULE)
        ax.set_xticks([0.36, 0.38, 0.40, 0.42, 0.44, 0.46])
        ax.set_xlabel("D-call F1 on the dev sites, with each site’s best threshold", labelpad=8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.95, len(rows) - 0.5)
        ax.spines["left"].set_visible(False)
        ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=15, markeredgewidth=2.8,
                                  markerfacecolor=look[r].get("color", "white"),
                                  markeredgecolor=look[r].get("edgecolor", look[r].get("color")),
                                  label=f"{name[r]}\ncue {cue[r]:+.1f} %".replace("-", "−")) for r in rungs[:step + 1]],
                  loc="lower left", bbox_to_anchor=(-0.01, 1.02), fontsize=S, ncol=3, handletextpad=0.4, columnspacing=2.2,
                  borderaxespad=0)
        put(fig, f"retrain_{step}")


# ------------------------------------------------------------------------------- summary: where each model's score reacts

def summary() -> None:
    """The measured answer to 'what do they listen for': the average saliency map of each model for Z-calls and for
    D-calls (60 found calls per model and call type, the call in the middle; saliency.npz and saliency_yolo.npz, the
    maps behind the chorus slide). Rows are call types, columns models, each map in its model's colour."""
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.ndimage import gaussian_filter
    f, fy = P2 / "lecture" / "saliency.npz", P2 / "lecture" / "saliency_yolo.npz"
    if not f.exists() or not fy.exists():
        return
    z, zy = np.load(f), np.load(fy)
    dark = {"nave": "#2B1406", "whalevad": "#012636", "yolo": "#1F2327"}
    H = 456
    fig = canvas(1060, H)
    x0, w, gx, y0, h, gy = 196, 270, 22, 40, 180, 16
    for i, (c, lab_) in enumerate((("bmabz", "Z-calls"), ("d", "D-calls"))):
        for j, m in enumerate(MODELS):
            A = np.asarray((zy if m == "yolo" else z)[f"avg_sal|{m}|{c}"], np.float64)
            nb = int(round(100 / 125 * 128)) + 1
            A = gaussian_filter(A, (0.6, 1.0))[:nb]
            ax = box(fig, x0 + j * (w + gx), y0 + i * (h + gy), w, h)
            cm = LinearSegmentedColormap.from_list(m, ["#FFFFFF", MODEL_COL[m], dark[m]])
            ax.imshow(A, origin="lower", aspect="auto", cmap=cm, vmin=np.percentile(A, 5), vmax=np.percentile(A, 99.7),
                      extent=[-10, 10, 0, 100])
            ax.set_yticks([26, 50, 100] if j == 0 else [], ["26 Hz", "50", "100"] if j == 0 else [])
            ax.set_xticks([-5, 0, 5] if i == 1 else [], ["−5", "0", "+5 s"] if i == 1 else [])
            ax.tick_params(length=4, color=RULE)
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color(RULE)
            if i == 0:
                fig.text((x0 + j * (w + gx)) / 1060, 1 - 26 / H, MODEL_NAME[m], fontsize=M, fontweight="bold",
                         color=MODEL_COL[m], va="baseline")
        fig.text(0, 1 - (y0 + i * (h + gy) + h / 2) / H, lab_, fontsize=M, fontweight="bold", color=INK, va="center")
    put(fig, "summary")


def cue() -> None:
    cue_pair()
    cue_dots()



# ------------------------------------------------------------------------------- deck v3: one example window throughout

# Chosen on 03.12.2026 among 60 s dev windows with a Z-call, clear blue whale D-calls and fin pulses: a Z-call on a
# strong 26 Hz chorus, two clear D-calls, three fin pulses; YOLO finds 4, Whale-VAD 3 and NAVE 6 of its 8 labels.
# The same window is lecture.EXAMPLE (example.npz, the models' outputs on it).
EXAMPLE = ("kerguelen2015", "2015-03-30T03-00-00_000.wav", 2594.0)
SPEED = 8                 # the task video plays the window 8 times faster: 26 Hz becomes 208 Hz, 60 s take 7.5 s
FPS = 30
MIN_H, PAD_T = 8.0, 0.3   # boxes are drawn at least 8 Hz tall and 0.3 s wider on each side, so the call sits inside
TAGS = {"bmz": "Z", "bma": "A", "bmb": "B", "bmd": "D", "bpd": "D", "bp20": "fin", "bp20plus": "fin"}


def example_tables():
    """Spectrogram, labels and model events of the example window (minute_spec and minute_tables on EXAMPLE)."""
    global MINUTE
    keep, MINUTE = MINUTE, EXAMPLE
    try:
        return minute_spec(), *minute_tables()
    finally:
        MINUTE = keep


def shown_box(r):
    """The box as drawn: at least MIN_H tall around its centre and PAD_T wider on each side (the label is unchanged)."""
    f0, f1 = r.low_frequency, min(r.high_frequency, 99.0)
    if f1 - f0 < MIN_H:
        c = 0.5 * (f0 + f1)
        f0, f1 = c - MIN_H / 2, c + MIN_H / 2
    return max(r.a - PAD_T, 0.0), min(r.b + PAD_T, 60.0), f0, f1


def _task_layout(W: int = 1500, H: int = 650):
    """The task figure: name column on the left, the spectrogram, then one row per model."""
    fig = canvas(W, H)
    x0, w = 250, W - 250 - 16
    ax = box(fig, x0, 10, w, 280)
    rows = [box(fig, x0, 306 + j * 88, w, 76) for j in range(3)]
    for j, (m, a) in enumerate(zip(MODELS, rows)):
        a.set_facecolor("#F7F8F9")
        a.set_xlim(0, 60)
        a.set_ylim(0, 1)
        a.set_yticks([])
        for sp in ("left", "bottom"):
            a.spines[sp].set_visible(False)
        a.set_xticks([])
        fig.text(20 / W, 1 - (306 + j * 88 + 22) / H, MODEL_NAME[m], fontsize=M, va="center", fontweight="bold",
                 color=INK if m == "yolo" else MODEL_COL[m])
    rows[-1].set_xticks([0, 10, 20, 30, 40, 50, 59.4], ["0", "10", "20", "30", "40", "50", "60 s"])
    rows[-1].tick_params(length=0, pad=8)
    rows[-1].get_xticklabels()[-1].set_ha("right")
    fig.text(20 / W, 1 - 150 / H, "input", fontsize=M, va="center", fontweight="bold", color=INK)
    fig.text(20 / W, 1 - 180 / H, "60 s, labels", fontsize=S, va="center", color=GREY)
    return fig, ax, rows


def _task_state(fig, ax, rows, lab, ev, t: float | None, W: int = 1500, H: int = 650, head: bool = True):
    """Everything that appears up to time t (None: the whole window), with the playhead at t unless head is False.
    Returns the artists, to remove them again."""
    t = 60.0 if t is None else t
    art = []
    for r in lab.itertuples():
        if r.a > t:
            continue
        a0, a1, f0, f1 = shown_box(r)
        art.append(ax.add_patch(Rectangle((a0, f0), a1 - a0, f1 - f0, fill=False, ec=CLS_COL[r.cls], lw=1.8,
                                          path_effects=halo(3.4), zorder=4)))
        tall = f1 > 88      # no room above the box: the tag goes to its left
        art.append(ax.text(a0 - 0.4 if tall else a0 + 0.2, 84 if tall else f1 + 1.5, TAGS.get(r.fine, ""), fontsize=S,
                           color=CLS_COL[r.cls], fontweight="bold", va="bottom", ha="right" if tall else "left",
                           path_effects=halo(3.0), zorder=5))
    for j, m in enumerate(MODELS):
        a = rows[j]
        found = 0
        for r in lab.itertuples():
            if r.a > t:
                continue
            art.append(a.axvspan(r.a, r.b, color=CLS_COL[r.cls], alpha=0.10, lw=0))
            ok = getattr(r, f"out_{m}") == "hit" and r.b <= t + 1e-6
            found += ok
            art.append(a.scatter([0.5 * (r.a + r.b)], [0.80], s=120, marker="o", facecolor=CLS_COL[r.cls] if ok else "white",
                                 edgecolor=CLS_COL[r.cls], lw=2.4, zorder=6))
        for e in ev[ev.model == m].itertuples():
            if e.a > t:
                continue
            b = min(e.b, t)
            hit = e.outcome == "tp"
            y, h = (0.30, 0.28) if hit else (0.05, 0.19)
            art.append(a.add_patch(Rectangle((e.a, y), max(b - e.a, 0.05), h, facecolor=CLS_COL[e.cls] if hit else "white",
                                             edgecolor=CLS_COL[e.cls], lw=1.8, zorder=4)))
        art.append(fig.text(20 / W, 1 - (306 + j * 88 + 54) / H, f"{found} / {len(lab)} found", fontsize=M, va="center",
                            color=INK if m == "yolo" else MODEL_COL[m]))
    if head and t < 60:
        for a in (ax, *rows):
            art.append(a.axvline(t, color=ORANGE, lw=2.2, zorder=8))
    return art


def example_task() -> None:
    """The example window as the task's input and output, everything shown (the still of the video)."""
    (sp, lab, ev) = example_tables()
    if sp is None:
        return
    fr, tt, P = sp
    fig, ax, rows = _task_layout()
    show_spec(ax, fr, tt, P)
    ax.set_xticks([])
    ax.set_yticks([26, 50, 80], ["26 Hz", "50", "80"])
    ax.tick_params(length=4, color=RULE)
    _task_state(fig, ax, rows, lab, ev, None)
    put(fig, "example_task")


LEAD_GS = 2.0     # Google Slides copy of the task video: the empty minute, no playhead, for 2 s before it starts,
HOLD_GS = 75.0    # and its last frame held 75 s, longer than the slide, so it never ends on a black play button


def example_video() -> None:
    """The task figure as a video with sound: a playhead runs through the window SPEED times faster than real time
    while the audio plays at the same speed, so the calls become audible (26 Hz becomes 26 x SPEED Hz). Label boxes
    appear when the playhead reaches them, each model's detections grow with it, a dot fills once a found call has
    passed, and the counts go up. The last frame stays for 1.5 s. Saved as deck_opt_example_video.mp4."""
    _example_video("deck_opt_example_video.mp4")


def example_video_gs() -> None:
    """The same video for Google Slides, which shows a black play button once a video ends: LEAD_GS s of the empty
    minute without the playhead (and silence) first, the last frame held HOLD_GS s. Saved as
    deck_opt_example_video_hold.mp4."""
    _example_video("deck_opt_example_video_hold.mp4", lead=LEAD_GS, hold=HOLD_GS)


def _example_video(name: str, lead: float = 0.0, hold: float = 0.0) -> None:
    import subprocess
    import tempfile

    import soundfile as sf
    from matplotlib.animation import FFMpegWriter

    from .. import paths
    (sp, lab, ev) = example_tables()
    if sp is None:
        return
    fr, tt, P = sp
    site, fn, t0 = EXAMPLE
    wav = paths.audio_dir("validation") / site / fn
    sr = sf.info(str(wav)).samplerate
    x, _ = sf.read(str(wav), start=int(t0 * sr), frames=int(60 * sr), dtype="float64")
    x = x - x.mean()
    x = x / np.abs(x).max() * 0.9
    ramp = np.linspace(0, 1, int(0.05 * sr))
    x[:len(ramp)] *= ramp
    x[-len(ramp):] *= ramp[::-1]
    fig, ax, rows = _task_layout()
    show_spec(ax, fr, tt, P)
    ax.set_xticks([])
    ax.set_yticks([26, 50, 80], ["26 Hz", "50", "80"])
    ax.tick_params(length=4, color=RULE)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        silent, audio = Path(d) / "v.mp4", Path(d) / "a.wav"
        xa = np.concatenate([np.zeros(int(round(lead * sr * SPEED))), x])
        sf.write(str(audio), xa.astype(np.float32), sr * SPEED, subtype="PCM_16")
        w = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast"])
        n = int(round(60 / SPEED * FPS))
        k = int(round(lead * FPS))
        with w.saving(fig, str(silent), dpi=1.28 * PX):
            for i in range(k + n + int(1.5 * FPS)):
                j = i - k
                if j < 0:
                    art = _task_state(fig, ax, rows, lab, ev, -1.0, head=False)   # before the window: nothing shown yet
                else:
                    t = min(60.0 * j / n, 60.0)
                    art = _task_state(fig, ax, rows, lab, ev, t if j < n else None)
                w.grab_frame()
                for a in art:
                    a.remove()
        out = OUT / name
        vid = (["-vf", f"tpad=stop_mode=clone:stop_duration={hold}", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "20", "-pix_fmt", "yuv420p"] if hold else ["-c:v", "copy"])
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(audio), *vid,
                        "-c:a", "aac", "-ar", "44100", "-b:a", "128k", "-af", "apad", "-shortest",
                        "-movflags", "+faststart", str(out)], check=True)
    plt.close(fig)
    print("deck_options", name, out.stat().st_size // 1024, "kB")


def example_chorus() -> None:
    """The example window again for the chorus slide: the 24 to 28 Hz band marked by orange squares on both sides, the
    D-calls above it, and the control band of the same test (100 to 104 Hz, lecture.CTRL_BAND) by black squares."""
    (sp, lab, ev) = example_tables()
    if sp is None:
        return
    fr, tt, P = sp
    fig = canvas(640, 262)
    ax = box(fig, 124, 8, 500, 222)
    f_hi = 110.0
    show_spec(ax, fr, tt, P, 10, f_hi, lim=np.percentile(P[(fr >= 10) & (fr <= 90)], (35, 99.6)))   # contrast as before
    for r in lab.itertuples():
        a0, a1, f0, f1 = shown_box(r)
        ax.add_patch(Rectangle((a0, f0), a1 - a0, min(f1, f_hi - 0.5) - f0, fill=False, ec=CLS_COL[r.cls], lw=1.6,
                               path_effects=halo(3.0), zorder=4))
    w = 4.0 * (222 / (f_hi - 10)) / (500 / 60)   # seconds that make a 4 Hz mark square on this axis
    for x0 in (-0.2 - w, 60.2):
        ax.add_patch(Rectangle((x0, 24), w, 4, color=ORANGE, clip_on=False, zorder=6))
        ax.add_patch(Rectangle((x0, 100), w, 4, color=INK, clip_on=False, zorder=6))
    ax.set_xticks([0, 30, 59.2], ["0", "30", "60 s"])
    ax.get_xticklabels()[-1].set_ha("right")
    ax.set_yticks([26, 50, 80, 102], ["26 Hz", "50", "80", "102"])
    ax.tick_params(length=0, pad=6)
    ax.tick_params(axis="y", pad=16)
    put(fig, "example_chorus")


# BMABZ recall on the joined dev sites per NAVE seed: no drift, 0.5 Hz lower as is and with shift+max, 0.75 Hz lower as
# is and with shift+max. All five seeds from tta_drift_checks_scores_seed<N>.csv of the drift scripts in
# aivis/phase2/drift (threshold step 0.05, printed by aivis/phase2/drift/w84_check.py); seed 666 run again with the
# same scripts on 04.12.2026, matching what Pair A reported for it.
DRIFT_SEEDS = {0: (0.564, 0.185, 0.475, 0.033, 0.451), 1: (0.544, 0.232, 0.451, 0.100, 0.433),
               42: (0.639, 0.277, 0.552, 0.093, 0.542), 1337: (0.540, 0.256, 0.498, 0.081, 0.480),
               666: (0.633, 0.274, 0.561, 0.090, 0.551)}
_m = np.mean(list(DRIFT_SEEDS.values()), axis=0)
DRIFT_FIX = {"no drift": float(_m[0]), "rows": [("0.5 Hz lower", float(_m[1]), float(_m[2])),
                                                ("0.75 Hz lower", float(_m[3]), float(_m[4]))]}


def drift_fix(W: int = 1210, H: int = 183):
    """The other pair's Phase II fix for the Z-call drift, as a strip under the ICE curves (Q1): NAVE's recall of
    blue whale calls on dev audio shifted down, as is and with shift+max (the audio also run 0.5 and 1 Hz higher,
    frame-wise maximum, the shifts chained on the drifted audio so no clean copy is in the max). Mean of the five
    seeds (DRIFT_SEEDS), thresholds tuned leave-one-site-out on the unshifted audio."""
    fig = canvas(W, H)
    fig.text(0, 1 - 4 / H, "Recall of blue whale calls with shift+max at test time (NAVE, mean of 5 seeds)",
             fontsize=S, color=INK, fontweight="bold", va="top", ha="left")
    ax = box(fig, 250, 44, W - 260, H - 44 - 40)
    rows = DRIFT_FIX["rows"]
    nd = DRIFT_FIX["no drift"]
    ax.axvline(nd, color=INK, lw=1.6, ls=(0, (4, 3)), zorder=1)
    for k, (name, a, b) in enumerate(rows):
        y = len(rows) - 1 - k
        ax.annotate("", xy=(b - 0.012, y), xytext=(a + 0.012, y),
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.6, mutation_scale=22, shrinkA=0, shrinkB=0))
        ax.scatter([a], [y], s=170, facecolor="white", edgecolor=GREY, lw=2.4, zorder=4)
        ax.scatter([b], [y], s=170, facecolor=ORANGE, edgecolor=ORANGE, lw=2.4, zorder=4)
        ax.text(a - 0.022, y, f"{a:.2f}", ha="right", va="center", fontsize=S, color=GREY)
        ax.text(nd + 0.025, y, f"{b:.2f}", ha="left", va="center", fontsize=S, color=ORANGE, fontweight="bold")
        ax.text(-0.075, y, name, ha="right", va="center", fontsize=S, color=INK)
    for y, fc, ec, lab, col in ((1, "white", GREY, "as is", GREY), (0, ORANGE, ORANGE, "shift+max", ORANGE)):
        ax.scatter([0.84], [y], s=170, facecolor=fc, edgecolor=ec, lw=2.4)
        ax.text(0.865, y, lab, ha="left", va="center", fontsize=S, color=col)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([0, 0.2, 0.4, nd], ["0", "0.2", "0.4", f"no drift {nd:.2f}"])
    ax.get_xticklabels()[-1].set_color(INK)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 0.7)
    ax.tick_params(axis="x", length=4, pad=3)
    put(fig, "drift_fix")


def threshold_rule() -> None:
    """Per-seed macro F1 dot plot for suppl.md section 6, drawn directly from results/phase2/csvs/threshold_rule_macro_b.csv.
    Shows that matching the held-out site's detection rate helps in all five seeds when applied to BMABZ only
    (+0.014 to +0.037, mean +0.025) and hurts in all five seeds when applied to all three classes (-0.036 to -0.066,
    mean -0.047)."""
    from matplotlib.lines import Line2D
    src = REPO / "results" / "phase2" / "csvs" / "threshold_rule_macro_b.csv"
    df = pd.read_csv(src).set_index("seed")
    cols = ["labelled", "rate rule on BMABZ only", "rate rule on all classes"]
    P = df[cols].copy()
    rows = list(P.index) + ["mean"]
    P.loc["mean"] = P.mean()
    look = {
        "labelled": dict(color="#9AA3AA", s=240, zorder=3),
        "rate rule on BMABZ only": dict(color=BLUE, s=240, zorder=4),
        "rate rule on all classes": dict(facecolor="white", edgecolor=ORANGE, s=220, lw=2.8, zorder=4),
    }
    labels = {
        "labelled": "labelled LOSO (baseline)",
        "rate rule on BMABZ only": "BMABZ only",
        "rate rule on all classes": "all three classes",
    }
    ys = [len(rows) - 1 - i + (-0.45 if r == "mean" else 0.0) for i, r in enumerate(rows)]
    lo = float(P.min().min()) - 0.032
    hi = float(P.max().max()) + 0.032
    W, H = 1160, 490
    fig = canvas(W, H)
    fig.text(32 / W, 1 - 16 / H,
             "Label-free detection-rate threshold rule per NAVE seed (leave-one-site-out)",
             fontsize=M, color=INK, fontweight="bold", va="top", ha="left")
    ax = box(fig, 156, 112, 974, 290)
    for y, row in zip(ys, rows):
        ax.plot([lo, hi], [y, y], color="#EEF0F2", lw=1.2, zorder=0)
        base = float(P.loc[row, "labelled"])
        bmabz = float(P.loc[row, "rate rule on BMABZ only"])
        allc = float(P.loc[row, "rate rule on all classes"])
        lw = 3.2 if row == "mean" else 1.8
        ms = 22 if row == "mean" else 16
        ax.annotate("", xy=(bmabz - 0.0032, y), xytext=(base + 0.0032, y),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=lw, alpha=0.85,
                                    mutation_scale=ms, shrinkA=0, shrinkB=0), zorder=2)
        ax.annotate("", xy=(allc + 0.0032, y), xytext=(base - 0.0032, y),
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=lw, alpha=0.85,
                                    mutation_scale=ms, shrinkA=0, shrinkB=0), zorder=2)
        for col in cols:
            ax.scatter(float(P.loc[row, col]), y, **look[col])
        if row == "mean":
            ax.text(bmabz + 0.0055, y, f"{bmabz - base:+.3f}".replace("-", "−"),
                    va="center", ha="left", fontsize=M, fontweight="bold", color=BLUE)
            ax.text(allc - 0.0055, y, f"{allc - base:+.3f}".replace("-", "−"),
                    va="center", ha="right", fontsize=M, fontweight="bold", color=ORANGE)
        else:
            ax.text(bmabz + 0.0055, y, f"{bmabz - base:+.3f}".replace("-", "−"),
                    va="center", ha="left", fontsize=S, color=BLUE)
            ax.text(allc - 0.0055, y, f"{allc - base:+.3f}".replace("-", "−"),
                    va="center", ha="right", fontsize=S, color=ORANGE)
    ax.set_yticks(ys, [f"seed {r}" if r != "mean" else "mean" for r in rows])
    for lab_ in ax.get_yticklabels():
        lab_.set_color(INK)
        if lab_.get_text() == "mean":
            lab_.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=12)
    ax.tick_params(axis="x", length=4, color=RULE)
    ax.set_xticks([0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56])
    ax.set_xlabel("macro F1 on the held-out dev sites (5 NAVE seeds)", labelpad=10)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-1.05, len(rows) - 0.5)
    ax.spines["left"].set_visible(False)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=11, markeredgewidth=2.5,
                               markerfacecolor=look[c].get("color", "white"),
                               markeredgecolor=look[c].get("edgecolor", look[c].get("color")),
                               label=labels[c]) for c in cols],
               loc="upper left", bbox_to_anchor=(24 / W, 1 - 52 / H), fontsize=S, ncol=3,
               handletextpad=0.35, columnspacing=1.8, borderaxespad=0)
    dst = REPO / "results" / "phase2" / "suppl" / "threshold_rule.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=2 * PX, facecolor="white", bbox_inches=None)
    plt.close(fig)
    print("deck_options threshold_rule ->", dst)


FIGURES = {"minute": minute, "calltypes": calltypes, "models": models, "fail": fail, "pitch": pitch,
           "loudness": loudness, "cue": cue, "retrain": retrain, "summary": summary, "example_task": example_task,
           "example_video": example_video, "example_video_gs": example_video_gs, "example_chorus": example_chorus,
           "models_v3": lambda: models("example", "_v3"), "drift_fix": drift_fix, "threshold_rule": threshold_rule}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all", choices=["all", *FIGURES])
    a = ap.parse_args()
    for name, fn in FIGURES.items():
        if a.what in ("all", name):
            fn()


if __name__ == "__main__":
    main()
