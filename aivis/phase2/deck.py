"""Figures drawn only for the final slide deck: the same data as the report figures, with labels at slide size.

    python -m aivis.phase2.deck                       all of: saliency, misses, retrain, strategies, units, ice, hero,
                                                      copies, bridge
    python -m aivis.phase2.deck <name>                one of them
    python -m aivis.phase2.deck v2                    units and ice for the second deck version (plain labels, counts)
    python -m aivis.phase2.deck v3                    the probe strip on the example window of deck v3
    python -m aivis.phase2.deck probes <wav> <t0>     the Phase I probe strip from one dev file, t0 = start of the minute in s

Needs outputs/phase2/lecture, gallery and neurons, the cue and gallery tables and the Phase I tables probe_results,
thresholds and labels_validation; copies also needs the dev audio and is skipped without it. bridge cuts its three
pictures from deck_probes and deck_hero_a, so run it after those.

Files go to results/phase2/slides/deck_*.png. The deck places them at a fixed size, so they are saved without
a tight bounding box. Colours: only the three of the deck (grey, teal, orange) plus ink; the call-type colours of the
report figures are not used here. Label boxes are drawn exactly as they are in the annotation files.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import common
from . import slides as sl

plt = sl.plt
TEAL, ORANGE, GREY, INK = "#026E97", "#E8702A", "#5B6770", "#1F2327"
ZOOM = INK          # the zoomed region on slide 4 (dashed), apart from the three call-type colours
BOX_LW, PITCH_LW = 3.2, 2.8   # slide 4: label boxes and the dashed pitch line, thick enough to read on a small screen


def put(fig, name: str, dpi: int = 240) -> None:
    common.ensure(sl.OUT)
    fig.savefig(sl.OUT / f"deck_{name}.png", dpi=dpi, facecolor="white")
    plt.close(fig)
    common.say("deck", name)


def z_squares(ax, fig, x0: float, x1: float, fmax: float, band=(24.0, 28.0)) -> None:
    """The 24 to 28 Hz band marked by an orange square at both inner edges of a panel, as on the example minute of
    the same slide (deck_options.example_chorus), so one legend square fits both figures."""
    from matplotlib.patches import Rectangle
    pos = ax.get_position()
    W, H = fig.get_size_inches()
    h_in = (band[1] - band[0]) / fmax * pos.height * H
    w = h_in / (pos.width * W) * (x1 - x0)
    for a in (x0, x1 - w):
        ax.add_patch(Rectangle((a, band[0]), w, band[1] - band[0], color=sl.ORANGE, lw=0, zorder=6))


def saliency() -> None:
    """The three average D saliency maps of 21b without the bar panel."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.gridspec import GridSpec
    from scipy.ndimage import gaussian_filter
    f, fy = common.ROOT / "lecture" / "saliency.npz", common.ROOT / "lecture" / "saliency_yolo.npz"
    if not f.exists() or not fy.exists():
        return
    z, zy = np.load(f), np.load(fy)
    maps = [("nave", z["avg_sal|nave|d"]), ("whalevad", z["avg_sal|whalevad|d"]), ("yolo", zy["avg_sal|yolo|d"])]
    fig = plt.figure(figsize=(10.3, 6.0))
    gs = GridSpec(1, 3, wspace=0.10, figure=fig, left=0.085, right=0.985, top=0.90, bottom=0.14)
    dark = {"nave": "#2B1406", "whalevad": "#012636", "yolo": "#1F2327"}
    for j, (m, A) in enumerate(maps):
        ax = fig.add_subplot(gs[j])
        nb = int(round(100 / 125 * 128)) + 1
        A = gaussian_filter(np.asarray(A, np.float64), (0.6, 1.0))[:nb]
        cm = LinearSegmentedColormap.from_list(m, ["#FFFFFF", sl.COLOURS[m], dark[m]])
        ax.imshow(A, origin="lower", aspect="auto", cmap=cm, vmin=np.percentile(A, 5), vmax=np.percentile(A, 99.7),
                  extent=[-10, 10, 0, 100])
        ax.set_title(sl.MODEL_NAMES[m], fontsize=20, color=sl.COLOURS[m], fontweight="bold", loc="left")
        ax.set_xticks([-5, 0, 5])
        ax.tick_params(labelsize=15)
        ax.set_xlabel("s from the D-call", fontsize=15)
        ax.set_yticks([0, 26, 50, 100] if j == 0 else [])
        ax.grid(False)
        z_squares(ax, fig, -10, 10, 100)
        if j == 0:
            ax.set_ylabel("Hz", fontsize=15)
            ax.annotate("Z chorus\n(26 Hz)", xy=(-2.5, 26), xytext=(-9.4, 9), fontsize=15, color=sl.DARK_ORANGE,
                        fontweight="bold", arrowprops=dict(arrowstyle="->", color=sl.DARK_ORANGE, lw=1.8))
            ax.annotate("D-call", xy=(0.5, 62), xytext=(3.4, 88), fontsize=15, color=INK, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=INK, lw=1.8))
    put(fig, "saliency")


def misses() -> None:
    """The D-call all three models missed (21c), maps only."""
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle
    f = common.ROOT / "lecture" / "misses.npz"
    if not f.exists():
        return
    z = np.load(f)
    if "pick|miss_all" not in z.files:
        return
    lid = int(z["pick|miss_all"])
    fig = plt.figure(figsize=(10.3, 5.7))
    gs = GridSpec(1, 3, wspace=0.10, figure=fig, left=0.085, right=0.985, top=0.90, bottom=0.04)
    for j, m in enumerate(("yolo", "whalevad", "nave")):
        ax = fig.add_subplot(gs[j])
        sl.spec_sal(ax, z[f"{lid}|spec"], z[f"{lid}|{m}|sal"])
        ax.set_title(sl.MODEL_NAMES[m], fontsize=20, color=sl.COLOURS[m], fontweight="bold", loc="left")
        bx = z[f"{lid}|box"]
        ax.add_patch(Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2], fill=False, ec=INK, lw=2.4, ls="--"))
        if j == 0:
            ax.set_yticks([26, 50, 100])
            ax.tick_params(labelsize=15)
            ax.set_ylabel("Hz", fontsize=15)
            ax.annotate("label box", xy=(bx[0], bx[3] - 4), xytext=(-9.4, 88), fontsize=15, color=INK, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=INK, lw=1.8))
    put(fig, "misses")


def retrain() -> None:
    """D F1 per seed for the base, band-flattened (W67) and band-transplanted (W79) seeds, with the cue in the legend."""
    from matplotlib.lines import Line2D
    R, T = sl.table("cue_retrained"), sl.table("cue_retrained_trans")
    if R is None or T is None or "trans" not in set(T.rung):
        return
    D = pd.concat([T, R[R.rung == "band"]], ignore_index=True)
    D = D[D.cls == "d"]
    rungs = ["base", "band", "trans"]
    red, grey = TEAL, "#9AA3AA"
    cue = {r: 100 * D[D.rung == r].chorus.mean() for r in rungs}
    P = D.pivot_table(index="seed", columns="rung", values="f1_best")
    rows = list(P.index) + ["mean"]
    P.loc["mean"] = P.mean()
    look = {"base": dict(color=grey, marker="o", s=190),
            "band": dict(facecolor="none", edgecolor=ORANGE, marker="o", s=170, lw=2.6),   # hollow: arrows show through
            "trans": dict(color=red, marker="o", s=190)}
    name = {"base": "base seeds", "band": "band flattened", "trans": "band transplanted"}
    ys = [len(rows) - 1 - i + (-0.4 if r == "mean" else 0) for i, r in enumerate(rows)]
    fig, ax = plt.subplots(figsize=(10.4, 5.8))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.80, bottom=0.14)
    for y, row in zip(ys, rows):
        b0, t1 = P.loc[row, "base"], P.loc[row, "trans"]
        ax.annotate("", xy=(t1 + 0.0025, y), xytext=(b0 - 0.0025, y),
                    arrowprops=dict(arrowstyle="-|>", color=red, lw=3.2 if row == "mean" else 1.8, alpha=0.8,
                                    mutation_scale=20))
        for r in rungs:
            ax.scatter(P.loc[row, r], y, zorder=4 if r == "band" else 3, **look[r])
        if row == "mean":
            ax.text(b0 + 0.006, y, f"{t1 - b0:+.3f}".replace("-", "−"), va="center", ha="left", fontsize=19,
                    fontweight="bold", color=red)
    ax.set_yticks(ys, [f"seed {r}" if r != "mean" else "mean" for r in rows], fontsize=16)
    for lab in ax.get_yticklabels():
        if lab.get_text() == "mean":
            lab.set_fontweight("bold")
    ax.tick_params(axis="x", labelsize=15)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("D-call F1 on the dev sites", fontsize=16)
    ax.set_ylim(-0.95, len(rows) - 0.5)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=13, markeredgewidth=2.4,
                              markerfacecolor=look[r].get("color", "none"),
                              markeredgecolor=look[r].get("edgecolor", look[r].get("color")),
                              label=f"{name[r]}\ncue {cue[r]:+.1f} %".replace("-", "−")) for r in rungs],
              loc="lower left", bbox_to_anchor=(-0.16, 1.01), fontsize=15.5, frameon=False, ncol=3, handletextpad=0.3,
              columnspacing=1.6)
    put(fig, "retrain")


def strategies(m: str = "nave") -> None:
    """SpRAy for the deck: the map of the found D-calls and one panel per cluster (mean and three typical calls).
    The chorus group is orange, the call group teal."""
    from . import gallery as g
    f = g.OUT / "spray.npz"
    C = sl.table("gallery_spray_clusters")
    if not f.exists() or C is None or m not in set(C.model):
        return
    z = np.load(f, allow_pickle=True)
    Cm = C[C.model == m].sort_values("cluster").reset_index(drop=True)
    xy, lab = z[f"{m}|xy"], z[f"{m}|cluster"]
    box = np.median(z["boxes"], 0)
    col = [ORANGE if c else TEAL for c in Cm.chorus]
    word = ["through the chorus" if c else "through the call" for c in Cm.chorus]
    fig, ax = plt.subplots(figsize=(4.4, 5.36))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    for j in range(len(Cm)):
        q = lab == j
        ax.scatter(xy[q, 0], xy[q, 1], s=62, color=col[j], alpha=0.8, lw=0)
    lo, hi = float(xy[lab >= 0, 1].min()), float(xy[lab >= 0, 1].max())
    ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))     # room above and below the dots for the two labels
    top = int(np.argmax([np.median(xy[lab == j, 1]) for j in range(len(Cm))]))
    for j in range(len(Cm)):
        ax.text(0.04, 0.972 if j == top else 0.028, word[j], transform=ax.transAxes, fontsize=15, fontweight="bold",
                color=col[j], ha="left", va="top" if j == top else "bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col[j], lw=1.6))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(sl.PALE)
    put(fig, "strategy_map")
    for j, tag in zip(range(len(Cm)), "ab"):
        fig = plt.figure(figsize=(5.0, 5.23))
        pa = fig.add_axes([0.012, 0.37, 0.976, 0.618])
        g.mean_panel(sl, pa, z[f"{m}|spec|{j}"], z[f"{m}|mean|{j}"], box, col[j], ring=15)
        for sp in pa.spines.values():
            sp.set_linewidth(3)
        axes = [pa]
        for e_i, e in enumerate(int(e) for e in z[f"{m}|ex|{j}"][:3]):
            eb = fig.add_axes([0.012 + e_i * 0.332, 0.012, 0.312, 0.33])
            g.mean_panel(sl, eb, z["spec"][e].astype(np.float32), z[f"{m}|full"][e].astype(np.float32), z["boxes"][e],
                         col[j], ring=9)
            for sp in eb.spines.values():
                sp.set_linewidth(2)
            axes.append(eb)
        for a in axes:     # the ring on the strongest point in ink, so it also shows on the orange saliency
            for ln in a.lines:
                if ln.get_marker() == "o":
                    ln.set_markeredgecolor(INK)
        put(fig, f"strategy_{tag}")


LOOK = {"bmabz": (24.0, 28.0), "d": (35.0, 95.0), "bp": (15.0, 32.0)}     # Hz, where each call type sits
OWN_NAME = {"bmabz": "Z-call", "d": "D-calls", "bp": "fin pulses"}
DECK_NAME = {"bma": "Z-call", "bmb": "Z-call", "bmz": "Z-call", "bmd": "D-call", "bpd": "fin 40 Hz", "bp20": "fin 20 Hz",
             "bp20plus": "fin 20+", "noise": "noise"}


def units(m: str = "nave", snippets: bool = True, v2: bool = False) -> None:
    """One neuron per call type: the sound it was optimised to fire on and the 9 real snippets it fires on most.
    Frames: teal (the deck's blue) for a snippet of the neuron's own call type, grey for any other. Orange marks where to look: the
    strongest sound inside the frequency band of the neuron's call type (LOOK), in the dream and in every snippet.
    With snippets=False only the dream is marked (deck_units_plain). v2 (second deck version): plain labels and the
    count of own-type snippets written above them (deck_units_v2, deck_units_plain_v2)."""
    from matplotlib.colors import to_rgb
    from . import gallery as g
    from .atlas import TYPE_CLASS
    f, fd = g.OUT / "units.npz", common.ROOT / "neurons" / "dream.npz"
    if not f.exists() or not fd.exists():
        return
    zu, zd = np.load(f, allow_pickle=True), np.load(fd)
    title = {"bmabz": "Z-call neuron", "d": "D-call neuron", "bp": "fin pulse neuron"}
    band = {"bmabz": "the 26 Hz tone", "d": "35 to 95 Hz", "bp": "15 to 32 Hz"}
    fig = plt.figure(figsize=(16.64, 4.0))
    outer = fig.add_gridspec(1, 3, wspace=0.07, left=0.045, right=0.998, top=0.80, bottom=0.02)

    def spec(ax, P, frame, lw, c, pct=(40, 99.7), mark=True):
        P = np.asarray(P, np.float32)
        lo, hi = np.percentile(P, pct)
        ext = [-g.TILE_HALF_S, g.TILE_HALF_S, 0, g.TILE_FMAX]
        ax.imshow(P, origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi, extent=ext)
        hz = np.linspace(0, g.TILE_FMAX, P.shape[0])
        rows = (hz >= LOOK[c][0]) & (hz <= LOOK[c][1])
        t0 = np.percentile(P, 88)
        A = np.zeros(P.shape + (4,), np.float32)
        A[..., :3] = to_rgb(ORANGE)
        A[..., 3] = np.where(rows[:, None], np.clip((P - t0) / max(hi - t0, 1e-6), 0, 1) ** 0.5, 0)
        if mark:
            ax.imshow(A, origin="lower", aspect="auto", extent=ext)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(frame)
            sp.set_linewidth(lw)

    for j, c in enumerate(g.CLASSES):
        key = f"{m}|{c}"
        name = str(zu[f"{key}|name"])
        inner = outer[0, j].subgridspec(3, 5, wspace=0.06, hspace=0.08)
        axd = fig.add_subplot(inner[:, :2])
        P = common.power_db(np.asarray(zd[f"wave|{m}|unit {c} {name}"], np.float64))
        t = (np.arange(P.shape[1]) - (P.shape[1] - 1) / 2) * common.GRID_HOP_S
        spec(axd, P[np.ix_(g.TILE_F, np.abs(t) <= g.TILE_HALF_S + 1e-9)], ORANGE, 3.2, c, (45, 99.7))
        axd.set_title("optimised input" if v2 else "its dream", fontsize=14, color=ORANGE, fontweight="bold", loc="left", pad=4)
        if j == 0:
            axd.set_yticks([0, 26, 50, 100])
            axd.tick_params(labelsize=13)
            axd.set_ylabel("Hz", fontsize=13)
        types = [str(t) for t in zu[f"{key}|type"]]
        for k, (th, ty) in enumerate(zip(zu[f"{key}|thumbs"], types)):
            ax = fig.add_subplot(inner[k // 3, 2 + k % 3])
            col = TEAL if TYPE_CLASS.get(ty, "noise") == c else GREY
            spec(ax, th, col, 2.6, c, mark=snippets)
            ax.text(0.04, 0.94, DECK_NAME.get(ty, ty), transform=ax.transAxes, fontsize=10.5, va="top", color=col,
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
            if k == 1:
                own = sum(TYPE_CLASS.get(x, "noise") == c for x in types)
                lab = f"top 9 real snippets: {own} {OWN_NAME[c]}" if v2 else "its top 9 real snippets"
                ax.set_title(lab, fontsize=14, color=INK, fontweight="bold", loc="center", pad=4)
        box = outer[0, j].get_position(fig)
        fig.text(box.x0, 0.925, title[c], fontsize=18, fontweight="bold", color=INK)
        fig.text(box.x1, 0.93, f"orange: {band[c]}", fontsize=13, color=sl.DARK_ORANGE, ha="right")
    put(fig, ("units" if snippets else "units_plain") + ("_v2" if v2 else ""), dpi=160)
    if snippets:
        units(m, snippets=False, v2=v2)


def _halo(lw: float = 5.0):
    from matplotlib import patheffects as pe
    return [pe.withStroke(linewidth=lw, foreground="white")]


def hero() -> None:
    """Input and output of the three models on one dev minute: four strips of the same width (the slide can show
    them one by one) and all four stacked. Z/A/B teal, D orange, fin pulse grey. The label boxes are the dataset's
    own boxes; a white edge keeps them visible on the dark 26 Hz band."""
    from matplotlib.patches import Rectangle
    from PIL import Image
    f = common.ROOT / "lecture" / "hero.npz"
    if not f.exists():
        return
    z = np.load(f)
    P, labels = z["spec"].astype(np.float32), z["labels"]
    col = {0: TEAL, 1: ORANGE, 2: GREY}
    left, right = 0.045, 0.995

    def strip(height, top, bottom):
        fig = plt.figure(figsize=(10.4, height))
        return fig, fig.add_axes([left, bottom, right - left, 1 - top - bottom])

    fig, ax = strip(2.38, 0.035, 0.035)
    nb = int(round(80 / 125 * (P.shape[0] - 1))) + 1
    lo, hi = np.percentile(P[:nb], [35, 99.6])
    ax.imshow(P[:nb], origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi, extent=[0, 60, 0, 80])
    for t0, t1, f0, f1, k in labels:
        ax.add_patch(Rectangle((max(t0, 0.15), f0), t1 - max(t0, 0.15), min(f1, 79.3) - f0, fill=False, ec=col[int(k)],
                               lw=2.2, path_effects=_halo(4.2), zorder=4))
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 80)
    ax.set_yticks([0, 26, 50, 80])
    ax.tick_params(labelsize=13)
    ax.set_xticks([])
    ax.grid(False)
    put(fig, "hero_a", dpi=250)
    for tag, m, height, top, bottom in (("b", "yolo", 1.01, 0.06, 0.10), ("c", "whalevad", 1.01, 0.06, 0.10),
                                        ("d", "nave", 1.19, 0.05, 0.25)):
        fig, ax = strip(height, top, bottom)
        for t0, t1, _, _, k in labels:
            ax.axvspan(t0, t1, color=col[int(k)], alpha=0.12, lw=0)
        T = np.asarray(z[f"track_{m}"], np.float32)
        t = np.arange(T.shape[0]) * 60.0 / T.shape[0]
        for k in (2, 1, 0):
            ax.plot(t, T[:, k], color=col[k], lw=2.2)
        for (t0, t1, _, _, k), ok in zip(labels, z[f"found_{m}"]):
            ax.scatter([max(0.5 * (t0 + t1), 0.6)], [1.12], s=85, marker="o", facecolor=col[int(k)] if ok else "white",
                       edgecolor=col[int(k)], lw=2.2, zorder=5, clip_on=False)
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 1.26)
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=13)
        ax.grid(False)
        if tag == "d":
            ax.set_xticks([0, 10, 20, 30, 40, 50, 60], ["0", "10", "20", "30", "40", "50", "60 s"])
        else:
            ax.set_xticks([])
        put(fig, f"hero_{tag}", dpi=250)
    parts = [Image.open(sl.OUT / f"deck_hero_{k}.png").convert("RGB") for k in "abcd"]
    full = Image.new("RGB", (parts[0].width, sum(q.height for q in parts)), "white")
    y = 0
    for q in parts:
        full.paste(q, (0, y))
        y += q.height
    full.save(sl.OUT / "deck_hero.png")
    common.say("deck", "hero")


def copies() -> None:
    """The same 30 s of a kerguelen2014 file and of the kerguelen2015 file its fin downsweep labels were copied to,
    one strip each (needs the dev audio). Only the fin downsweep boxes are drawn, exactly as they are in the
    annotation files, with a white edge."""
    import soundfile as sf
    from matplotlib.patches import Rectangle
    from scipy.signal import spectrogram
    from .. import paths
    lf = common.P1_TABLES / "labels_validation.parquet"
    pairs = [("top", "kerguelen2014", "2014-03-25T01-00-00_000.wav"), ("bottom", "kerguelen2015", "2015-03-12T11-00-00_000.wav")]
    if not lf.exists() or not all((paths.audio_dir("validation") / s_ / f).exists() for _, s_, f in pairs):
        return
    lab = pd.read_parquet(lf)
    t0, t1 = 2770.0, 2800.0     # the 30 s of this file pair where the 2014 boxes hold the clearest calls
    for tag, site, f in pairs:
        x, sr = sf.read(str(paths.audio_dir("validation") / site / f), dtype="float64")
        seg = x[int((t0 - 2) * sr): int((t1 + 2) * sr)]
        fr, tt, P = spectrogram(seg - seg.mean(), sr, nperseg=128, noverlap=120, nfft=256)
        L = 10 * np.log10(P + 1e-12)
        keep = (fr >= 10) & (fr <= 100)
        height = 1.52 if tag == "top" else 1.95     # shown 690 px wide on the slide
        fig = plt.figure(figsize=(6.9, height))
        bottom = 0.06 if tag == "top" else 0.27
        ax = fig.add_axes([0.085, bottom, 0.905, 0.95 - bottom])
        ax.pcolormesh(tt + t0 - 2, fr[keep], L[keep], shading="auto", cmap="Greys", vmin=np.percentile(L[keep], 25),
                      vmax=np.percentile(L[keep], 99.7), rasterized=True)
        g = lab[(lab.dataset == site) & (lab.filename == f) & (lab.fine == "bpd") & (lab.end_s > t0) & (lab.start_s < t1)]
        for r in g.itertuples():
            ax.add_patch(Rectangle((r.start_s, r.low_frequency), r.end_s - r.start_s, r.high_frequency - r.low_frequency,
                                   fill=False, lw=2.0, ec=ORANGE, path_effects=_halo(3.6), zorder=4))
        ax.set_xlim(t0, t1)
        ax.set_ylim(10, 100)
        ax.set_yticks([20, 60, 100])
        ax.tick_params(labelsize=13)
        ax.set_ylabel("Hz", fontsize=13)
        ax.grid(False)
        if tag == "top":
            ax.set_xticks([])
        else:
            ax.set_xticks(np.arange(t0, t1, 5))
            ax.set_xlabel("seconds into the file", fontsize=13, labelpad=2)
        put(fig, f"copies_{tag}", dpi=250)


def ice(v2: bool = False) -> None:
    """ICE and partial dependence of the Phase I pitch-shift probe, one panel per model in its own colour. The pitch
    of the 2019/20 calls is a band drawn over the curves with a label above it, so it stays visible where the
    curves are dense. v2 (second deck version): each panel also states how many of the probe calls the model finds
    as recorded and 1 Hz lower (column detected of probe_results), saved as deck_ice_v2."""
    import json
    f = common.P1_TABLES / "probe_results.parquet"
    if not f.exists():
        return
    P = pd.read_parquet(f)
    thr = json.loads((common.P1_TABLES / "thresholds.json").read_text())
    col = {"yolo": GREY, "whalevad": TEAL, "nave": ORANGE}
    fig, axs = plt.subplots(1, 3, figsize=(16.64, 4.5), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.80, bottom=0.17, wspace=0.07)
    for ax, m in zip(axs, ("yolo", "whalevad", "nave")):
        g = P[(P.probe == "shift") & (P.model == m) & (P.cls == "bmabz")]
        g = g.groupby(["call_id", "value"], as_index=False).peak.mean()
        for _, gg in g.groupby("call_id"):
            gg = gg.sort_values("value")
            ax.plot(gg.value, gg.peak, color=col[m], lw=0.9, alpha=0.3)
        mean = g.groupby("value").peak.mean()
        ax.plot(mean.index, mean.values, color="white", lw=6.5, zorder=3)
        ax.plot(mean.index, mean.values, color=col[m], lw=3.6, zorder=4)
        t = thr[m].get("insample_iou0.3", thr[m].get("default"))[sl.CLASSES.index("bmabz")]
        ax.axhline(t, color=INK, lw=1.3, ls=(0, (3, 2)), zorder=5)
        ax.axvspan(-0.7, -0.5, facecolor=INK, alpha=0.13, lw=0, zorder=6)
        for x in (-0.7, -0.5):
            ax.axvline(x, color=INK, lw=1.6, zorder=7)
        ax.annotate("2019/20 calls", xy=(-0.6, 1.0), xycoords=("data", "axes fraction"), xytext=(-0.2, 1.075),
                    textcoords=("data", "axes fraction"), fontsize=14, fontweight="bold", color=INK, ha="left",
                    va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=1.6, shrinkA=2, shrinkB=0),
                    annotation_clip=False)
        ax.text(2.95, t + 0.025, f"threshold {t:g}", fontsize=13, ha="right", va="bottom", color=INK, zorder=8,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))   # each model's own
        if v2:
            d = P[(P.probe == "shift") & (P.model == m) & (P.cls == "bmabz")].groupby(["value", "call_id"]).detected.max()
            n0, n1, n = int(d.loc[0.0].sum()), int(d.loc[-1.0].sum()), int(d.loc[0.0].size)
            ax.text(-2.95, 0.70, f"calls found\n0 Hz: {n0} / {n}\n\u22121 Hz: {n1} / {n}", fontsize=14,
                    va="top", ha="left", color=INK, linespacing=1.35, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.95))
        ax.set_title(sl.MODEL_NAMES[m], color=col[m], loc="left", fontsize=20, fontweight="bold", pad=30)
        ax.set_xlabel("pitch shift of the call (Hz)", fontsize=14)
        ax.tick_params(labelsize=13)
        ax.set_ylim(0, 1.02)
    axs[0].set_ylabel("score of the\nblue whale call", fontsize=14)
    put(fig, "ice_v2" if v2 else "ice", dpi=160)


def bridge() -> None:
    """Three Phase I pictures for the slide that leads from the Phase I findings to the Phase II questions: the call
    1 Hz lower, the call with a burst elsewhere in its minute, and the labelled D-calls of the hero minute."""
    from PIL import Image
    fp, fh = sl.OUT / "deck_probes.png", sl.OUT / "deck_hero_a.png"
    if not fp.exists() or not fh.exists():
        return
    P, H = Image.open(fp).convert("RGB"), Image.open(fh).convert("RGB")
    P.crop((0, 0, 1040, 480)).save(sl.OUT / "deck_bridge_1.png")
    P.crop((1530, 0, 2496, 480)).save(sl.OUT / "deck_bridge_2.png")
    H.crop((300, 12, 1402, 583)).save(sl.OUT / "deck_bridge_3.png")
    common.say("deck", "bridge")


def do_halo(lw: float):
    from .deck_options import halo
    return halo(lw)


def probes(wav: str, t0: float, call=(24.0, 30.0), burst_at: float = 8.0, edge_s: float = 24.0, out: str = "probes",
           zoom=None, edge_at: float = 20.0) -> None:
    """One real minute with a Z-call and the four Phase I probe changes applied to it (illustration, 14 to 34 Hz).
    A dashed line marks the call's pitch in every panel. The level probe scales the whole clip, noise included.
    call: where the Z-call is in the minute (s), for its pitch; burst_at: start of the 3 s burst; edge_s: how far the
    minute is rolled so the call ends at the window edge. Deck v3 uses the example window (probes_v3).
    zoom (t_a, t_b): the panels show only t_a to t_b s of the band, and the whole example window (14 to 100 Hz, labels
    as on the task slide) lies below them with that region boxed and joined to each panel (probes_v3_context). The
    burst is then the Phase I transient (0.5 s decaying noise, +30 dB over the band power of the call) starting at
    burst_at, and the minute is not rolled: the window edge is drawn at edge_at s, with what lies past it faded."""
    import soundfile as sf
    from scipy.signal import hilbert, stft
    x, sr = sf.read(wav, dtype="float64")
    c = x[int(t0 * sr):int((t0 + 60) * sr)].copy()
    c -= c.mean()
    n = len(c)
    rng = np.random.default_rng(0)
    burst = np.zeros(n)
    if zoom is None:
        b0, b1 = int(burst_at * sr), int((burst_at + 3) * sr)
        burst[b0:b1] = rng.standard_normal(b1 - b0) * c.std() * 12 * np.hanning(b1 - b0)
    else:
        from ..phase1.probes import band_power
        k = int(0.5 * sr)
        b = rng.standard_normal(k) * np.exp(-np.linspace(0, 5, k))
        bp = band_power(c[int(call[0] * sr):int(call[1] * sr)], 14.0, 34.0)
        b0 = int(burst_at * sr)
        burst[b0:b0 + k] = b * np.sqrt(bp * 10 ** 3.0 / band_power(b, 14.0, 34.0))
    down = np.real(hilbert(c) * np.exp(2j * np.pi * -1.0 * np.arange(n) / sr))
    edged = c if zoom is not None else np.roll(c, int(edge_s * sr))
    variants = [("as recorded", c, None), ("−1 Hz", down, "pitch"), ("+20 dB, whole clip", c * 10.0, "level"),
                ("burst 20 s away", c + burst, "burst"), ("at the window edge", edged, "edge")]

    def spec(v):
        f, t, Z = stft(v, sr, nperseg=1024, noverlap=1024 - 50, boundary=None, padded=False)
        P = 10 * np.log10(np.abs(Z) ** 2 + 1e-20)
        m = (f >= 14) & (f <= 34)
        return f[m], t, P[m]

    f, t, P0 = spec(c)
    ref = np.median(P0)
    pk = f[np.argmax(P0[:, (t > call[0]) & (t < call[1])].mean(1))]
    if zoom is not None:
        fig, axes = _probe_context(zoom)
    else:
        fig, axes = plt.subplots(1, 5, figsize=(16.64, 3.5), gridspec_kw={"wspace": 0.06, "left": 0.06, "right": 0.995,
                                                                          "top": 0.84, "bottom": 0.03})
    for i, (ax, (name, v, kind)) in enumerate(zip(axes, variants)):
        f, t, P = spec(v)
        ax.imshow(P, origin="lower", aspect="auto", cmap="Greys", vmin=ref + 3, vmax=ref + 36,
                  extent=[t[0], t[-1], f[0], f[-1]], interpolation="bilinear")
        ax.set_title(name, fontsize=19, fontweight="bold", color=sl.INK if i == 0 else sl.ORANGE, pad=8)
        if zoom is None:
            ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("#C9CED3")
            s.set_linewidth(1.2)
        ax.axhline(pk, color=TEAL, lw=PITCH_LW, ls=(0, (5, 4)), zorder=3, path_effects=do_halo(4.5))
        if zoom is not None:
            ax.set_xlim(*zoom)
        if kind == "edge" and zoom is None:
            ax.axvline(t[-1] - 0.3, color=sl.ORANGE, lw=3)
        elif kind == "edge":
            ax.axvspan(edge_at, zoom[1], facecolor="white", alpha=0.75, lw=0, zorder=4)
            ax.axvline(edge_at, color=sl.ORANGE, lw=3, zorder=5)
    axes[0].set_yticks([20, round(float(pk))], ["20 Hz", f"{pk:.0f} Hz"], fontsize=18, color=sl.GREY)
    axes[0].tick_params(length=3, color="#C9CED3")
    put(fig, out, dpi=150)


def _probe_context(zoom):
    """Figure for probes(zoom=...): the row of five panels on top, the example window below them with the zoomed
    region (zoom s, 14 to 34 Hz) boxed, and one line from that box to each panel. Returns the figure and the panels."""
    from matplotlib.patches import ConnectionPatch, Rectangle

    from . import deck_options as do
    sp, lab, _ = do.example_tables()
    fr, tt, P = sp
    fig = plt.figure(figsize=(16.64, 6.4))
    L, R, gap = 0.06, 0.995, 0.06
    w = (R - L) / (5 + 4 * gap)
    axes = [fig.add_axes([L + i * w * (1 + gap), 0.52, w, 0.38]) for i in range(5)]
    low = fig.add_axes([L, 0.075, R - L, 0.29])
    band = (fr >= 14) & (fr <= 100)   # contrast from 14 to 100 Hz as before; shown from 10 Hz so no box bottom is cut off
    do.show_spec(low, fr, tt, P, 10, 100, lim=np.percentile(P[band], (35, 99.6)))
    for r in lab.itertuples():
        a0, a1, f0, f1 = do.shown_box(r)
        low.add_patch(Rectangle((a0, f0), a1 - a0, f1 - f0, fill=False, ec=do.CLS_COL[r.cls], lw=BOX_LW,
                                path_effects=do.halo(BOX_LW + 3.0), zorder=4))
    a, b = zoom
    # the dashed box marks the zoomed region (a to b s, 14 to 34 Hz) with a margin, so it does not lie on top of the
    # label boxes' edges (the Z-call box starts at 2.6 s and 14.6 Hz, the fin pulse boxes reach down to 13.2 Hz and to
    # 34.8 s)
    x0, x1, y0, y1 = a - 0.7, b + 1.2, 11.2, 34.8
    low.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=ZOOM, lw=4.0, ls=(0, (5, 3)), zorder=6,
                            path_effects=do.halo(7.5)))
    ticks = [t for t in (10, 20, 30, 40, 50) if a < t < b]
    for ax in axes:
        ax.set_xticks(ticks, [f"{t} s" for t in ticks], fontsize=15, color=sl.GREY)
        ax.tick_params(axis="x", length=4, color="#C9CED3", pad=3)
    ox, oy = (x0 + x1) / 2, y1
    o = low.transData.transform((ox, oy))
    top = low.transData.transform((0, 100.0))[1]
    for ax in axes:
        q = (ax.get_position().x0 + ax.get_position().width / 2, 0.52 - 0.055)
        p = fig.transFigure.transform(q)
        ix = low.transData.inverted().transform((o[0] + (p[0] - o[0]) * (top - o[1]) / (p[1] - o[1]), top))[0]
        low.plot([ox, ix], [oy, 100.0], color=ZOOM, lw=2.2, alpha=0.7, zorder=3.5, clip_on=False)
        fig.add_artist(ConnectionPatch(xyA=(ix, 100.0), coordsA=low.transData, xyB=q, coordsB="figure fraction",
                                       color=ZOOM, lw=2.6, zorder=7))
    low.set_xticks(range(0, 61, 10), [f"{t} s" for t in range(0, 61, 10)], fontsize=15, color=sl.GREY)
    low.get_xticklabels()[0].set_ha("left")
    low.get_xticklabels()[-1].set_ha("right")
    low.tick_params(axis="x", length=4, color="#C9CED3", pad=3)
    low.set_yticks([26, 50, 80], ["26 Hz", "50", "80"], fontsize=16, color=sl.GREY)
    low.tick_params(axis="y", length=3, color="#C9CED3")
    low.set_ylabel("example minute", fontsize=16, color=sl.GREY)
    return fig, axes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all", choices=["all", "saliency", "misses", "retrain", "strategies", "units",
                                                               "ice", "hero", "copies", "bridge", "probes", "v2", "v3"])
    ap.add_argument("wav", nargs="?")
    ap.add_argument("t0", nargs="?", type=float, default=754.3)
    a = ap.parse_args()
    if a.what == "probes":
        if not a.wav:
            ap.error("probes needs the wav file")
        probes(a.wav, a.t0)
        return
    if a.what == "v3":
        from .deck_options import EXAMPLE
        from .. import paths
        site, fn, t0 = EXAMPLE
        wav = str(paths.audio_dir("validation") / site / fn)
        probes(wav, t0, call=(4.0, 18.0), burst_at=36.0, edge_s=41.0, out="probes_v3")
        probes(wav, t0, call=(4.0, 18.0), burst_at=30.8, out="probes_v3_context", zoom=(2.0, 34.0), edge_at=20.0)
        return
    if a.what == "v2":
        units(v2=True)
        ice(v2=True)
        return
    for name, fn in (("saliency", saliency), ("misses", misses), ("retrain", retrain), ("strategies", strategies),
                     ("units", units), ("ice", ice), ("hero", hero), ("copies", copies), ("bridge", bridge)):
        if a.what in ("all", name):
            fn()


if __name__ == "__main__":
    main()
