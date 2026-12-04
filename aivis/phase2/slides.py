"""Slide figures for the final presentation: one message per figure, findings written onto the plot.

    python -m aivis.phase2.slides            # all, to results/phase2/slides
    python -m aivis.phase2.slides --only 1 4

Built from the Phase II tables (outputs/phase2/tables) and outputs/phase2/norm/example.npz; the analysis figures
with all panels stay in results/phase2/figures. The slide title carries the takeaway; the figure carries the
evidence and short annotations. Colours as on the Phase I slides (YOLO grey, Whale-VAD teal, NAVE orange).

    1  pitch_window     NAVE's pitch window over training, against the pitch of its training calls (W14 to W19)
    2  stimuli          real call, played backwards, pure tone: what each model still detects (W26)
    3  faint            where the calls all NAVE seeds miss sit on NAVE's loudness curve (W24)
    4  context_example  one fin whale pulse: original, louder surroundings, louder with NAVE's averages frozen (W35)
    5  context_reach    how far a loud stretch reaches, and whether freezing the normalisation helps (W35, W38)
    6  nave_parts       which parts of NAVE stay switched on during training (W28)
    7  wvad_units       the 10 Whale-VAD units that carry its fin whale output (W29 to W31)
    8  fa_atlas         what NAVE mistakes for a whale: its false alarms clustered, with examples (W40, fig 17a)
    9  unit_atlas       the 8 dev items each Whale-VAD fin whale unit responds to most (W41, fig 17b)
   10  nave_channels    the same for the 6 most class-specific NAVE block 1 channels (W41)
   11  type_structure   how the call types group at each depth (W42, fig 17c)
   12  training_paths   the 10 NAVE training runs as paths through their behaviour (W43, fig 17d)
   13  fa_average       hits, false alarms and random stretches averaged per class (W44, slide 8_fa_average)
   14  ice              ICE and PD plots of the pitch shift and SNR probes (lecture 4)
   15  shap             SHAP: what decides whether NAVE finds a dev call (W45, lecture 4)
   16  neurons          neurons picked per call type, lighting up in three real recordings (W46)
   17  dream            feature visualisation: what each output and neuron wants to hear (W47)
   18  saliency         where the D score reacts (saliency) and what taking the 26 Hz band away does (W48, lecture 5)
   19  tcav             concept test: which concepts each output depends on, layer by layer (W49, lecture 5)
   20  tree             three-level surrogate trees: when NAVE misses a call (W50, lecture 4)
   21  neighbours       NAVE's most confident false alarms next to their nearest training items (W51, lecture 5)
   22  depth            UMAP projections through the layers, aligned (W52, lecture 3)
   23  yolo             YOLO and the 26 Hz band: Grad-CAM, saliency, interventions (W53; file 18b_yolo)
   24  misses           where the models look on missed D-calls, and whether they agree (W55)
   25  frontend         Grad-CAM at the front end against the input gradient (W55, exploratory; file 24b_frontend)
   26  hero             talk: input-output example on one 60 s recording (file 0_hero)
   27  saliency talk    talk: the chorus slide in one view (file 18t_saliency_talk)
   28  misses talk      talk: the missed D-calls in one view (file 24t_misses_talk)
   29  summary          talk: three models x call / context / failures (file 9_summary)
   30  gallery          lab-style views: snippet mosaic, D-call strategies (SpRAy), neurons with their top
                        snippets (W56, W57; files g1 to g3, from aivis.phase2.gallery)
   31  shortcut         the chorus cue: drift, training data, seeds and epochs, cost, reach (W58 to W62; files sc1
                        to sc5, from aivis.phase2.shortcut) and the test-time fix (W63, sc6_fix, aivis.phase2.fix)
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap   # noqa: E402
from matplotlib.gridspec import GridSpec   # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle   # noqa: E402

from . import common   # noqa: E402
from .common import CLASSES, COLOURS, MODEL_NAMES, say   # noqa: E402

OUT = common.RESULTS / "slides"
TEAL, ORANGE, INK, GREY, MID, LIGHT, GRID, PALE, TINT = ("#026E97", "#E8702A", "#1F2327", "#5B6770", "#8A949C",
                                                       "#F1F3F5", "#E3E7EA", "#C9D0D5", "#E8F2F6")
DARK_ORANGE, SPEC_BG = "#8A3A0C", "#14181C"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.edgecolor": PALE, "axes.labelcolor": GREY,
                     "axes.labelsize": 14, "xtick.color": GREY, "ytick.color": GREY, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "text.color": INK, "axes.titlesize": 16, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
                     "legend.fontsize": 13, "figure.dpi": 100})
W, H = 13.0, 6.2


def table(name: str) -> pd.DataFrame | None:
    f = common.TABLES / f"{name}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def save(fig, name: str, figure: str | None = None) -> None:
    """To results/phase2/slides; with figure also to results/phase2/figures under that name."""
    common.ensure(OUT)
    targets = [OUT / name] + ([common.FIGURES / figure] if figure else [])
    for t in targets:
        common.ensure(t.parent)
        fig.savefig(t.with_suffix(".png"), dpi=200, bbox_inches="tight", facecolor="white")
        fig.savefig(t.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    say("slides", name)


def note(ax, x, y, text, xy=None, color=INK, size=14, ha="left", va="center", weight="bold", **kw):
    """A callout, with an arrow to xy if given (data coordinates)."""
    arrow = None if xy is None else dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=4, shrinkB=4,
                                         connectionstyle=kw.pop("conn", "arc3,rad=0.15"))
    ax.annotate(text, xy=xy if xy is not None else (x, y), xytext=(x, y), color=color, fontsize=size, ha=ha, va=va,
                fontweight=weight, arrowprops=arrow, annotation_clip=False, **kw)


# =============================================================================== 1 pitch window

def s1_pitch_window():
    P, Z, Wn = table("epochs_probes"), table("train_zcall_pitch"), table("train_zcall_window")
    win = table("epochs_window")
    if P is None or Z is None:
        return
    dev_hz = float(Wn.dev_hz.iloc[0]) if Wn is not None else 26.0
    s = P[(P.probe == "shift") & (P.cls == "bmabz")]
    det = s.groupby(["variant", "epoch", "value"]).detected.mean()
    fig = plt.figure(figsize=(W, H + 0.6))
    gs = GridSpec(2, 1, height_ratios=[1, 0.42], hspace=0.08, figure=fig)
    ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    cmap = LinearSegmentedColormap.from_list("ep", ["#F9D9C4", ORANGE, DARK_ORANGE])
    epochs = [2, 3, 5, 10, 20, 40]
    for k, e in enumerate(epochs):
        if ("base", e) not in det.index.droplevel(2):
            continue
        c = det.loc[("base", e)]
        ax.plot(dev_hz + c.index, c.values, color=cmap(k / (len(epochs) - 1)), lw=3 if e == 40 else 2.2, zorder=3)
    lx = ax.inset_axes([0.45, 0.885, 0.14, 0.04])
    lx.imshow(np.linspace(0, 1, 50)[None], aspect="auto", cmap=cmap)
    lx.set_xticks([0, 49], ["epoch 2", "40"])
    lx.set_yticks([])
    lx.tick_params(length=0, labelsize=12, colors=INK)
    for sp in lx.spines.values():
        sp.set_visible(False)
    lx.grid(False)
    lx.set_title("NAVE as trained", fontsize=12, color=DARK_ORANGE, loc="center", pad=3)
    if ("aug", 40) in det.index.droplevel(2):
        c = det.loc[("aug", 40)]
        ax.plot(dev_hz + c.index, c.values, color=GREY, lw=2.2, ls=(0, (4, 2)), zorder=2)
        note(ax, dev_hz + 3.0, 1.2, "trained with pitch-shifted\ncalls: twice as wide", color=GREY, size=12,
             weight="normal", ha="right", va="top")
    if win is not None:
        wb = win[win.variant == "base"].groupby("epoch").width.mean()
        note(ax, dev_hz - 3.0, 1.2, f"the window widens while NAVE learns:\n{wb.get(2, np.nan):.1f} Hz (epoch 2) "
             f"to {wb.loc[3:8].max():.1f} Hz (epoch 5),\nthen {wb.get(40, np.nan):.1f} Hz at the end", size=13,
             va="top", weight="normal")
    eval_lo, eval_hi = 25.3, 25.5
    for a in (ax, bx):
        a.axvspan(eval_lo, eval_hi, color=TINT, zorder=0, lw=0)
    ax.set_ylabel("Z-calls found")
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    tr = Z[Z.split == "train"].hz
    bins = np.arange(dev_hz - 3.05, dev_hz + 3.1, 0.1)
    bx.hist(tr, bins=bins, color=TEAL, alpha=0.85, lw=0)
    bx.set_ylabel("training\ncalls")
    bx.set_xlabel("Z-call pitch (Hz); upper panel: dev probe calls (26 Hz) shifted to this pitch")
    inside = ((tr > dev_hz - 0.6) & (tr < dev_hz + 1.0)).mean()
    note(bx, dev_hz + 0.9, bx.get_ylim()[1] * 0.72, f"{inside:.0%} of the training Z-calls sit\ninside NAVE's window",
         color=TEAL, size=13, weight="bold")
    note(bx, 27.6, bx.get_ylim()[1] * 0.3, "Kerguelen 2005", color=GREY, size=12, weight="normal")
    note(bx, eval_lo - 0.05, bx.get_ylim()[1] * 0.6, "2019/20 Z-calls\n(eval years)", color=TEAL, size=13,
         ha="right", va="center")
    for a in (ax, bx):
        a.set_xlim(dev_hz - 3.05, dev_hz + 3.05)
    ax.tick_params(labelbottom=False)
    save(fig, "1_pitch_window")


# =============================================================================== 2 stimuli

def glyph(ax, cls: str, variant: str, colour: str) -> None:
    """A schematic spectrogram of a stimulus (time 0 to 1, frequency in Hz)."""
    ax.set_facecolor(SPEC_BG)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    t = np.linspace(0, 1, 200)
    if cls == "bmabz":
        f = np.interp(t, [0, 0.45, 0.6, 1], [27.5, 27.5, 19, 19])
        lim = (12, 34)
    elif cls == "d":
        f = np.interp(t, [0, 0.15, 0.85, 1], [np.nan, 95, 40, np.nan])
        lim = (20, 110)
    else:
        f = np.interp(t, [0, 0.4, 0.6, 1], [np.nan, 26, 16, np.nan])
        lim = (8, 34)
    if variant == "reversed":
        f = f[::-1]
    if variant == "tone":
        pitch = {"bmabz": 26, "d": 58, "bp": 20}[cls]
        f = np.where(np.isnan(np.interp(t, t, f)), np.nan, pitch) if cls != "bmabz" else np.full_like(t, pitch)
    ax.plot(t, f, color=colour, lw=4, solid_capstyle="round")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(*lim)


def s2_stimuli():
    S = table("stimuli_rates")
    if S is None:
        return
    s = S[S.offset == 0].pivot_table(index=["cls", "variant"], columns="model", values="detected")
    rows = [("bmabz", "Z-call\n(blue whale)"), ("d", "D-call\n(blue whale)"), ("bp", "20 Hz pulse\n(fin whale)")]
    cols = [("paste", "real call"), ("reversed", "played backwards"), ("tone", "pure tone at its pitch")]
    fig = plt.figure(figsize=(W, H + 0.4))
    gs = GridSpec(len(rows), len(cols), figure=fig, hspace=0.18, wspace=0.08, left=0.15, right=0.98, top=0.88,
                  bottom=0.03)
    for j, (_, name) in enumerate(cols):
        fig.text(0.15 + (j + 0.5) * (0.83 / len(cols)), 0.93, name, ha="center", fontsize=16, fontweight="bold")
    for i, (cls, cname) in enumerate(rows):
        fig.text(0.135, 0.88 - (i + 0.5) * (0.85 / len(rows)), cname, ha="right", va="center", fontsize=15,
                 fontweight="bold")
        real = s.loc[(cls, "paste"), "nave"]
        for j, (v, _) in enumerate(cols):
            cell = fig.add_subplot(gs[i, j])
            cell.axis("off")
            val = {m: s.loc[(cls, v), m] for m in ("nave", "whalevad", "yolo")}
            keep = val["nave"] / real if real > 0 else np.nan
            face = "#FDEBDD" if keep >= 0.8 else ("#F3F5F6" if keep >= 0.3 else "white")
            cell.add_patch(FancyBboxPatch((0.01, 0.03), 0.98, 0.94, boxstyle="round,pad=0,rounding_size=0.04",
                                          transform=cell.transAxes, facecolor=face, edgecolor=PALE, lw=1))
            g = cell.inset_axes([0.05, 0.14, 0.36, 0.72])
            glyph(g, cls, v, "#FFD27A" if v == "tone" else "#F5F5F5")
            cell.text(0.47, 0.62, f"{val['nave']:.0%}", transform=cell.transAxes, fontsize=30, fontweight="bold",
                      color=ORANGE, va="center")
            cell.text(0.47, 0.32, f"Whale-VAD {val['whalevad']:.0%}", transform=cell.transAxes, fontsize=12,
                      color=COLOURS["whalevad"], va="center")
            cell.text(0.47, 0.15, f"YOLO {val['yolo']:.0%}", transform=cell.transAxes, fontsize=12, color=GREY,
                      va="center")
            cell.text(0.47, 0.84, "NAVE finds", transform=cell.transAxes, fontsize=11, color=GREY, va="center")
    fig.text(0.15, 0.005, "Probe calls pasted into call-free noise; share detected at the Phase I thresholds. "
             "Shaded: NAVE finds at least 80 % as many as the real call.", fontsize=11, color=GREY)
    save(fig, "2_stimuli")


# =============================================================================== 3 faint

def s3_faint():
    C, Sm = table("faint_curves"), table("faint_summary")
    if C is None or Sm is None:
        return
    fig = plt.figure(figsize=(W, H))
    gs = GridSpec(1, 2, width_ratios=[1.25, 1], wspace=0.12, figure=fig)
    ax = fig.add_subplot(gs[0])
    names = {"bmabz": "Z-call", "d": "D-call", "bp": "fin pulse"}
    cc = {"bmabz": "#2E7D32", "d": "#C62828", "bp": "#3F51B5"}
    grp = "missed by all 5 NAVE seeds"
    from matplotlib.lines import Line2D
    for c in ("bmabz", "d", "bp"):
        g = C[(C.model == "nave") & (C.cls == c)].sort_values("snr_db")
        ax.plot(g.snr_db, g.detection, color=cc[c], lw=2.6)
        pts = {}
        for group, mk in (("all labels", "o"), (grp, "X")):
            r = Sm[(Sm.model == "nave") & (Sm.cls == c) & (Sm.group == group)]
            if len(r):
                x = float(r.median_snr_call_db.iloc[0])
                pts[group] = (x, float(np.interp(x, g.snr_db, g.detection)))
                ax.scatter(*pts[group], s=170 if mk == "X" else 120, marker=mk, color=cc[c], edgecolor="white",
                           lw=1.5, zorder=4)
        if len(pts) == 2:
            ax.annotate("", xy=pts[grp], xytext=pts["all labels"], zorder=5,
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, shrinkA=9, shrinkB=9))
    hs = [Line2D([], [], color=cc[c], lw=2.6) for c in ("bmabz", "d", "bp")] + [
        Line2D([], [], color=GREY, marker="o", ls="", ms=10), Line2D([], [], color=GREY, marker="X", ls="", ms=11)]
    ax.legend(hs, [names[c] for c in ("bmabz", "d", "bp")] + ["typical call (median)", "call all 5 seeds miss"],
              loc="upper left", fontsize=13)
    note(ax, 3.5, 0.13, "missed calls are quieter:\nthey slide down the curve", size=13, weight="normal",
         color=INK)
    ax.set_xlabel("call loudness over the noise (dB)")
    ax.set_ylabel("NAVE finds a pasted call")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylim(0, 1.02)
    ax.set_title("How loud does a call have to be?")
    bx = fig.add_subplot(gs[1])
    bx.axis("off")
    bx.set_title("Of 100 calls all seeds miss ...")
    for k, c in enumerate(("bmabz", "d", "bp")):
        r = Sm[(Sm.model == "nave") & (Sm.cls == c) & (Sm.group == grp)]
        if not len(r):
            continue
        faint = int(round(100 * (1 - float(r.predicted.iloc[0]))))
        y0 = 0.68 - k * 0.33
        for q in range(100):
            col, row = q % 20, q // 20
            colour = PALE if q < faint else cc[c]
            bx.add_patch(Rectangle((0.02 + col * 0.034, y0 + (4 - row) * 0.052), 0.028, 0.043, color=colour,
                                   transform=bx.transAxes, lw=0))
        bx.text(0.02, y0 + 0.285, f"{names[c]}: {faint} too quiet for NAVE", transform=bx.transAxes, fontsize=14,
                fontweight="bold", color=cc[c], va="center")
        bx.text(0.72, y0 + 0.08, f"{100 - faint} loud enough:\nanother reason", transform=bx.transAxes, fontsize=13,
                color=cc[c], va="center")
    bx.text(0.02, -0.04, "grey: quiet enough that NAVE's curve predicts a miss;  coloured: loud enough to be found",
            transform=bx.transAxes, fontsize=11, color=GREY)
    save(fig, "3_faint")


# =============================================================================== 4 context example

def s4_context_example():
    f = common.ROOT / "norm" / "example.npz"
    F = table("norm_freeze")
    if not f.exists() or F is None:
        return
    z = np.load(f, allow_pickle=False)
    t0, t1, f0, f1 = (float(z[k]) for k in ("t0", "t1", "f0", "f1"))
    eid = str(z["event_id"])
    r = F[(F.event_id.astype(str) == eid) & (F.model == "nave") & (F.level_db == 10.0)].set_index("variant")
    sc = {"orig": float(r.score_orig.iloc[0]), "loud": float(r.loc["normal", "score"]),
          "frozen": float(r.loc["input+global", "score"])}
    thr = 0.3
    lo_t, hi_t = max(0, t0 - 8), min(60, t1 + 8)
    fig = plt.figure(figsize=(W, H + 0.5))
    gs = GridSpec(2, 3, height_ratios=[1, 0.8], hspace=0.12, wspace=0.06, figure=fig)
    vmin, vmax = np.percentile(z["spec_orig"], [35, 99.5])
    panels = [("orig", "spec_orig", "Original recording"), ("loud", "spec_loud", "Surroundings 10 dB louder"),
              ("frozen", "spec_loud", "Same input, NAVE's 60 s\naverages taken from the original")]
    hop = common.FRAME_HOP_S
    for j, (k, spec, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(z[spec], origin="lower", aspect="auto", cmap="Greys", vmin=vmin, vmax=vmax, extent=[0, 60, 0, 125])
        ax.add_patch(Rectangle((t0 - 0.3, 12), t1 - t0 + 0.6, 30, fill=False, ec=ORANGE, lw=2.5))
        ax.set_xlim(lo_t, hi_t)
        ax.set_ylim(0, 80)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_title(title, fontsize=14)
        if j == 0:
            ax.set_ylabel("Hz")
            ax.text(t1 + 0.8, 44, "fin whale pulse", color=ORANGE, fontsize=12, fontweight="bold")
        else:
            ax.set_yticks([])
            for x in (t0 - 1, t1 + 1):
                ax.axvline(x, color=TEAL, lw=1.5, ls=(0, (3, 2)))
            ax.text((t0 + t1) / 2, 74, "untouched", color=TEAL, fontsize=11, ha="center", fontweight="bold")
            ax.text(lo_t + 0.4, 74, "+10 dB", color=TEAL, fontsize=12, fontweight="bold")
            ax.text(hi_t - 0.4, 74, "+10 dB", color=TEAL, fontsize=12, fontweight="bold", ha="right")
        if j == 2:
            ax.text(0.5, 0.06, "frozen inside the network", transform=ax.transAxes, ha="center", color="white",
                    fontsize=12, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc=ORANGE, ec="none"))
        bx = fig.add_subplot(gs[1, j])
        y = z[f"trace_nave_{k}"]
        t = np.arange(len(y)) * hop
        bx.fill_between(t, 0, y, color=ORANGE, alpha=0.25, lw=0)
        bx.plot(t, y, color=ORANGE, lw=2)
        bx.axhline(thr, color=INK, lw=1, ls=(0, (3, 2)))
        bx.axvspan(t0, t1, color=TINT, zorder=0)
        bx.set_xlim(lo_t, hi_t)
        bx.set_ylim(0, 1.05)
        found = sc[k] >= thr
        bx.text(0.03, 0.9, f"score {sc[k]:.2f}", transform=bx.transAxes, fontsize=20, fontweight="bold",
                color=ORANGE if found else GREY, va="top")
        bx.text(0.03, 0.62, "found" if found else "missed", transform=bx.transAxes, fontsize=15, fontweight="bold",
                color=INK if found else "#C62828", va="top")
        bx.set_xlabel("s")
        if j == 0:
            bx.set_ylabel("NAVE fin whale score")
            bx.text(lo_t + 0.3, thr + 0.03, "threshold", fontsize=11, color=INK)
        else:
            bx.set_yticklabels([])
    save(fig, "4_context_example")


# =============================================================================== 5 context reach

def s5_context_reach():
    D, F = table("level_distance"), table("norm_freeze")
    if D is None or F is None:
        return
    fig = plt.figure(figsize=(W, H))
    gs = GridSpec(1, 2, width_ratios=[1.25, 1], wspace=0.3, figure=fig)
    ax = fig.add_subplot(gs[0])
    released = {"nave": 60.0, "whalevad": 30.0, "yolo": 30.0}
    for m in ("yolo", "whalevad", "nave"):
        g = D[(D.model == m) & (D.tile_s == released[m])].groupby("d").retention.median()
        ax.plot(g.index, g.values, color=COLOURS[m], lw=3, marker="o", ms=8)
        ax.text(16.6, g.values[-1] + (-0.035 if m == "yolo" else 0.0), MODEL_NAMES[m], color=COLOURS[m],
                fontsize=14, fontweight="bold", va="center")
    g = D[(D.model == "nave") & (D.tile_s == 15.0)].groupby("d").retention.median()
    ax.plot(g.index, g.values, color=ORANGE, lw=2, ls=(0, (1, 1.5)), marker="o", ms=5)
    note(ax, 9.2, 0.52, "NAVE cut into 15 s pieces:\nreach ends with the piece", color=ORANGE, size=12,
         weight="normal", xy=(4.1, 0.63), conn="arc3,rad=0.2")
    n8 = D[(D.model == "nave") & (D.tile_s == 60.0) & (D.d == 16.0)].retention.median()
    note(ax, 7.0, 0.74, "NAVE still loses at 16 s:\nanything inside its 60 s window counts", color=DARK_ORANGE,
         size=13, xy=(16, n8 - 0.01), conn="arc3,rad=0.2")
    note(ax, 5.5, 1.06, "Whale-VAD and YOLO forget a loud stretch within a few seconds", color=GREY, size=12,
         weight="normal")
    ax.set_xticks([2, 4, 8, 16])
    ax.set_xlim(1, 19)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("gap between a 10 s loud stretch and the call (s)")
    ax.set_ylabel("score kept (median of hits)")
    ax.set_title("How far does a loud stretch reach?")
    bx = fig.add_subplot(gs[1])
    t = F[F.level_db == 10.0].groupby(["model", "variant"]).retention.median()
    rows = [("yolo", ["normal", "input"]), ("whalevad", ["normal", "input"]), ("nave", ["normal", "input", "input+global"])]
    from matplotlib.lines import Line2D
    for i, (m, vs) in enumerate(rows):
        y = 2 - i
        xs = [t.get((m, v), np.nan) for v in vs]
        bx.plot([min(xs), max(xs)], [y, y], color=PALE, lw=6, solid_capstyle="round", zorder=1)
        for v, x in zip(vs, xs):
            if v == "normal":
                bx.scatter(x, y, s=420, facecolor="white", edgecolor=COLOURS[m], lw=2.5, zorder=2)
                bx.text(x, y - 0.38, f"{x:.0%}", ha="center", fontsize=12, color=COLOURS[m])
            elif v == "input":
                bx.scatter(x, y, s=150, color=COLOURS[m], zorder=3)
                bx.text(x, y + 0.26, f"{x:.0%}", ha="center", fontsize=12, color=COLOURS[m], fontweight="bold")
            else:
                bx.scatter(x, y, s=260, marker="D", color=DARK_ORANGE, zorder=3)
                bx.text(x, y + 0.26, f"{x:.0%}", ha="center", fontsize=12, color=DARK_ORANGE, fontweight="bold")
        bx.text(-0.04, y, MODEL_NAMES[m], ha="right", va="center", fontsize=14, fontweight="bold", color=COLOURS[m])
    note(bx, 0.42, 1.55, "freezing the input normalisation\nchanges little: the loss is learned", size=12,
         color=GREY, weight="normal")
    note(bx, 1.02, -0.85, "NAVE recovers once its two\n60 s averages are frozen", size=12, color=DARK_ORANGE,
         ha="right", weight="bold")
    bx.set_xlim(0, 1.05)
    bx.set_ylim(-1.9, 2.7)
    bx.set_yticks([])
    bx.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    bx.set_xlabel("score kept with surroundings 10 dB louder")
    bx.set_title("Learned, or built into the input?")
    bx.spines["left"].set_visible(False)
    hs = [Line2D([], [], marker="o", ls="", ms=14, mfc="white", mec=GREY, mew=2),
          Line2D([], [], marker="o", ls="", ms=9, color=GREY),
          Line2D([], [], marker="D", ls="", ms=10, color=DARK_ORANGE)]
    bx.legend(hs, ["as trained", "input normalisation frozen", "NAVE's 60 s averages also frozen"], loc="lower left",
              fontsize=11, bbox_to_anchor=(0, -0.02))
    save(fig, "5_context_reach")


# =============================================================================== 6 NAVE parts

def s6_nave_parts():
    Wt, Off = table("nave_weights"), table("nave_weights_first_off")
    if Wt is None:
        return
    from matplotlib.colors import LogNorm
    b = Wt[(Wt.source == "base")]
    seed = 666 if 666 in set(b.seed) else sorted(set(b.seed))[0]
    b = b[b.seed == seed]
    parts = [("attn_gain", "attention"), ("ffn1_in", "feed-forward 1"), ("ffn2_in", "feed-forward 2"),
             ("conv_dw", "convolution")]
    rows, labels = [], []
    for blk in sorted(b.block.unique()):
        g = b[b.block == blk].sort_values("epoch").set_index("epoch")
        for col, name in parts:
            v = g[col].to_numpy(dtype=float)
            rows.append(v / v[0] if v[0] > 0 else v)
            labels.append(f"block {blk}  {name}")
    M = np.vstack(rows)
    epochs = sorted(b.epoch.unique())
    fig, ax = plt.subplots(figsize=(W, H))
    cmap = LinearSegmentedColormap.from_list("on", ["#FFFFFF", "#BFE0EC", TEAL, "#01384D"])
    im = ax.imshow(np.clip(M, 1e-3, 1), aspect="auto", cmap=cmap, norm=LogNorm(1e-3, 1), interpolation="nearest",
                   extent=[epochs[0] - 0.5, epochs[-1] + 0.5, len(rows) - 0.5, -0.5])
    for i, j in zip(*np.nonzero(M < 1e-3)):
        ax.add_patch(Rectangle((epochs[j] - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", ec="#E3B9A0", lw=0))
    ax.set_yticks(range(len(rows)), labels, fontsize=11)
    for k in range(1, 4):
        ax.axhline(k * 4 - 0.5, color=INK, lw=1.2)
    ax.grid(False)
    ax.set_xlabel("training epoch")
    rel = Wt[(Wt.source == "released")]
    if len(rel):
        e = int(rel.epoch.iloc[0])
        ax.axvline(e, color=ORANGE, lw=2, ls=(0, (4, 2)))
        ax.text(e, -0.75, "released checkpoint", color=ORANGE, fontsize=12, fontweight="bold", va="bottom",
                ha="center")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, ticks=[1e-3, 1e-2, 1e-1, 1])
    cb.ax.set_yticklabels(["0.1 %", "1 %", "10 %", "100 %"])
    cb.set_label("size of the part's weights, relative to epoch 1", fontsize=12)
    cb.outline.set_visible(False)
    ffn, att = "", ""
    if Off is not None:
        o = Off[Off.seed == seed]
        f = o[o.part.str.startswith("ffn")].first_off.dropna()
        at = o[(o.part == "attn_gain") & (o.block > 1)].first_off.dropna()
        ffn = f" by epoch {int(f.max())}" if len(f) else ""
        att = f" by epoch {int(at.max())}" if len(at) else ""
    box = dict(boxstyle="round,pad=0.35", fc="white", ec=PALE, alpha=0.95)
    ax.text(30, 1.5, f"feed-forward layers switched off{ffn}", ha="center", va="center", fontsize=14,
            fontweight="bold", color=DARK_ORANGE, bbox=box)
    ax.text(30, 8.0, f"attention of blocks 2 to 4 off{att}", ha="center", va="center", fontsize=14,
            fontweight="bold", color=DARK_ORANGE, bbox=box)
    ax.text(30, 11.0, "convolutions and block 1 attention stay on", ha="center", va="center", fontsize=14,
            fontweight="bold", color=TEAL, bbox=box)
    fig.text(0.12, -0.02, f"seed {seed}; hatched: below 0.1 % of epoch 1. Feed-forward layers are zero in all 10 "
             "checkpoints, the attention of blocks 2 to 4 in 7 of 10: NAVE runs as a CNN with one attention layer.",
             fontsize=11, color=GREY)
    save(fig, "6_nave_parts")


# =============================================================================== 7 Whale-VAD units

def s7_wvad_units():
    U, A = table("wvad_units"), table("wvad_ablate")
    if U is None or A is None:
        return
    import torch
    from .. import paths
    from .lstm import GROUPS, unit_sets
    sets = unit_sets()
    top, sel = set(int(c) for c in sets["forward top contributors"]), set(int(c) for c in sets["backward BP-selective"])
    sd = torch.load(paths.weights("whalevad"), map_location="cpu", weights_only=True)
    w_bp = sd["classifier.weight"][GROUPS["bp"]].mean(0).numpy()
    L2 = U[U.layer == 2].copy()
    L2["col"] = np.where(L2.direction == "forward", 0, 128) + L2.unit.astype(int).to_numpy()
    L2["contrib"] = w_bp[L2.col.to_numpy()] * L2.d_bp * L2.sd
    fig = plt.figure(figsize=(W, H))
    gs = GridSpec(1, 2, width_ratios=[1.35, 1], wspace=0.22, figure=fig)
    ax = fig.add_subplot(gs[0])
    for d, mk in (("forward", "o"), ("backward", "^")):
        g = L2[L2.direction == d]
        ax.scatter(g.d_bp.abs(), g.contrib, s=40, marker=mk, color=PALE, edgecolor="none", zorder=2,
                   label=f"{d} units")
    g = L2[L2.col.isin(top)]
    ax.scatter(g.d_bp.abs(), g.contrib, s=130, marker="o", color=ORANGE, edgecolor="white", lw=1.2, zorder=4)
    g2 = L2[L2.col.isin(sel)]
    ax.scatter(g2.d_bp.abs(), g2.contrib, s=130, marker="^", color=TEAL, edgecolor="white", lw=1.2, zorder=4)
    ax.axhline(0, color=MID, lw=1)
    ax.text(0.03, 0.96, f"{len(top)} forward units carry\nthe fin whale output", color=ORANGE, fontsize=14,
            fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(0.98, 0.45, f"the {len(sel)} backward units that\nreact most to fin pulses", color=TEAL, fontsize=14,
            fontweight="bold", ha="right", va="center", transform=ax.transAxes)
    ax.set_xlabel("how strongly the unit reacts to fin pulses (|d'|)")
    ax.set_ylabel("estimated push on the fin whale output\n(output weight x reaction)")
    ax.set_title("Each of Whale-VAD's 256 memory units")
    ax.legend(loc="lower left", fontsize=12)
    bx = fig.add_subplot(gs[1])
    a = A[A.cls == "bp"]
    loss = 1 - a.groupby("set").rel.median()
    rnd = loss[[s for s in loss.index if s.startswith("random")]]
    rng = np.random.default_rng(0)
    bx.scatter(rnd.values, rng.uniform(-0.3, 0.3, len(rnd)), s=18, color=PALE, zorder=2)
    for k, (name, col, lab) in enumerate((("forward top contributors", ORANGE, f"the {len(top)} forward units"),
                                          ("backward BP-selective", TEAL, f"the {len(sel)} backward units"))):
        if name in loss.index:
            v = float(loss[name])
            bx.scatter(v, 0, s=320, color=col, edgecolor="white", lw=2, zorder=4, marker="o" if k == 0 else "^")
            bx.text(v, 0.55 if k == 0 else -0.65, f"{lab}\n{v:.0%} lost", color=col, fontsize=14,
                    fontweight="bold", ha="right" if v > 0.5 else "left", va="center")
    bx.text(0.0, 0.55, f"{len(rnd)} random sets\nof units: {rnd.max():.0%} at most", color=GREY, fontsize=12,
            ha="left", va="center")
    bx.set_xlim(-0.02, 1.02)
    bx.set_ylim(-1.3, 1.1)
    bx.set_yticks([])
    bx.spines["left"].set_visible(False)
    bx.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    bx.set_xlabel("fin whale score lost when the set is switched off")
    bx.set_title("Switch them off")
    save(fig, "7_wvad_units")



# =============================================================================== 8 to 12 atlas views (W40 to W43)

CLASS_COL = {"bmabz": "#2E7D32", "d": "#C62828", "bp": "#3F51B5", "noise": "#8A949C"}
CLASS_SHORT = {"bmabz": "Z/A/B", "d": "D", "bp": "fin pulse", "noise": "noise"}
CLUSTER_COL = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D", "#4D4D4D", "#1F78B4",
               "#B15928"]
FINE_NAME = {"bma": "Z A", "bmb": "Z B", "bmz": "Z", "bmd": "blue D", "bpd": "fin 40 Hz", "bp20": "fin 20 Hz",
             "bp20plus": "fin 20+", "noise": "noise"}


def thumb_ax(ax, P, dur: float | None = None, label: str | None = None, label_colour: str = INK,
             fmax: float = 80.0) -> None:
    """A thumbnail spectrogram (power dB on the shared grid, centre +-10 s, grey scale as in Phase I), the event
    marked by orange ticks."""
    P = np.asarray(P, dtype=np.float32)
    nb = int(round(fmax / 125 * (P.shape[0] - 1))) + 1
    lo, hi = np.percentile(P[:nb], [40, 99.7])
    ax.imshow(P[:nb], origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi, extent=[-10, 10, 0, fmax])
    if dur:
        for x in (-dur / 2, dur / 2):
            ax.plot([x, x], [fmax * 0.9, fmax], color=ORANGE, lw=2.5, solid_capstyle="butt")
            ax.plot([x, x], [0, fmax * 0.1], color=ORANGE, lw=2.5, solid_capstyle="butt")
    ax.set_xlim(-10, 10)
    ax.set_ylim(0, fmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(PALE)
    if label:
        ax.set_title(label, fontsize=11, color=label_colour, fontweight="bold", loc="left", pad=3)


# Names from looking at the 6 false alarms nearest each cluster centre (interpretation, 23.11.2026); keyed by
# (cluster, size) so that a rerun with other clusters falls back to plain numbers.
FA_NAMES = {(0, 195): "fin: inside the 20 Hz chorus", (1, 164): "D: downsweeps close by",
            (2, 116): "Z: faint 26 Hz tone", (3, 317): "fin: faint pulses in the chorus",
            (4, 432): "Z: faint tone, D-calls around", (5, 279): "D: faint downsweeps",
            (6, 254): "Z: inside the 26 Hz chorus band", (7, 65): "fin: chorus and transients"}
UNIT_NAMES = {("whalevad", 49): "tonal noise lines", ("whalevad", 111): "pulses or tonal lines",
              ("nave", 0): "tonal noise lines", ("nave", 75): "pulse pairs", ("nave", 115): "pulses or tonal lines",
              ("nave", 81): "downsweeps", ("nave", 113): "pulse on a tone", ("nave", 87): "single pulses"}


def s8_fa_atlas():
    X, C = table("atlas_fa"), table("atlas_fa_clusters")
    f = common.ROOT / "atlas" / "fa.npz"
    if X is None or C is None or not f.exists():
        return
    z = np.load(f)
    k = len(C)
    fig = plt.figure(figsize=(W + 3, H + 3.6))
    per_side = int(np.ceil(k / 2))
    gs = GridSpec(per_side, 3, width_ratios=[1, 1.15, 1], wspace=0.06, hspace=0.42, figure=fig)
    ax = fig.add_subplot(gs[:, 1])
    for c in range(k):
        g = X[X.cluster == c]
        ax.scatter(g.x, g.y, s=10, color=CLUSTER_COL[c % 10], alpha=0.55, zorder=2, lw=0)
    h = X[X.kind == "hit"]
    ax.scatter(h.x, h.y, s=9, color=INK, alpha=0.7, zorder=3, lw=0, label="NAVE hits (labelled calls)")
    for c in range(k):
        cx, cy = C.loc[C.cluster == c, ["x", "y"]].iloc[0]
        ax.text(cx, cy, str(c + 1), fontsize=15, fontweight="bold", color="white", ha="center", va="center",
                zorder=5, bbox=dict(boxstyle="circle,pad=0.25", fc=CLUSTER_COL[c % 10], ec="white", lw=1.5))
    for cls, lab in (("bmabz", "Z, A, B"), ("d", "D"), ("bp", "fin pulse")):
        g = X[(X.cls == cls)]
        if len(g):
            ax.text(g.x.median(), g.y.quantile(0.98) + 0.04 * (X.y.max() - X.y.min()), lab, ha="center",
                    fontsize=15, fontweight="bold", color=CLASS_COL[cls])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(loc="lower center", fontsize=12, bbox_to_anchor=(0.5, -0.07), markerscale=2)

    Xi = X.set_index("item_id")
    for c in range(k):
        side, row = (0, c) if c < per_side else (2, c - per_side)
        cell = fig.add_subplot(gs[row, side])
        cell.axis("off")
        r = C[C.cluster == c].iloc[0]
        name = FA_NAMES.get((c, int(r.n)))
        top = max(("bmabz", "d", "bp"), key=lambda q: r[f"share_{q}"])
        head = f"{c + 1}  {name}" if name else f"{c + 1}  {CLASS_SHORT[top]}"
        cell.set_title(head, fontsize=13, color=CLUSTER_COL[c % 10], loc="left", fontweight="bold", pad=16)
        cell.text(0, 1.02, f"{int(r.n)} alarms, band SNR {r.snr_median:+.0f} dB, {r.share_background:.0%} far from "
                  f"any label", transform=cell.transAxes, fontsize=10, color=GREY, va="bottom")
        reps = X[(X.cluster == c) & X.representative].item_id.tolist()[:4]
        for j, iid in enumerate(reps):
            t = cell.inset_axes([j * 0.25 + 0.005, 0.0, 0.24, 1.0])
            rr = Xi.loc[iid]
            thumb_ax(t, z[str(int(iid))], dur=float(rr.end_s - rr.start_s))
    fig.text(0.5, 0.015, "Map: NAVE's false alarms (coloured by cluster) and hits (dark) placed by its last-layer "
             "features (2-D projection). Thumbnails: 20 s around the alarm (orange ticks), 0 to 80 Hz,\nthe 4 alarms nearest each "
             "cluster centre. Cluster names: our reading of the examples.", ha="center", fontsize=11, color=GREY)
    save(fig, "8_fa_atlas", "17a_fa_atlas")


GROUP_TEXT = {"bp": "fin whale pulses", "d": "D-call downsweeps", "bmabz": "Z-calls",
              "noise": "noise with tonal lines, no call"}


def average_clip(Ps: list) -> np.ndarray:
    """Mean of thumbnails after removing each one's median level, so that a shared shape stands out."""
    return np.mean([np.asarray(P, np.float32) - np.median(np.asarray(P, np.float32)) for P in Ps], axis=0)


def unit_summary(U: pd.DataFrame, z, word: str, name: str, figure: str | None, model: str) -> None:
    """Per unit what its 8 strongest dev clips are (stacked bar), and per kind of unit the average of their clips
    with examples."""
    items = table("readout_items")
    dur = {} if items is None else dict(zip(items.item_id, items.end_s - items.start_s))
    major = {u: d.cls.value_counts().index[0] for u, d in U.groupby("unit")}
    by: dict[str, list] = {}
    for u, k in major.items():
        by.setdefault(k, []).append(u)
    groups = pd.Series({k: by[k] for k in sorted(by, key=lambda k: (-len(by[k]), k))}, dtype=object)
    order = [u for k in groups.index for u in sorted(groups[k], key=lambda u: -(U[U.unit == u].cls == k).sum())]
    ng = len(groups)
    fig = plt.figure(figsize=(W + 1.5, max(2.3 * ng, 4.2) + 1.2))
    gs = GridSpec(ng, 5, width_ratios=[1.25, 0.25, 1.05, 1, 1], hspace=0.55, wspace=0.08, figure=fig)
    ax = fig.add_subplot(gs[:, 0])
    cats = ["bp", "d", "bmabz", "noise"]
    for i, u in enumerate(order):
        cnt = U[U.unit == u].cls.value_counts()
        left = 0
        for c in cats:
            n = int(cnt.get(c, 0))
            if n:
                ax.barh(i, n, left=left, color=CLASS_COL[c], height=0.72, edgecolor="white", lw=1)
                left += n
    ax.set_yticks(range(len(order)), [f"{word} {u}" for u in order], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, 8)
    ax.set_xticks([0, 4, 8])
    ax.set_xlabel("its 8 strongest dev clips")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=CLASS_COL[c]) for c in cats], [CLASS_SHORT[c] for c in cats], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=11, handlelength=1, columnspacing=0.8)
    zz = {k: z[k] for k in z.files}
    for r, k in enumerate(groups.index):
        units_k = groups[k]
        rows = U[U.unit.isin(units_k)].sort_values(["rank", "unit"])
        Ps = [zz[str(int(i))] for i in rows.item_id]
        cx = fig.add_subplot(gs[r, 2])
        A = average_clip(Ps)
        nb = int(round(80 / 125 * (A.shape[0] - 1))) + 1
        lo, hi = np.percentile(A[:nb], [20, 99.5])
        cx.imshow(A[:nb], origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi, extent=[-10, 10, 0, 80])
        cx.set_xticks([])
        cx.set_yticks([0, 40, 80] if r == ng - 1 else [])
        cx.grid(False)
        for sp in cx.spines.values():
            sp.set_visible(True)
            sp.set_color(CLASS_COL[k])
            sp.set_linewidth(3)
        n_units = len(units_k)
        head = (f"{n_units} {word}s" if n_units > 1 else f"{word} {units_k[0]}") + f" look{'s' if n_units == 1 else ''} for"
        cx.text(0, 1.2, head + " " + GROUP_TEXT[k], transform=cx.transAxes, fontsize=14, fontweight="bold",
                color=CLASS_COL[k] if k != "noise" else INK, va="bottom")
        cx.set_title(f"average of {'their' if n_units > 1 else 'its'} {len(Ps)} clips", fontsize=11, color=GREY,
                     loc="left", pad=3)
        if r == ng - 1:
            cx.set_ylabel("Hz", fontsize=11)
        ex = rows.drop_duplicates("unit").head(2)
        if len(ex) < 2:
            ex = pd.concat([ex, rows[~rows.item_id.isin(ex.item_id)].head(2 - len(ex))])
        for j, e in enumerate(ex.itertuples()):
            tx = fig.add_subplot(gs[r, 3 + j])
            thumb_ax(tx, zz[str(int(e.item_id))], dur=dur.get(e.item_id),
                     label=f"{FINE_NAME.get(e.label, e.label)}  ({word} {e.unit})", label_colour=CLASS_COL[e.cls])
    fig.text(0.42, 0.01, "Clips: 20 s, 0 to 80 Hz, the event between the orange ticks; dark = loud. The average "
             "removes each clip's own level first.", fontsize=11, color=GREY)
    save(fig, name, figure)


def s9_unit_atlas():
    U = table("atlas_units")
    f = common.ROOT / "atlas" / "units.npz"
    if U is None or not f.exists():
        return
    g = U[U.group == "whalevad forward top"]
    if len(g):
        unit_summary(g, np.load(f), "unit", "9_unit_atlas", "17b_unit_atlas", "whalevad")


def s10_nave_channels():
    U = table("atlas_units")
    f = common.ROOT / "atlas" / "units.npz"
    if U is None or not f.exists():
        return
    g = U[U.group == "nave block1 channel"]
    if len(g):
        unit_summary(g, np.load(f), "channel", "10_nave_channels", None, "nave")


def s11_type_structure():
    S = table("atlas_typesim")
    if S is None:
        return
    from .atlas import TYPES, contrast
    show = {"nave": ["stem", "block1", "block4"], "whalevad": ["stem", "lstm1", "lstm2"]}
    ms = [m for m in ("nave", "whalevad") if m in set(S.model)]
    fig = plt.figure(figsize=(W + 1, 3.3 * len(ms) + 0.6))
    gs = GridSpec(len(ms), 4, width_ratios=[1, 1, 1, 1.35], wspace=0.12, hspace=0.45, figure=fig)
    cmap = "RdBu_r"
    names = [FINE_NAME[t] for t in TYPES]
    blocks = [(0, 3), (3, 5), (5, 7), (7, 8)]
    for i, m in enumerate(ms):
        ds = [d for d in show[m] if d in set(S[S.model == m].depth)]
        for j, d in enumerate(ds):
            ax = fig.add_subplot(gs[i, j])
            g = S[(S.model == m) & (S.depth == d)].pivot(index="t1", columns="t2", values="corr").reindex(
                index=TYPES, columns=TYPES)
            ax.imshow(g.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
            for a0, a1 in blocks:
                ax.add_patch(Rectangle((a0 - 0.5, a0 - 0.5), a1 - a0, a1 - a0, fill=False, ec=INK, lw=1.8))
            ax.set_xticks(range(len(TYPES)), names if i == len(ms) - 1 else [], rotation=90, fontsize=10)
            ax.set_yticks(range(len(TYPES)), names if j == 0 else [], fontsize=10)
            ax.grid(False)
            ax.set_title(f"{MODEL_NAMES[m]}, {d}", fontsize=13, color=COLOURS[m])
        bx = fig.add_subplot(gs[i, 3])
        bx.set_position(bx.get_position().translated(0.05, 0))
        R = contrast(S[S.model == m])
        bx.plot(R.depth_index, R.within, color=COLOURS[m], lw=2.5, marker="o", label="same class")
        bx.plot(R.depth_index, R.between, color=MID, lw=2.5, marker="o", label="different class")
        bx.plot(R.depth_index, R.bpd_bmd, color="#C62828", lw=1.8, ls=(0, (3, 2)), marker="s", ms=5,
                label="fin 40 Hz with blue D")
        bx.plot(R.depth_index, R.bpd_bp, color="#3F51B5", lw=1.8, ls=(0, (3, 2)), marker="s", ms=5,
                label="fin 40 Hz with fin pulses")
        bx.set_xticks(R.depth_index, R.depth, fontsize=10, rotation=30)
        bx.set_ylim(-1, 1)
        bx.axhline(0, color=PALE, lw=1)
        bx.set_ylabel("correlation of type means", fontsize=11)
        if m == "nave":
            last = R.iloc[-1]
            bx.annotate("fin 40 Hz call joins blue D,\nits training class", xy=(last.depth_index, last.bpd_bmd),
                        xytext=(last.depth_index - 2.6, 0.45), fontsize=11, color="#C62828", fontweight="bold",
                        arrowprops=dict(arrowstyle="-|>", color="#C62828", lw=1.3))
        if i == 0:
            bx.legend(fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2)
    fig.text(0.5, -0.02, "Each matrix: how similarly the call types (and noise) look to the model at that depth, "
             "red = similar. Boxes: the three training classes.", ha="center", fontsize=11, color=GREY)
    save(fig, "11_type_structure", "17c_type_structure")


def s12_training_paths():
    T = table("atlas_paths")
    if T is None:
        return
    from matplotlib.collections import LineCollection
    fig, ax = plt.subplots(figsize=(W, H + 0.6))
    cmaps = {"base": LinearSegmentedColormap.from_list("b", ["#F9D9C4", ORANGE, DARK_ORANGE]),
             "aug": LinearSegmentedColormap.from_list("a", ["#DDE2E6", MID, INK])}
    emax = T.epoch.max()
    for (v, sd), g in T.groupby(["variant", "seed"]):
        g = g.sort_values("epoch")
        pts = g[["pc1", "pc2"]].to_numpy()
        seg = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(seg, cmap=cmaps[v], norm=plt.Normalize(1, emax), lw=2.2, zorder=2)
        lc.set_array(g.epoch.to_numpy()[1:])
        ax.add_collection(lc)
        ax.scatter(pts[:, 0], pts[:, 1], c=g.epoch, cmap=cmaps[v], vmin=1, vmax=emax, s=14, zorder=3)
        b = g[g.best == True]                                                         # noqa: E712
        if len(b):
            ax.scatter(b.pc1, b.pc2, marker="*", s=320, color=DARK_ORANGE if v == "base" else INK,
                       edgecolor="white", lw=1.2, zorder=5)
    first = T[T.epoch == T.epoch.min()]
    ax.scatter(first.pc1, first.pc2, s=90, facecolor="white", edgecolor=INK, lw=1.5, zorder=4)
    note(ax, first.pc1.mean(), first.pc2.mean() + 0.06 * (T.pc2.max() - T.pc2.min()), "epoch 1: finds nothing",
         size=13, weight="normal", ha="center", va="bottom")
    xr, yr = T.pc1.max() - T.pc1.min(), T.pc2.max() - T.pc2.min()
    for v, col, text, dy in (("base", DARK_ORANGE, "the 5 seeds end with\nthe same behaviour", 0.22),
                             ("aug", INK, "trained with pitch shifts:\nends elsewhere (wider window)", 0.2)):
        b = T[(T.variant == v) & (T.best == True)]                                    # noqa: E712
        if len(b):
            note(ax, b.pc1.mean() - 0.32 * xr, b.pc2.mean() + dy * yr, text, color=col, size=14, ha="center",
                 xy=(b.pc1.mean() - 0.02 * xr, b.pc2.mean()), conn="arc3,rad=-0.2")
    r1 = T[["pc1", "base_all"]].corr().iloc[0, 1]
    r2 = T[["pc2", "width"]].corr().iloc[0, 1]
    ax.set_xlabel(f"first component ({T.explained1.iloc[0]:.0%}):  finds more probe calls  ->   (r = {r1:+.2f})")
    ax.set_ylabel(f"second component ({T.explained2.iloc[0]:.0%}):\nwider pitch window  ->   (r = {r2:+.2f}, "
                  "epochs 2 to 40)")
    ax.set_xticks([])
    ax.set_yticks([])
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=ORANGE, lw=3), Line2D([], [], color=MID, lw=3),
               Line2D([], [], marker="*", color=GREY, ls="", ms=16)],
              ["NAVE as trained (5 seeds)", "NAVE trained with pitch shifts (5 seeds)", "best epoch"],
              loc="lower left", fontsize=12)
    fig.text(0.12, 0.0, "Each point: one epoch of one run, placed by its scores on all probe calls (PCA); colour "
             "darkens with the epoch.", fontsize=11, color=GREY)
    save(fig, "12_training_paths", "17d_training_paths")


READING = {"bmabz": "false alarms hold\nthe Z-call tone", "d": "false alarms: a short,\nsteeper sweep than D",
           "bp": "false alarms hold\na 20 Hz pulse"}


def s13_fa_average():
    A = table("atlas_avg")
    f = common.ROOT / "atlas" / "avg.npz"
    if A is None or not f.exists():
        return
    z = np.load(f)
    groups = [("hit", "NAVE hits\n(labelled calls)", INK), ("false alarm", "NAVE false alarms\n(no label)", ORANGE),
              ("random stretch", "random stretches\n(no label)", MID)]
    rows = [c for c in ("bmabz", "d", "bp") if f"n|hit|{c}" in z.files]
    fig = plt.figure(figsize=(W + 1, 2.45 * len(rows) + 1.0))
    gs = GridSpec(len(rows), 5, width_ratios=[1, 1, 1, 0.12, 1.25], hspace=0.35, wspace=0.06, figure=fig)
    bxs = []
    def steady_removed(m):
        """The average minus its own level per frequency over the 20 s: the steady bands (chorus) go, what
        happens at the event stays."""
        m = np.asarray(m, np.float32)
        return m - np.median(m, axis=1, keepdims=True)

    for i, c in enumerate(rows):
        maps = [steady_removed(z[f"{g}|{c}"]) for g, _, _ in groups if f"{g}|{c}" in z.files]
        lo, hi = 0.0, float(np.percentile(np.concatenate([m.ravel() for m in maps]), 99.8))
        for j, (g, lab, col) in enumerate(groups):
            ax = fig.add_subplot(gs[i, j])
            if f"{g}|{c}" in z.files:
                ax.imshow(steady_removed(z[f"{g}|{c}"]), origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi,
                          extent=[-10, 10, 0, 80])
                ax.text(0.97, 0.94, f"n = {int(z[f'n|{g}|{c}'])}", transform=ax.transAxes, ha="right", va="top",
                        fontsize=10, color=GREY)
            ax.set_xticks([])
            ax.set_yticks([0, 40, 80] if j == 0 else [])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(col)
                sp.set_linewidth(2.5)
            if i == 0:
                ax.set_title(lab, fontsize=13, color=col, loc="center")
            if j == 0:
                ax.set_ylabel(f"{CLASS_SHORT[c]}\nHz", fontsize=13, color=CLASS_COL[c], fontweight="bold")
        bx = fig.add_subplot(gs[i, 4])
        bx.axis("off")
        bx.text(0.0, 0.5, READING.get(c, ""), transform=bx.transAxes, fontsize=15, fontweight="bold",
                color=CLASS_COL[c], va="center", wrap=True)
        bxs.append(bx)
    fig.text(0.06, 0.005, "Each image: the average spectrogram of all clips of that group, 20 s around the event, "
             "0 to 80 Hz, steady bands (chorus) removed, dark = louder than usual.\nRandom stretches: call boxes moved "
             "to times with no label within 5 s.", fontsize=10.5, color=GREY)
    save(fig, "8_fa_average", "17e_fa_average")


def s14_ice():
    """ICE and PD plots (lecture 4) of the Phase I probes: every probe call's score as one line."""
    f = common.P1_TABLES / "probe_results.parquet"
    if not f.exists():
        return
    P = pd.read_parquet(f)
    import json
    thr = json.loads((common.P1_TABLES / "thresholds.json").read_text())
    fig, axs = plt.subplots(2, 3, figsize=(W + 2, H + 2.2), sharey="row")
    rows = [("shift", "bmabz", "pitch shift of the call (Hz)"), ("snr", None, "SNR of the call (dB)")]
    for i, (probe, cls, xlab) in enumerate(rows):
        for j, m in enumerate(("yolo", "whalevad", "nave")):
            ax = axs[i, j]
            g = P[(P.probe == probe) & (P.model == m)]
            if cls:
                g = g[g.cls == cls]
            g = g.groupby(["call_id", "cls", "value"], as_index=False).peak.mean()
            for (cid, c), gg in g.groupby(["call_id", "cls"]):
                gg = gg.sort_values("value")
                ax.plot(gg.value, gg.peak, color=CLASS_COL[c], lw=0.8, alpha=0.3)
            for c, gg in g.groupby("cls"):
                pd_ = gg.groupby("value").peak.mean()
                ax.plot(pd_.index, pd_.values, color="white", lw=5.5, zorder=3)
                ax.plot(pd_.index, pd_.values, color=CLASS_COL[c], lw=3, zorder=4,
                        label=f"{CLASS_SHORT[c]} (average)")
            if cls:
                t = thr[m].get("insample_iou0.3", thr[m].get("default"))[CLASSES.index(cls)]
                ax.axhline(t, color=INK, lw=1.2, ls=(0, (3, 2)), zorder=5)
                ax.axvspan(-0.7, -0.5, color="#BFE0EC", zorder=0)
                if j == 0:
                    ax.text(-0.75, 1.0, "2019/20\ncalls", color=TEAL, fontsize=11, ha="right", va="top",
                            fontweight="bold")
                    ax.text(2.9, t + 0.02, "threshold", fontsize=10, ha="right")
            if i == 0:
                ax.set_title(MODEL_NAMES[m], color=COLOURS[m], loc="center", fontsize=17)
            ax.set_xlabel(xlab, fontsize=12)
            ax.set_ylim(0, 1.02)
        axs[i, 0].set_ylabel("score of the call" + ("\n(Z, A, B calls)" if cls else "\n(all probe calls)"))
    axs[1, 2].legend(loc="lower right", fontsize=11)
    fig.text(0.06, -0.01, "Thin lines: one probe call each (ICE), thick: their average (partial dependence). Probe "
             "calls pasted into call-free noise and changed one property at a time (Phase I probes).",
             fontsize=11, color=GREY)
    fig.subplots_adjust(hspace=0.35, wspace=0.08)
    save(fig, "14_ice", "18a_ice")


def s15_shap():
    """SHAP beeswarm (lecture 4): what decides whether NAVE finds a dev call (W45)."""
    S, I, C = table("xai_shap"), table("xai_shap_importance"), table("xai_shap_cv")
    if S is None or I is None:
        return
    from .xai import FEATURES
    order = I.groupby("feature").mean_abs_shap.mean().sort_values(ascending=True).index.tolist()
    cls_list = [c for c in ("bmabz", "d", "bp") if c in set(S.cls)]
    fig, axs = plt.subplots(1, len(cls_list), figsize=(W + 2.5, H + 0.6), sharey=True)
    cmap = LinearSegmentedColormap.from_list("v", [TEAL, "#D9DEE2", ORANGE])
    rng = np.random.default_rng(0)
    for ax, c in zip(np.atleast_1d(axs), cls_list):
        g = S[S.cls == c]
        lim = np.percentile(np.abs(g.shap), 99.5)
        for k, f in enumerate(order):
            h = g[g.feature == f]
            if len(h) > 1500:
                h = h.sample(1500, random_state=0)
            v = h.value.rank(pct=True).to_numpy()
            y = k + rng.uniform(-0.32, 0.32, len(h)) * np.clip(1 - np.abs(h.shap.to_numpy()) / lim, 0.2, 1)
            ax.scatter(np.clip(h.shap, -lim, lim), y, c=v, cmap=cmap, s=5, lw=0, alpha=0.7, rasterized=True)
        ax.axvline(0, color=MID, lw=1)
        ax.set_yticks(range(len(order)), [FEATURES[f] for f in order], fontsize=12)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("pushes towards  miss  <-   ->  found", fontsize=12)
        auc = C[C.cls == c].cv_auc.iloc[0] if C is not None and len(C[C.cls == c]) else np.nan
        ax.set_title(f"{CLASS_SHORT[c]}", color=CLASS_COL[c], fontsize=16)
        ax.text(0.98, 0.02, f"model AUC {auc:.2f}", transform=ax.transAxes, ha="right", fontsize=10, color=GREY)
    from matplotlib.cm import ScalarMappable
    cb = fig.colorbar(ScalarMappable(cmap=cmap), ax=axs, fraction=0.015, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("value of the feature", fontsize=12)
    cb.outline.set_visible(False)
    fig.text(0.1, -0.03, "Each dot: one dev call. A gradient-boosting model predicts from these properties whether "
             "NAVE finds the call; SHAP splits each prediction into the features' contributions.",
             fontsize=11, color=GREY)
    save(fig, "15_shap", "18b_shap")


def neurons_figure():
    """Spectrogram of three real 60 s stretches with the activations of the units chosen per class (W46)."""
    f = common.ROOT / "neurons" / "cells.npz"
    uf = common.ROOT / "neurons" / "units.parquet"
    sf = common.ROOT / "neurons" / "stretches.parquet"
    if not f.exists() or not uf.exists():
        return None
    z, U, S = np.load(f), pd.read_parquet(uf), pd.read_parquet(sf)
    n = len(S)
    fig = plt.figure(figsize=(W + 4.6, H + 3.2))
    gs = GridSpec(4, n + 1, height_ratios=[1.0, 0.12, 1.15, 1.15], width_ratios=[1] * n + [0.62], hspace=0.12,
                  wspace=0.05, figure=fig, left=0.1, right=0.965, top=0.9, bottom=0.08)
    for k, m in ((2, "whalevad"), (3, "nave")):
        M = cells_matrix(z, U, m)
        ax = fig.add_subplot(gs[k, n])
        cmap = LinearSegmentedColormap.from_list(m, ["#FFFFFF", COLOURS[m], "#2B1406" if m == "nave" else "#012636"])
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for a_ in range(3):
            for b_ in range(3):
                ax.text(b_, a_, f"{M[a_, b_]:.2f}", ha="center", va="center", fontsize=11,
                        color="white" if M[a_, b_] > 0.5 else INK, fontweight="bold" if a_ == b_ else "normal")
            ax.add_patch(Rectangle((a_ - 0.5, a_ - 0.5), 1, 1, fill=False, ec=INK, lw=2))
        ax.set_xticks(range(3), [CLASS_SHORT[c].replace("fin pulse", "fin") for c in CLASSES], fontsize=10)
        ax.set_yticks([])
        for tl, c in zip(ax.get_xticklabels(), CLASSES):
            tl.set_color(CLASS_COL[c])
        top = m == "whalevad"
        ax.tick_params(axis="x", length=0, pad=2, labeltop=top, labelbottom=False)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ok = int(sum(M[a_, a_] >= M[a_].max() for a_ in range(3)))
        ax.yaxis.set_label_position("right")
        ax.set_ylabel(f"own type highest: {ok} of 3", fontsize=11, color=COLOURS[m], fontweight="bold")
        if top:
            ax.set_title("mean activation inside\nthe labels of", fontsize=10, color=GREY, pad=20)
    cols = []
    for i, r in enumerate(S.itertuples()):
        axs = [fig.add_subplot(gs[k, i]) for k in range(4)]
        P = z[f"spec_{i}"].astype(np.float32)
        nb = int(round(80 / 125 * (P.shape[0] - 1))) + 1
        lo, hi = np.percentile(P[:nb], [35, 99.5])
        axs[0].imshow(P[:nb], origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi, extent=[0, 60, 0, 80])
        axs[0].set_title(f"{CLASS_SHORT[r.cls]}: {int(r.n_labels)} calls in 50 s", color=CLASS_COL[r.cls], fontsize=15)
        axs[1].set_xlim(0, 60)
        axs[1].set_ylim(0, 1)
        for t0, t1, c in z[f"labels_{i}"]:
            axs[1].add_patch(Rectangle((t0, 0.1), t1 - t0, 0.8, color=CLASS_COL[CLASSES[int(c)]], lw=0))
        for k, m in ((2, "whalevad"), (3, "nave")):
            A = z[f"act_{m}_{i}"].astype(np.float32).T
            cmap = LinearSegmentedColormap.from_list(m, ["#FFFFFF", COLOURS[m], "#2B1406" if m == "nave" else "#012636"])
            axs[k].imshow(A, aspect="auto", cmap=cmap, vmin=0, vmax=1, extent=[0, 60, A.shape[0] - 0.5, -0.5],
                          interpolation="nearest")
            u = U[U.model == m].reset_index(drop=True)
            for b in range(1, len(CLASSES)):
                axs[k].axhline(b * PER_CLASS_UNITS - 0.5, color=INK, lw=1)
            if m == "whalevad":
                for e in (30.0,):
                    axs[k].axvline(e, color=GREY, lw=1, ls=(0, (2, 2)))
                if i == 0:
                    axs[k].text(30.3, -0.7, "new 30 s tile", fontsize=9, color=GREY, va="bottom")
            if i == 0:
                axs[k].set_yticks(range(len(u)), [f"{CLASS_SHORT[c]}  {nm}" for c, nm in zip(u.cls, u.name)], fontsize=9)
                for tl, c in zip(axs[k].get_yticklabels(), u.cls):
                    tl.set_color(CLASS_COL[c])
                axs[k].set_ylabel(f"{MODEL_NAMES[m]}\n{'memory units' if m == 'whalevad' else 'block 1 channels'}",
                                  fontsize=13, color=COLOURS[m], fontweight="bold")
            else:
                axs[k].set_yticks([])
        for k, ax in enumerate(axs):
            ax.grid(False)
            ax.set_xlim(0, 60)
            if k < 3:
                ax.set_xticks([])
            if k in (0, 1) and i > 0:
                ax.set_yticks([])
        axs[1].set_yticks([])
        for sp in axs[1].spines.values():
            sp.set_visible(False)
        if i == 0:
            axs[0].set_ylabel("Hz")
            axs[1].set_ylabel("labels", fontsize=10, rotation=0, ha="right", va="center")
        axs[3].set_xlabel("s")
        cols.append(axs)
    return fig, cols


PER_CLASS_UNITS = 4


def cells_matrix(z, U, m: str) -> np.ndarray:
    """Mean scaled activation of the units chosen per class (rows) inside the labels of each class (columns), W46."""
    u = U[U.model == m].reset_index(drop=True)
    rows = []
    for i in range(sum(1 for k in z.files if k.startswith("spec_"))):
        A = z[f"act_{m}_{i}"].astype(np.float32)
        t = np.arange(A.shape[0]) * common.FRAME_HOP_S
        for lab in z[f"labels_{i}"]:
            inside = (t >= lab[0]) & (t <= lab[1])
            if inside.any():
                for k, ur in u.iterrows():
                    rows.append((ur.cls, CLASSES[int(lab[2])], float(A[inside, k].mean())))
    T = pd.DataFrame(rows, columns=["unit_cls", "label_cls", "a"])
    return T.pivot_table(index="unit_cls", columns="label_cls", values="a").reindex(index=CLASSES, columns=CLASSES).to_numpy()


def s16_neurons():
    got = neurons_figure()
    if got is None:
        return
    fig, _ = got
    fig.text(0.1, 0.01, "Three real 60 s dev recordings. Rows: the neurons picked for each call type (4 per type, from their "
             "weights and labelled training examples, not from these recordings), dark = active. Right: mean activation inside "
             "the labels of each type.",
             fontsize=11, color=GREY)
    save(fig, "16_neurons", "19a_neurons")


def dream_check(r, t: str) -> str:
    """Pre-registered W47 measure of one output's feature visualisation, as a short label."""
    if t == "output bmabz":
        return f"{r.share_24_28:.0%} of the power at 24 to 28 Hz"
    if t == "output d":
        return f"mean pitch {r.centroid_first:.0f} -> {r.centroid_second:.0f} Hz"
    if t == "output bp":
        return f"{r.share_15_30:.0%} of the power at 15 to 30 Hz"
    return ""


def s17_dream():
    f = common.ROOT / "neurons" / "dream.npz"
    T = table("neurons_dream")
    if not f.exists() or T is None:
        return
    z = np.load(f)
    avg = common.ROOT / "atlas" / "avg.npz"
    za = np.load(avg) if avg.exists() else None
    models = [m for m in ("whalevad", "nave") if any(k.startswith(f"wave|{m}|") for k in z.files)]
    targets = ["output bmabz", "output d", "output bp"]
    units = {m: [t for t in T[T.model == m].target if t.startswith("unit")] for m in models}
    ncol = 3 + max(len(v) for v in units.values())
    yf = common.ROOT / "lecture" / "yolo_dream.npz"
    zy, Ty = (np.load(yf), table("lecture_yolo_dream")) if yf.exists() else (None, None)
    nrow = len(models) + (1 if za is not None else 0) + (1 if zy is not None and Ty is not None else 0)
    fig, axs = plt.subplots(nrow, ncol, figsize=(W + 3, 2.6 * nrow + 0.6), squeeze=False,
                            gridspec_kw={"wspace": 0.06, "hspace": 0.3})

    def show(ax, P, title, colour=INK, pct=(45, 99.7), tone=True):
        P = np.asarray(P, np.float32)
        nb = int(round(80 / 125 * (P.shape[0] - 1))) + 1
        lo, hi = np.percentile(P[:nb], pct)
        ax.imshow(P[:nb], origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi, extent=[-10, 10, 0, 80])
        ax.set_xlim(-6, 6)
        ax.set_title(title, fontsize=11, color=colour, fontweight="bold", loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        if tone:
            ax.plot([-6, -5.3], [26, 26], color=ORANGE, lw=3, solid_capstyle="butt", clip_on=False)
            ax.plot([5.3, 6], [26, 26], color=ORANGE, lw=3, solid_capstyle="butt", clip_on=False)

    def tag(ax, text):
        ax.text(0, 2, text, ha="center", va="bottom", fontsize=10, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    r0 = 0
    if za is not None:
        for j, c in enumerate(CLASSES):
            if f"hit|{c}" in za.files:
                A = za[f"hit|{c}"].astype(np.float32)
                A = A - np.median(A, axis=1, keepdims=True)
                pad = np.full((129 - A.shape[0], A.shape[1]), A.min(), np.float32)
                show(axs[0, j], np.vstack([A, pad]), f"real {CLASS_SHORT[c]} (average)", CLASS_COL[c], (30, 99.8), False)
        for j in range(3, ncol):
            axs[0, j].axis("off")
        axs[0, 0].set_yticks([0, 20, 40, 60, 80])
        axs[0, 0].set_ylabel("Hz", fontsize=11)
        axs[0, 3].text(0.02, 0.95, "Feature visualisation: what makes an output or a neuron fire?", fontsize=14,
                       fontweight="bold", color=INK, transform=axs[0, 3].transAxes, va="top")
        axs[0, 3].text(0.02, 0.72, "Start from silence on top of real background noise. Change the sound step by\n"
                       "step (400 steps) so that one output or neuron fires as strongly as possible.\n"
                       "Shown: only the change, 12 s, 0 to 80 Hz. Top row: the real calls, for comparison.\n"
                       "Orange marks: 26 Hz, the pitch of the Z-call.", fontsize=11, color=GREY,
                       transform=axs[0, 3].transAxes, va="top", linespacing=1.5)
        r0 = 1
    for i, m in enumerate(models):
        row = r0 + i
        names = targets + units[m]
        Tm = T[T.model == m].set_index("target")
        for j, t in enumerate(names):
            key = f"wave|{m}|{t}"
            if key not in z.files:
                axs[row, j].axis("off")
                continue
            P = common.power_db(np.asarray(z[key], np.float64))
            c = t.split()[1]
            lab = f"{CLASS_SHORT[c]} output" if t.startswith("output") else f"{CLASS_SHORT[c]} neuron {t.split(' ', 2)[2]}"
            show(axs[row, j], P, lab, CLASS_COL[c])
            if t in Tm.index and dream_check(Tm.loc[t], t):
                tag(axs[row, j], dream_check(Tm.loc[t], t))
        for j in range(len(names), ncol):
            axs[row, j].axis("off")
        axs[row, 0].set_yticks([0, 20, 40, 60, 80])
        axs[row, 0].set_ylabel(f"{MODEL_NAMES[m]}\nwants to hear", fontsize=12, color=COLOURS[m], fontweight="bold")
    if zy is not None and Ty is not None:
        row = r0 + len(models)
        fr, tm = zy["freq"].astype(float), zy["times"].astype(float)
        Tm = Ty.set_index("target")
        for j, c in enumerate(CLASSES):
            ax = axs[row, j]
            if f"change|{c}" not in zy.files:
                ax.axis("off")
                continue
            C = np.clip(zy[f"change|{c}"].astype(np.float32), 0, None)
            sel = fr <= 80
            ax.imshow(C[sel], origin="upper", aspect="auto", cmap="Greys", vmin=0,
                      vmax=max(float(np.percentile(C[sel], 99.7)), 1e-9),
                      extent=[tm[0], tm[-1], float(fr[sel].min()), float(fr[sel].max())])
            ax.set_xlim(-6, 6)
            ax.set_ylim(0, 80)
            ax.set_title(f"{CLASS_SHORT[c]} output", fontsize=11, color=CLASS_COL[c], fontweight="bold", loc="left")
            ax.set_xticks([])
            ax.set_yticks([0, 20, 40, 60, 80] if j == 0 else [])
            ax.grid(False)
            ax.plot([-6, -5.3], [26, 26], color=ORANGE, lw=3, solid_capstyle="butt", clip_on=False)
            ax.plot([5.3, 6], [26, 26], color=ORANGE, lw=3, solid_capstyle="butt", clip_on=False)
            t = f"output {c}"
            if t in Tm.index and dream_check(Tm.loc[t], t):
                tag(ax, dream_check(Tm.loc[t], t))
        for j in range(3, ncol):
            axs[row, j].axis("off")
        axs[row, 3].text(0.02, 0.6, "YOLO looks at a picture of the spectrogram,\nso its change is drawn on the image "
                         "(the part\nthat makes the image louder). It has no\ntime-resolved neurons to pick.",
                         fontsize=11, color=GREY, transform=axs[row, 3].transAxes, va="center", linespacing=1.4)
        axs[row, 0].set_ylabel(f"{MODEL_NAMES['yolo']}\nwants to see", fontsize=12, color=COLOURS["yolo"],
                               fontweight="bold")
    fig.subplots_adjust(bottom=0.03, top=0.95, left=0.07, right=0.99)
    save(fig, "17_dream", "19b_dream")


# =============================================================================== 18 to 22 lecture techniques

SAL_CMAP = LinearSegmentedColormap.from_list("sal", [(0.91, 0.44, 0.16, 0.0), (0.91, 0.44, 0.16, 0.5),
                                                     (0.54, 0.23, 0.05, 0.95)])
CONCEPTS = ("26 Hz tone", "downsweep", "pulse train", "102 Hz tone")
OWN_CONCEPT = {"bmabz": "26 Hz tone", "d": "downsweep", "bp": "pulse train"}


def z_marks(ax, x0, x1, hz=26.0, w=0.06):
    d = (x1 - x0) * w
    for a, b in ((x0, x0 + d), (x1 - d, x1)):
        ax.plot([a, b], [hz, hz], color=ORANGE, lw=3, solid_capstyle="butt", clip_on=False, zorder=5)


def spec_sal(ax, P, M, fmax=100.0, title=None, colour=INK):
    from scipy.ndimage import gaussian_filter
    P = np.asarray(P, np.float32)
    nb = int(round(fmax / 125 * (P.shape[0] - 1))) + 1
    lo, hi = np.percentile(P[:nb], [40, 99.7])
    ax.imshow(P[:nb], origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi, extent=[-10, 10, 0, fmax])
    if M is not None:
        Ms = gaussian_filter(np.asarray(M, np.float64), (0.8, 1.5))[:nb]
        ax.imshow(Ms, origin="lower", aspect="auto", cmap=SAL_CMAP, vmin=np.percentile(Ms, 85),
                  vmax=np.percentile(Ms, 99.8), extent=[-10, 10, 0, fmax])
    ax.set_xlim(-10, 10)
    ax.set_ylim(3, fmax)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=12, color=colour, fontweight="bold", loc="left", pad=3)
    z_marks(ax, -10, 10)


def s18_saliency():
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, NullLocator
    from scipy.ndimage import gaussian_filter
    from scipy.stats import wilcoxon
    f = common.ROOT / "lecture" / "saliency.npz"
    S, F, T, Pf = (table(n) for n in ("lecture_saliency", "lecture_flatten", "lecture_tone", "lecture_saliency_profile"))
    if not f.exists() or S is None or F is None or T is None:
        return
    S, F, T, Pf = (pd.concat([d, table(f"{n}_yolo")], ignore_index=True) if d is not None and table(f"{n}_yolo") is not None
                   else d for d, n in ((S, "lecture_saliency"), (F, "lecture_flatten"), (T, "lecture_tone"),
                                       (Pf, "lecture_saliency_profile")))
    mods = [m for m in ("nave", "whalevad", "yolo") if (F.model == m).any()]
    z = np.load(f)
    fig = plt.figure(figsize=(W + 6, H + 4.2 + 0.6 * (len(mods) - 2)))
    outer = GridSpec(1, 2, width_ratios=[3.2, 1.1], wspace=0.2, figure=fig, left=0.05, right=0.99, top=0.93,
                     bottom=0.07)
    L = outer[0].subgridspec(2, 3, hspace=0.4, wspace=0.1)
    R = outer[1].subgridspec(2, 1, hspace=0.4)
    for k in range(3):
        if f"ex{k}|spec" not in z.files:
            continue
        ax = fig.add_subplot(L[0, k])
        spec_sal(ax, z[f"ex{k}|spec"], z[f"ex{k}|sal"], title=f"D-call {k + 1}: {str(z[f'ex{k}|meta'][0])}",
                 colour=CLASS_COL["d"])
        bx = z[f"ex{k}|box"]
        ax.add_patch(Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2], fill=False, ec=CLASS_COL["d"], lw=1.8,
                               ls="--"))
        if k == 0:
            ax.set_yticks([26, 50, 100])
            ax.set_ylabel("Hz")
            note(ax, -9.5, 97, "orange: where NAVE's D score\nreacts most (saliency)", color=DARK_ORANGE, size=11,
                 va="top", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    for k, m in enumerate(("nave", "whalevad")):
        key = f"avg_sal|{m}|d"
        if key not in z.files:
            continue
        ax = fig.add_subplot(L[1, k])
        nb = int(round(100 / 125 * 128)) + 1
        A = gaussian_filter(z[key].astype(np.float64), (0.6, 1.0))[:nb]
        cm = LinearSegmentedColormap.from_list(m, ["#FFFFFF", COLOURS[m], "#2B1406" if m == "nave" else "#012636"])
        ax.imshow(A, origin="lower", aspect="auto", cmap=cm, vmin=np.percentile(A, 5), vmax=np.percentile(A, 99.7),
                  extent=[-10, 10, 0, 100])
        n = int(((S.model == m) & (S.cls == "d")).sum())
        ax.set_title(f"{MODEL_NAMES[m]}: saliency averaged\nover {n} D-calls", fontsize=12, color=COLOURS[m])
        ax.grid(False)
        ax.set_xticks([-10, 0, 10])
        ax.set_xlabel("s from the call centre", fontsize=11)
        ax.set_yticks([0, 26, 50, 100] if k == 0 else [])
        if k == 0:
            ax.set_ylabel("Hz")
        z_marks(ax, -10, 10)
    ax = fig.add_subplot(L[1, 2])
    if Pf is not None:
        for m in mods:
            q = Pf[(Pf.model == m) & (Pf.cls == "d")].groupby("freq").rel.median()
            r = S[(S.model == m) & (S.cls == "d")].ratio_24_28.median()
            ax.plot(q.index, q.to_numpy(), color=COLOURS[m], lw=2.2, label=f"{MODEL_NAMES[m]}: 24 to 28 Hz {r:.1f}x")
    ax.axvspan(24, 28, color=ORANGE, alpha=0.15, lw=0)
    ax.axhline(1, color=MID, lw=1, ls=":")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1 / 16, 0.125, 0.25, 0.5, 1, 2, 4, 8]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["1/16", "1/8", "1/4", "1/2", "1", "2", "4", "8"])
    ax.set_ylim(1 / 20, 12)
    ax.yaxis.tick_right()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 26, 50, 75, 100])
    ax.set_xlabel("Hz", fontsize=11)
    ax.set_title("D-calls: saliency outside the box\nby frequency (x the median)", fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    groups = [(m, c) for m in mods for c in CLASSES]
    y = np.arange(len(groups))[::-1]
    short = {"nave": "NAVE", "whalevad": "W-VAD", "yolo": "YOLO"}
    names = [f"{short[m]} {CLASS_SHORT[c].replace('fin pulse', 'fin')}" for m, c in groups]
    ax = fig.add_subplot(R[0])
    for yy, (m, c) in zip(y, groups):
        d = F[(F.model == m) & (F.cls == c)]
        if len(d) < 3:
            continue
        a_, b_ = 100 * d.drop_z.median(), 100 * d.drop_ctrl.median()
        ax.barh(yy + 0.18, max(a_, -12), height=0.34, color=ORANGE)
        ax.barh(yy - 0.18, max(b_, -12), height=0.34, color=PALE)
        if a_ < -12:
            ax.text(-11.6, yy + 0.18, f"{a_:.0f} %", va="center", fontsize=10, color="white", fontweight="bold")
        p = wilcoxon(d.drop_z, d.drop_ctrl, alternative="greater").pvalue if len(d) >= 5 else np.nan
        if np.isfinite(p):
            ax.text(max(a_, b_, 0) + 1.0, yy, f"p {p:.0e}" if p < 0.001 else f"p {p:.2f}", va="center", fontsize=10,
                    color=INK if p < 0.05 else MID)
    ax.set_yticks(y, names, fontsize=11)
    for tl, (m, c) in zip(ax.get_yticklabels(), groups):
        tl.set_color(CLASS_COL[c])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-12, max(12, ax.get_xlim()[1]))
    ax.set_xlabel("score lost (%, median)", fontsize=11)
    ax.set_title("taking a band away\n(outside the call)", fontsize=12)
    ax.legend(handles=[Patch(color=ORANGE, label="24 to 28 Hz"), Patch(color=PALE, label="100 to 104 Hz")],
              fontsize=10, loc="upper left", bbox_to_anchor=(0.0, -0.18), ncol=2)
    ax = fig.add_subplot(R[1])
    groups = [(m, c) for m in mods for c in CLASSES]
    for yy, (m, c) in zip(y, groups):
        u = T[(T.model == m) & (T.output == c)]
        if u.empty:
            continue
        for off, v, col in zip((0.25, 0.0, -0.25), (u.none.median(), u.tone_26.median(), u.tone_102.median()),
                               (PALE, ORANGE, MID)):
            ax.barh(yy + off, v, height=0.24, color=col)
    ax.set_xscale("log")
    ax.set_yticks(y, names, fontsize=11)
    for tl, (m, c) in zip(ax.get_yticklabels(), groups):
        tl.set_color(CLASS_COL[c])
    ax.set_xlabel("output (median, 20 backgrounds)", fontsize=11)
    ax.set_title("an 8 s tone on empty\nbackground: each output", fontsize=12)
    ax.legend(handles=[Patch(color=c_, label=l_) for l_, c_ in (("no tone", PALE), ("26 Hz tone", ORANGE),
                                                                  ("102 Hz tone", MID))], fontsize=10, loc="lower right")
    save(fig, "18_saliency", "20a_saliency")


def s18b_yolo():
    from scipy.ndimage import gaussian_filter
    from scipy.stats import wilcoxon
    f = common.ROOT / "lecture" / "saliency_yolo.npz"
    S, F, T = table("lecture_saliency_yolo"), table("lecture_flatten_yolo"), table("lecture_tone_yolo")
    if not f.exists() or S is None:
        return
    z = np.load(f)
    fig = plt.figure(figsize=(W + 5, H + 4.0))
    gs = GridSpec(2, 3, hspace=0.42, wspace=0.12, figure=fig, left=0.05, right=0.99, top=0.93, bottom=0.08)
    for k in range(3):
        if f"ex{k}|spec" not in z.files:
            continue
        ax = fig.add_subplot(gs[0, k])
        spec_sal(ax, z[f"ex{k}|spec"], z[f"ex{k}|cam"], title=f"D-call {k + 1}: {str(z[f'ex{k}|meta'][0])}",
                 colour=CLASS_COL["d"])
        bx = z[f"ex{k}|box"]
        ax.add_patch(Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2], fill=False, ec=CLASS_COL["d"], lw=1.8,
                               ls="--"))
        if k == 0:
            ax.set_yticks([26, 50, 100])
            ax.set_ylabel("Hz")
            note(ax, -9.5, 97, "orange: Grad-CAM of YOLO's D score\n(neck layer n3)", color=DARK_ORANGE, size=11,
                 va="top", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax = fig.add_subplot(gs[1, 0])
    if "avg_sal|yolo|d" in z.files:
        nb = int(round(100 / 125 * 128)) + 1
        A = gaussian_filter(z["avg_sal|yolo|d"].astype(np.float64), (0.6, 1.0))[:nb]
        cm = LinearSegmentedColormap.from_list("yolo", ["#FFFFFF", MID, "#1F2327"])
        ax.imshow(A, origin="lower", aspect="auto", cmap=cm, vmin=np.percentile(A, 5), vmax=np.percentile(A, 99.7),
                  extent=[-10, 10, 0, 100])
        ax.set_title(f"YOLO: saliency averaged\nover {int((S.cls == 'd').sum())} D-calls", fontsize=12, color=INK)
        ax.set_xticks([-10, 0, 10])
        ax.set_xlabel("s from the call centre", fontsize=11)
        ax.set_yticks([0, 26, 50, 100])
        ax.set_ylabel("Hz")
        ax.grid(False)
        z_marks(ax, -10, 10)
    ax = fig.add_subplot(gs[1, 1])
    Pf = [table("lecture_saliency_profile"), table("lecture_saliency_profile_yolo")]
    Pf = pd.concat([d for d in Pf if d is not None], ignore_index=True) if any(d is not None for d in Pf) else None
    S2 = pd.concat([d for d in (table("lecture_saliency"), S) if d is not None], ignore_index=True)
    if Pf is not None:
        for m in ("nave", "whalevad", "yolo"):
            q = Pf[(Pf.model == m) & (Pf.cls == "d")].groupby("freq").rel.median()
            if q.empty:
                continue
            r = S2[(S2.model == m) & (S2.cls == "d")].ratio_24_28.median()
            ax.plot(q.index, q.to_numpy(), color=COLOURS[m], lw=2.2 if m == "yolo" else 1.4,
                    label=f"{MODEL_NAMES[m]}: 24 to 28 Hz {r:.1f}x")
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.axvspan(24, 28, color=ORANGE, alpha=0.15, lw=0)
    ax.axhline(1, color=MID, lw=1, ls=":")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1 / 16, 0.125, 0.25, 0.5, 1, 2, 4, 8]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["1/16", "1/8", "1/4", "1/2", "1", "2", "4", "8"])
    ax.set_ylim(1 / 20, 12)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 26, 50, 75, 100])
    ax.set_xlabel("Hz", fontsize=11)
    ax.set_title("D-calls: saliency outside the box\nby frequency (x the median)", fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    lines = []
    if F is not None:
        for c in CLASSES:
            d = F[F.cls == c]
            if len(d) >= 5:
                p = wilcoxon(d.drop_z, d.drop_ctrl, alternative="greater").pvalue
                lines.append((CLASS_COL[c], f"{CLASS_SHORT[c]}: score lost {100 * d.drop_z.median():.1f} % without "
                              f"24 to 28 Hz\n(control band {100 * d.drop_ctrl.median():.1f} %, p {p:.2g})"))
    if T is not None:
        for c in CLASSES:
            u = T[T.output == c]
            if len(u):
                lines.append((CLASS_COL[c], f"{CLASS_SHORT[c]} score on empty background: {u.none.median():.3f};\n"
                              f"+26 Hz tone {u.tone_26.median():.3f}, +102 Hz tone {u.tone_102.median():.3f}"))
    ax.set_title("YOLO: taking the band away, adding a tone", fontsize=12, loc="left")
    for i, (col, txt) in enumerate(lines):
        ax.text(0.0, 0.95 - i * 0.16, txt, transform=ax.transAxes, fontsize=11, color=col, va="top")
    save(fig, "18b_yolo", "20f_yolo")


def s19_tcav():
    S = table("lecture_tcav_summary")
    if S is None:
        return
    panels = [("nave", f"block{i}") for i in range(1, 5)] + [("whalevad", "proj"), ("whalevad", "lstm2")]
    panels = [p for p in panels if ((S.model == p[0]) & (S.layer == p[1])).any()]
    names = {"block1": "block 1", "block2": "block 2", "block3": "block 3", "block4": "block 4 (last)",
             "proj": "projection", "lstm2": "memory (last)"}
    fig, axs = plt.subplots(1, len(panels), figsize=(W + 6, 5.6), squeeze=False, gridspec_kw={"wspace": 0.08})
    cmap = LinearSegmentedColormap.from_list("tcav", ["#5B6770", "#FFFFFF", ORANGE])
    for ax, (m, layer) in zip(axs[0], panels):
        d = S[(S.model == m) & (S.layer == layer)].set_index(["concept", "output"])
        M = np.full((len(CONCEPTS), len(CLASSES)), np.nan)
        for i, c in enumerate(CONCEPTS):
            for j, o in enumerate(CLASSES):
                if (c, o) in d.index:
                    M[i, j] = d.loc[(c, o), "tcav"]
                    sig = bool(d.loc[(c, o), "significant"])
                    strong = abs(M[i, j] - 0.5) > 0.3
                    ax.text(j, i, f"{M[i, j]:.2f}" + ("*" if sig else ""), ha="center", va="center", fontsize=12,
                            color="white" if strong else (INK if sig else GREY),
                            fontweight="bold" if sig else "normal")
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for j, o in enumerate(CLASSES):
            i = CONCEPTS.index(OWN_CONCEPT[o])
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=CLASS_COL[o], lw=1.8, ls="--"))
        ax.add_patch(Rectangle((CLASSES.index("d") - 0.47, -0.47), 0.94, 0.94, fill=False, ec=INK, lw=3))
        ax.set_xticks(range(len(CLASSES)), [CLASS_SHORT[c].replace("fin pulse", "fin") for c in CLASSES], fontsize=12)
        for tl, c in zip(ax.get_xticklabels(), CLASSES):
            tl.set_color(CLASS_COL[c])
        ax.tick_params(length=0)
        ax.set_yticks(range(len(CONCEPTS)), CONCEPTS if ax is axs[0, 0] else [], fontsize=12)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{MODEL_NAMES[m]}\n{names.get(layer, layer)}", fontsize=13, color=COLOURS[m], loc="center")
    fig.text(0.12, -0.06, "TCAV score: share of real calls whose output would rise if the layer moved towards the "
             "concept (0.5 = no preference). * differs from random directions (t-test over 10 runs, Bonferroni). "
             "Dashed: each output's own concept. Black frame: D output and the 26 Hz tone.", fontsize=11, color=GREY)
    save(fig, "19_tcav", "20b_tcav")


TREE_NAMES = {"snr_db": "SNR", "ctx_db": "louder surroundings", "noise_db": "background level", "duration": "duration",
              "bandwidth": "bandwidth", "peak_freq": "pitch", "n_near": "same-type calls in 15 s", "hour": "hour"}
TREE_UNITS = {"snr_db": " dB", "ctx_db": " dB", "noise_db": " dB", "duration": " s", "bandwidth": " Hz",
              "peak_freq": " Hz", "n_near": "", "hour": " h"}


def tree_rule(feat: str, thr: float) -> str:
    if feat == "n_near":
        return f"{TREE_NAMES[feat]}\nat most {int(np.floor(thr))}?"
    return f"{TREE_NAMES[feat]}\nbelow {thr:.1f}{TREE_UNITS[feat]}?"


def draw_tree(ax, N: pd.DataFrame, colour: str) -> None:
    N = N.set_index("node")
    order: list[int] = []

    def walk(i):
        if N.loc[i, "leaf"]:
            order.append(i)
            return
        walk(int(N.loc[i, "left"]))
        walk(int(N.loc[i, "right"]))
    walk(0)
    x: dict[int, float] = {i: k for k, i in enumerate(order)}

    def place(i):
        if i in x:
            return x[i]
        x[i] = 0.5 * (place(int(N.loc[i, "left"])) + place(int(N.loc[i, "right"])))
        return x[i]
    place(0)
    cm = LinearSegmentedColormap.from_list("leaf", ["#FFFFFF", colour])
    for i, r in N.iterrows():
        yi = -float(r.depth)
        if not r.leaf:
            for ch, lab in ((int(r.left), "yes"), (int(r.right), "no")):
                yc = -float(N.loc[ch, "depth"])
                ax.plot([x[i], x[ch]], [yi - 0.18, yc + 0.2], color=PALE, lw=1.6, zorder=1)
                ax.text(0.5 * (x[i] + x[ch]), 0.5 * (yi + yc), lab, fontsize=9, color=MID, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
    for i, r in N.iterrows():
        yi = -float(r.depth)
        if r.leaf:
            fc = cm(float(r.hit_rate))
            ax.add_patch(FancyBboxPatch((x[i] - 0.42, yi - 0.24), 0.84, 0.48, boxstyle="round,pad=0.02", fc=fc,
                                        ec=colour, lw=1.2, zorder=2))
            ax.text(x[i], yi + 0.06, f"{100 * r.hit_rate:.0f} %", ha="center", va="center", fontsize=13, zorder=3,
                    fontweight="bold", color="white" if r.hit_rate > 0.6 else INK)
            ax.text(x[i], yi - 0.14, f"of {int(r.n)}", ha="center", va="center", fontsize=8.5, zorder=3,
                    color="white" if r.hit_rate > 0.6 else GREY)
        else:
            ax.add_patch(FancyBboxPatch((x[i] - 0.62, yi - 0.2), 1.24, 0.4, boxstyle="round,pad=0.02", fc="white",
                                        ec=INK, lw=1.0, zorder=2))
            ax.text(x[i], yi, tree_rule(r.feature, r.threshold), ha="center", va="center", fontsize=9.5, zorder=3,
                    linespacing=1.1)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(-3.4, 0.35)
    ax.axis("off")


def s20_tree():
    N, C = table("lecture_tree"), table("lecture_tree_cv")
    if N is None or C is None:
        return
    fig, axs = plt.subplots(len(CLASSES), 1, figsize=(W + 4, 4.0 * len(CLASSES)), gridspec_kw={"hspace": 0.18})
    for ax, c in zip(axs, CLASSES):
        draw_tree(ax, N[N.cls == c], CLASS_COL[c])
        r = C.set_index("cls").loc[c]
        ax.text(-0.6, 0.3, f"{CLASS_SHORT[c]}: NAVE finds {100 * r.hit_rate:.0f} % of {int(r.n)} dev calls",
                fontsize=15, fontweight="bold", color=CLASS_COL[c], va="bottom")
        ax.text(len(N[(N.cls == c) & N.leaf]) - 0.4, 0.3, f"tree AUC {r.tree_auc:.2f} (boosting {r.boosting_auc:.2f})",
                fontsize=11, color=GREY, va="bottom", ha="right")
    sh = C.tree_auc / C.boosting_auc
    fig.text(0.12, 0.06, f"Leaves: share of the calls NAVE found. A three-level tree keeps {100 * sh.min():.0f} to "
             f"{100 * sh.max():.0f} % of the cross-validated AUC of the 200-tree model behind the SHAP slide.",
             fontsize=11, color=GREY)
    save(fig, "20_tree", "20c_tree")


def s21_neighbours():
    f = common.ROOT / "lecture" / "neighbours.npz"
    T, Sm = table("lecture_neighbours"), table("nbr_summary")
    if not f.exists() or T is None:
        return
    z = np.load(f)
    rows = [c for c in CLASSES if f"{c}|event" in z.files]
    fig = plt.figure(figsize=(W + 5, 2.9 * len(rows) + 0.6))
    gs = GridSpec(len(rows), 7, width_ratios=[1, 0.12, 1, 1, 1, 1, 1.9], hspace=0.38, wspace=0.08, figure=fig)
    for i, c in enumerate(rows):
        t = T[T.cls == c].set_index("rank")
        ax = fig.add_subplot(gs[i, 0])
        dur = (lambda k: float(t.loc[k, "dur"]) if "dur" in t.columns else None)     # noqa: E731
        thumb_ax(ax, z[f"{c}|event"], dur(0), label=f"NAVE false alarm: {CLASS_SHORT[c]}\nscore {t.loc[0, 'score']:.2f}, "
                 f"{t.loc[0, 'dataset']}", label_colour=ORANGE)
        for sp in ax.spines.values():
            sp.set_color(ORANGE)
            sp.set_linewidth(2.5)
        for k in range(1, 5):
            if f"{c}|n{k}" not in z.files:
                continue
            r = t.loc[k]
            ax = fig.add_subplot(gs[i, 1 + k])
            if r.kind == "label":
                lab, col = f"training {FINE_NAME.get(r.fine, CLASS_SHORT.get(r.item_cls, r.item_cls))}", \
                    CLASS_COL.get(r.item_cls, INK)
            else:
                lab, col = "training: no call", MID
            thumb_ax(ax, z[f"{c}|n{k}"], dur(k), label=f"{lab}\nsimilarity {r.sim:.2f}", label_colour=col)
    if Sm is not None:
        from matplotlib.patches import Patch
        ax = fig.add_subplot(gs[:, 6])
        cats = []
        for m in ("nave", "whalevad", "yolo"):
            cats += [(m, f"fa_only_{m}", f"{MODEL_NAMES[m]}: its own false alarms"),
                     (m, "ref_hit_all", f"{MODEL_NAMES[m]}: calls all models found")]
        cats = [(m, k, n) for m, k, n in cats if ((Sm.model == m) & (Sm.category == k)).any()]
        yy = np.arange(len(cats))[::-1].astype(float)
        for y, (m, k, n) in zip(yy, cats):
            r = Sm[(Sm.model == m) & (Sm.category == k)].iloc[0]
            left = 0
            for v, col, hatch in ((r.same_class_label, COLOURS[m], None), (r.other_class_label, "white", "////"),
                                  (r.negative, PALE, None)):
                ax.barh(y, 100 * v, left=left, color=col, height=0.55, hatch=hatch, edgecolor=INK if hatch else col,
                        lw=0.6 if hatch else 0)
                left += 100 * v
            ax.text(101, y, f"n {int(r.events)}", va="center", fontsize=10, color=GREY)
            ax.text(0, y + 0.3, n, fontsize=10.5, color=INK, va="bottom")
        ax.set_yticks([])
        ax.set_ylim(-0.6, len(cats) - 0.1)
        ax.set_xlim(0, 115)
        ax.set_xlabel("% of the 10 nearest training items", fontsize=11)
        ax.set_title("how many of the 10 nearest training\nitems are calls of the same type", fontsize=12, loc="left")
        ax.legend(handles=[Patch(color=INK, label="call of the same type (model colour)"),
                           Patch(facecolor="white", edgecolor=INK, hatch="////", label="call of another type"),
                           Patch(color=PALE, label="no call")],
                  fontsize=10, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=1)
        ax.grid(False)
    save(fig, "21_neighbours", "20d_neighbours")


def depth_scatter(ax, xy, cls, title, sil=None, s=5):
    bg = cls == "background"
    ax.scatter(xy[bg, 0], xy[bg, 1], s=s * 0.6, color=PALE, alpha=0.35, lw=0, rasterized=True)
    for c in CLASSES:
        k = cls == c
        ax.scatter(xy[k, 0], xy[k, 1], s=s, color=CLASS_COL[c], alpha=0.55, lw=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(PALE)
    ax.set_title(title, fontsize=12, loc="left")
    if sil is not None:
        ax.text(0.03, 0.03, f"separation {sil:.2f}", transform=ax.transAxes, fontsize=10, color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


DEPTH_NAMES = {"stem": "stem", "proj": "projection", "block1": "block 1", "block2": "block 2", "block3": "block 3",
               "block4": "block 4", "lstm1": "memory 1", "lstm2": "memory 2", "b3": "b3", "b4": "b4", "b5psa": "b5",
               "n3": "neck 3", "n4": "neck 4", "n5": "neck 5"}


def s22_depth():
    f = common.ROOT / "lecture" / "depth.npz"
    T = table("lecture_depth")
    if not f.exists() or T is None:
        return
    z = np.load(f, allow_pickle=True)
    models = [m for m in ("nave", "whalevad", "yolo") if f"{m}|xy" in z.files]
    ncol = max(len(z[f"{m}|depths"]) for m in models)
    fig, axs = plt.subplots(len(models), ncol, figsize=(W + 5, 3.3 * len(models) + 0.5), squeeze=False,
                            gridspec_kw={"wspace": 0.05, "hspace": 0.3})
    for i, m in enumerate(models):
        XY, ds, cls = z[f"{m}|xy"], [str(d) for d in z[f"{m}|depths"]], z[f"{m}|cls"].astype(str)
        lim = np.percentile(np.abs(XY), 99.5) * 1.05
        t = T[T.model == m].set_index("depth")
        for j in range(ncol):
            ax = axs[i, j]
            if j >= len(ds):
                ax.axis("off")
                continue
            depth_scatter(ax, XY[j], cls, DEPTH_NAMES.get(ds[j], ds[j]), float(t.loc[ds[j], "silhouette"]))
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
        axs[i, 0].set_ylabel(MODEL_NAMES[m], fontsize=14, color=COLOURS[m], fontweight="bold")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=8, color=CLASS_COL[c], label=CLASS_SHORT[c]) for c in CLASSES]
    handles.append(Line2D([], [], ls="", marker="o", ms=8, color=PALE, label="no call"))
    free = [ax for ax in axs.ravel() if not ax.axison]
    (free[0] if free else axs[0, -1]).legend(handles=handles, loc="center", fontsize=13)
    fig.text(0.12, 0.0, "UMAP of the dev items at each depth, aligned to the last depth. Separation: silhouette of the "
             "three call types (1 = perfectly apart, 0 = mixed).", fontsize=11, color=GREY)
    save(fig, "22_depth", "20e_depth")


def s24_misses():
    from matplotlib.patches import Patch
    f = common.ROOT / "lecture" / "misses.npz"
    R, A, M = table("lecture_misses"), table("lecture_agree_baseline"), table("lecture_misses_sets")
    if not f.exists() or R is None or M is None:
        return
    z = np.load(f)
    mods = ("nave", "whalevad", "yolo")
    fig = plt.figure(figsize=(W + 6, H + 4.2))
    outer = GridSpec(1, 2, width_ratios=[3.0, 1.25], wspace=0.2, figure=fig, left=0.07, right=0.99, top=0.92,
                     bottom=0.08)
    L = outer[0].subgridspec(2, 3, hspace=0.32, wspace=0.08)
    Rg = outer[1].subgridspec(2, 1, hspace=0.45)
    for i, (name, lab) in enumerate((("hit_all", "found by all three"), ("miss_all", "missed by all three"))):
        if f"pick|{name}" not in z.files:
            continue
        lid = int(z[f"pick|{name}"])
        for j, m in enumerate(mods):
            ax = fig.add_subplot(L[i, j])
            spec_sal(ax, z[f"{lid}|spec"], z[f"{lid}|{m}|sal"],
                     title=f"{MODEL_NAMES[m]}" + (f": {str(z[f'{lid}|meta'][0])}" if j == 0 else ""), colour=COLOURS[m])
            bx = z[f"{lid}|box"]
            ax.add_patch(Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2], fill=False, ec=CLASS_COL["d"], lw=1.8,
                                   ls="--"))
            if j == 0:
                ax.set_yticks([26, 50, 100])
                ax.set_ylabel(f"D-call {lab}\nHz", fontsize=12)
    ax = fig.add_subplot(Rg[0])
    y = 0.0
    yt, yl = [], []
    for m in mods:
        p = M[M.owner == m]
        mi = p[p.set == "pair_miss"].set_index("pair").label_id
        hi = p[p.set == "pair_hit"].set_index("pair").label_id
        idx = mi.index.intersection(hi.index)
        r = R[R.model == m].set_index("label_id")
        if len(idx) < 3:
            continue
        a, b = r.loc[hi.loc[idx].to_numpy()], r.loc[mi.loc[idx].to_numpy()]
        try:
            dur = common.load_table("labels_wide_loso", phase=1).set_index("label_id").duration
            da, db = float(dur.reindex(a.index).median()), float(dur.reindex(b.index).median())
        except Exception:       # noqa: BLE001
            da = db = np.nan
        ca, cb = float((a.share_box / a.area_box).median()), float((b.share_box / b.area_box).median())
        for d, lab, yy in ((a, "found", y + 0.42), (b, "missed", y)):
            left = 0.0
            for v, col in ((d.share_box.median(), CLASS_COL["d"]), (d.share_z.median(), ORANGE),
                           (d.share_rest.median(), PALE)):
                ax.barh(yy, 100 * v, left=left, color=col, height=0.36)
                left += 100 * v
            yt.append(yy)
            yl.append(f"{MODEL_NAMES[m]} {lab}")
        ax.text(101, y + 0.21, f"box {ca:.1f}x -> {cb:.1f}x\nits area\ncalls {da:.1f} -> {db:.1f} s", va="center",
                fontsize=9.5, color=INK, linespacing=1.15)
        y -= 1.2
    ax.set_yticks(yt, yl, fontsize=10.5)
    ax.set_xlim(0, 132)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("% of the saliency within 10 s of the call", fontsize=11)
    ax.set_title("where the models look: missed vs found D-calls\n(pairs matched on SNR)", fontsize=12, loc="left")
    ax.legend(handles=[Patch(color=CLASS_COL["d"], label="in the call box"), Patch(color=ORANGE, label="24 to 28 Hz"),
                       Patch(color=PALE, label="elsewhere")], fontsize=10, loc="upper center",
              bbox_to_anchor=(0.45, -0.22), ncol=3)
    ax.grid(False)
    ax = fig.add_subplot(Rg[1])
    if A is not None and len(A):
        g = A.groupby(["set", "pair"])[["same_call", "other_call"]].median()
        pairs = ["nave-whalevad", "nave-yolo", "whalevad-yolo"]
        names = {"nave-whalevad": "NAVE / Whale-VAD", "nave-yolo": "NAVE / YOLO", "whalevad-yolo": "Whale-VAD / YOLO"}
        yy = np.arange(len(pairs))[::-1]
        for k, (st, col, off) in enumerate((("hit_all", INK, 0.18), ("miss_all", MID, -0.18))):
            for y0, pr in zip(yy, pairs):
                if (st, pr) not in g.index:
                    continue
                v, b = g.loc[(st, pr), "same_call"], g.loc[(st, pr), "other_call"]
                ax.barh(y0 + off, v, height=0.32, color=col)
                if np.isfinite(b):
                    ax.plot([b, b], [y0 + off - 0.17, y0 + off + 0.17], color=ORANGE, lw=2.5)
        ax.set_yticks(yy, [names[p] for p in pairs], fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_xlabel("agreement of the saliency maps (Spearman)", fontsize=11)
        ax.set_title("do the explanations agree?", fontsize=12, loc="left")
        ax.legend(handles=[Patch(color=INK, label="calls all found"), Patch(color=MID, label="calls all missed"),
                           plt.Line2D([], [], color=ORANGE, lw=2.5, label="same models, another call")], fontsize=10,
                  loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2)
        ax.grid(False)
    save(fig, "24_misses", "20g_misses")


def s24b_frontend():
    f = common.ROOT / "lecture" / "misses.npz"
    R = table("lecture_misses")
    if not f.exists() or R is None or "pick|hit_all" not in np.load(f).files:
        return
    z = np.load(f)
    lid = int(z["pick|hit_all"])
    mods = ("nave", "whalevad", "yolo")
    layer = {"nave": {"first": "FDY filterbank (41 freq bins)", "last": "end of FDY stem (3 bins)"},
             "whalevad": {"first": "first CNN block (14 bins)", "last": "end of CNN (3 bins)"},
             "yolo": {"first": "backbone b3", "last": "neck n3"}}
    fig, axs = plt.subplots(3, 3, figsize=(W + 4, H + 6), gridspec_kw={"hspace": 0.32, "wspace": 0.08})
    for j, m in enumerate(mods):
        r = R[R.model == m]
        for i, (key, lab, pre) in enumerate((("sal", "input gradient", ""), ("cam_first", "Grad-CAM, " + layer[m]["first"],
                                             "first_"), ("cam_last", "Grad-CAM, " + layer[m]["last"], "last_"))):
            ax = axs[i, j]
            k = f"{lid}|{m}|{key}"
            if k not in z.files:
                ax.axis("off")
                continue
            spec_sal(ax, z[f"{lid}|spec"], z[k], title=f"{MODEL_NAMES[m]}: {lab}", colour=COLOURS[m])
            bx = z[f"{lid}|box"]
            ax.add_patch(Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2], fill=False, ec=CLASS_COL["d"], lw=1.8,
                                   ls="--"))
            if j == 0:
                ax.set_yticks([26, 50, 100])
                ax.set_ylabel("Hz")
            if f"{pre}share_box" in r.columns:
                txt = f"all {len(r)} calls: box {100 * r[f'{pre}share_box'].median():.0f} %, 24 to 28 Hz " \
                      f"{100 * r[f'{pre}share_z'].median():.0f} %"
                if pre:
                    txt += f", agrees with input gradient {r[f'{pre}vs_input'].median():.2f}"
                ax.text(0.01, 0.02, txt, transform=ax.transAxes, fontsize=9.5, color=INK,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    fig.text(0.12, 0.985, f"One D-call all three found ({str(z[f'{lid}|meta'][0])}): input gradient against Grad-CAM at the "
             "first and the last layer of the front end", fontsize=13, color=INK, va="top")
    save(fig, "24b_frontend", "20h_frontend")


# =============================================================================== talk versions

def t0_hero():
    """Input-output example: one 60 s dev recording, the labels, and what each model outputs over time."""
    hf = common.ROOT / "lecture" / "hero.npz"
    cf, sf = common.ROOT / "neurons" / "cells.npz", common.ROOT / "neurons" / "stretches.parquet"
    tracks, found = {}, {}
    if hf.exists():
        z = np.load(hf)
        P, labels, title = z["spec"].astype(np.float32), z["labels"], f"{str(z['dataset'])}, dev recording, 60 s"
        for m in ("yolo", "whalevad", "nave"):
            if f"track_{m}" in z.files:
                tracks[m] = z[f"track_{m}"]
                found[m] = z[f"found_{m}"]
    elif cf.exists() and sf.exists():
        c, S = np.load(cf), pd.read_parquet(sf).reset_index(drop=True)
        i = int(np.nonzero((S.cls == "d").to_numpy())[0][0])
        P = c[f"spec_{i}"].astype(np.float32)
        labels = np.array([[a, b, np.nan, np.nan, k] for a, b, k in c[f"labels_{i}"]], np.float32)
        title = f"{S.loc[i, 'dataset']}, dev recording, 60 s"
        for m in ("whalevad", "nave"):
            tracks[m] = c[f"probs_{m}_{i}"]
    else:
        return
    models = [m for m in ("yolo", "whalevad", "nave")]
    fig = plt.figure(figsize=(W + 4, H + 3.6))
    gs = GridSpec(1 + len(models), 1, height_ratios=[1.6] + [0.62] * len(models), hspace=0.18, figure=fig, left=0.08,
                  right=0.97, top=0.93, bottom=0.08)
    ax = fig.add_subplot(gs[0])
    nb = int(round(80 / 125 * (P.shape[0] - 1))) + 1
    lo, hi = np.percentile(P[:nb], [35, 99.6])
    ax.imshow(P[:nb], origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi, extent=[0, 60, 0, 80])
    for t0, t1, f0, f1, k in labels:
        c = CLASS_COL[CLASSES[int(k)]]
        if np.isfinite(f0):
            ax.add_patch(Rectangle((t0, f0), t1 - t0, min(f1, 80) - f0, fill=False, ec=c, lw=1.6, ls="--"))
        else:
            ax.axvspan(t0, t1, ymin=0.96, ymax=1.0, color=c, lw=0)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 80)
    ax.set_yticks([0, 26, 50, 80])
    ax.set_ylabel("Hz")
    ax.set_xticks([])
    ax.grid(False)
    ax.set_title(f"input: {title}  (dashed boxes: the labelled calls)", fontsize=13, loc="left")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=CLASS_COL[c], lw=2.5, ls="--", label=CLASS_SHORT[c]) for c in CLASSES],
              loc="upper right", fontsize=11, ncol=3, framealpha=0.9)
    for j, m in enumerate(models):
        ax = fig.add_subplot(gs[1 + j])
        for t0, t1, f0, f1, k in labels:
            ax.axvspan(t0, t1, color=CLASS_COL[CLASSES[int(k)]], alpha=0.10, lw=0)
        if m in tracks:
            T = np.asarray(tracks[m], np.float32)
            t = np.arange(T.shape[0]) * 60.0 / T.shape[0]
            for k, c in enumerate(CLASSES):
                ax.plot(t, T[:, k], color=CLASS_COL[c], lw=1.6)
            if m in found and len(found[m]) == len(labels):
                n = int(np.sum(found[m]))
                for (t0, t1, _, _, k), ok in zip(labels, found[m]):
                    c = CLASS_COL[CLASSES[int(k)]]
                    ax.scatter([0.5 * (t0 + t1)], [1.1], s=55, marker="o", facecolor=c if ok else "white", edgecolor=c,
                               lw=1.6, zorder=5, clip_on=False)
                ax.text(60.5, 0.5, f"found\n{n} of {len(labels)}", fontsize=11, color=COLOURS[m], va="center")
        else:
            ax.text(30, 0.5, "YOLO's boxes: run lecture hero on the server", ha="center", va="center", fontsize=11,
                    color=GREY)
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 1.18)
        ax.set_yticks([0, 1])
        ax.set_ylabel(MODEL_NAMES[m], fontsize=12, color=COLOURS[m], fontweight="bold", rotation=0, ha="right", va="center")
        ax.grid(False)
        if j < len(models) - 1:
            ax.set_xticks([])
        else:
            ax.set_xlabel("s", fontsize=11)
    fig.text(0.08, 0.005, "output: each model's score per call type over time (lines); filled / open dot = labelled call "
             "found / missed in Phase I", fontsize=11, color=GREY)
    save(fig, "0_hero", "21a_hero")


def t18_saliency_talk():
    from scipy.ndimage import gaussian_filter
    f, fy = common.ROOT / "lecture" / "saliency.npz", common.ROOT / "lecture" / "saliency_yolo.npz"
    F = [d for d in (table("lecture_flatten"), table("lecture_flatten_yolo")) if d is not None]
    T = [d for d in (table("lecture_tone"), table("lecture_tone_yolo")) if d is not None]
    if not f.exists() or not F:
        return
    F, T = pd.concat(F, ignore_index=True), pd.concat(T, ignore_index=True) if T else None
    z = np.load(f)
    zy = np.load(fy) if fy.exists() else None
    fig = plt.figure(figsize=(W + 4, H + 1.6))
    gs = GridSpec(1, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.12, figure=fig, left=0.06, right=0.98, top=0.86,
                  bottom=0.14)
    maps = [("nave", z.get("avg_sal|nave|d") if hasattr(z, "get") else z["avg_sal|nave|d"]),
            ("whalevad", z["avg_sal|whalevad|d"]),
            ("yolo", zy["avg_sal|yolo|d"] if zy is not None and "avg_sal|yolo|d" in zy.files else None)]
    for j, (m, A) in enumerate(maps):
        ax = fig.add_subplot(gs[j])
        if A is None:
            ax.axis("off")
            continue
        nb = int(round(100 / 125 * 128)) + 1
        A = gaussian_filter(np.asarray(A, np.float64), (0.6, 1.0))[:nb]
        cm = LinearSegmentedColormap.from_list(m, ["#FFFFFF", COLOURS[m], "#2B1406" if m == "nave" else
                                                   ("#012636" if m == "whalevad" else "#1F2327")])
        ax.imshow(A, origin="lower", aspect="auto", cmap=cm, vmin=np.percentile(A, 5), vmax=np.percentile(A, 99.7),
                  extent=[-10, 10, 0, 100])
        ax.set_title(f"{MODEL_NAMES[m]}", fontsize=15, color=COLOURS[m], fontweight="bold")
        ax.set_xticks([-10, 0, 10])
        ax.set_xlabel("s from the D-call", fontsize=11)
        ax.set_yticks([0, 26, 50, 100] if j == 0 else [])
        if j == 0:
            ax.set_ylabel("Hz")
        ax.grid(False)
        z_marks(ax, -10, 10)
        if j == 0:
            ax.annotate("Z chorus\n(26 Hz)", xy=(-2.5, 26), xytext=(-9.3, 12), fontsize=11, color=DARK_ORANGE,
                        arrowprops=dict(arrowstyle="->", color=DARK_ORANGE, lw=1.4))
            ax.annotate("D-call", xy=(0.5, 62), xytext=(4, 88), fontsize=11, color=CLASS_COL["d"],
                        arrowprops=dict(arrowstyle="->", color=CLASS_COL["d"], lw=1.4))
    fig.text(0.06, 0.93, "where the D score reacts, averaged over 60 real D-calls (saliency)", fontsize=13, color=INK)
    ax = fig.add_subplot(gs[3])
    mods = [m for m in ("nave", "whalevad", "yolo") if ((F.model == m) & (F.cls == "d")).any()]
    y = np.arange(len(mods))[::-1]
    for yy, m in zip(y, mods):
        d = F[(F.model == m) & (F.cls == "d")]
        ax.barh(yy + 0.17, 100 * d.drop_z.median(), height=0.32, color=COLOURS[m])
        ax.barh(yy - 0.17, 100 * d.drop_ctrl.median(), height=0.32, color=PALE)
        ax.text(max(100 * d.drop_z.median(), 0) + 0.3, yy + 0.17, f"{100 * d.drop_z.median():.1f} %", va="center",
                fontsize=11, color=COLOURS[m], fontweight="bold")
    ax.set_yticks(y, [MODEL_NAMES[m] for m in mods], fontsize=12)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-1, 9)
    ax.set_xlabel("D score lost when 24 to 28 Hz is taken away\n(grey: 100 to 104 Hz taken away)", fontsize=11)
    ax.set_title("taking the chorus away", fontsize=13, loc="left")
    ax.grid(False)
    if T is not None:
        u = T[(T.model == "nave") & (T.output == "d")]
        if len(u):
            ax.text(-0.9, -0.95, f"a 26 Hz tone alone raises NAVE's D output\n{u.tone_26.median() / max(u.none.median(), 1e-6):.0f} "
                    f"times ({u.none.median():.3f} to {u.tone_26.median():.3f})", fontsize=11, color=INK, va="top")
    save(fig, "18t_saliency_talk", "21b_saliency_talk")


def t24_misses_talk():
    f = common.ROOT / "lecture" / "misses.npz"
    R, M = table("lecture_misses"), table("lecture_misses_sets")
    if not f.exists() or R is None or M is None:
        return
    z = np.load(f)
    mods = ("yolo", "whalevad", "nave")
    fig = plt.figure(figsize=(W + 4, H + 1.6))
    gs = GridSpec(1, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.12, figure=fig, left=0.06, right=0.98, top=0.86,
                  bottom=0.14)
    if "pick|miss_all" in z.files:
        lid = int(z["pick|miss_all"])
        for j, m in enumerate(mods):
            ax = fig.add_subplot(gs[j])
            spec_sal(ax, z[f"{lid}|spec"], z[f"{lid}|{m}|sal"], title=MODEL_NAMES[m], colour=COLOURS[m])
            ax.title.set_fontsize(15)
            bx = z[f"{lid}|box"]
            ax.add_patch(Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2], fill=False, ec=CLASS_COL["d"], lw=1.8,
                                   ls="--"))
            if j == 0:
                ax.set_yticks([26, 50, 100])
                ax.set_ylabel("Hz")
        fig.text(0.06, 0.93, f"a D-call all three models missed ({str(z[f'{lid}|meta'][0])}): orange = where each model looks",
                 fontsize=13, color=INK)
    ax = fig.add_subplot(gs[3])
    try:
        dur = common.load_table("labels_wide_loso", phase=1).set_index("label_id").duration
    except Exception:       # noqa: BLE001
        dur = None
    y = np.arange(3)[::-1]
    for yy, m in zip(y, ("nave", "whalevad", "yolo")):
        p = M[M.owner == m]
        mi = p[p.set == "pair_miss"].set_index("pair").label_id
        hi = p[p.set == "pair_hit"].set_index("pair").label_id
        idx = mi.index.intersection(hi.index)
        r = R[R.model == m].set_index("label_id")
        a, b = r.loc[hi.loc[idx].to_numpy()], r.loc[mi.loc[idx].to_numpy()]
        ca, cb = float((a.share_box / a.area_box).median()), float((b.share_box / b.area_box).median())
        ax.barh(yy + 0.17, ca, height=0.32, color=COLOURS[m])
        ax.barh(yy - 0.17, cb, height=0.32, color=COLOURS[m], alpha=0.45)
        ax.text(ca + 0.15, yy + 0.17, f"found {ca:.1f}x", va="center", fontsize=10.5, color=INK)
        txt = f"missed {cb:.1f}x"
        if dur is not None:
            txt += f"  (calls {dur.reindex(b.index).median():.1f} s vs {dur.reindex(a.index).median():.1f} s)"
        ax.text(cb + 0.15, yy - 0.17, txt, va="center", fontsize=10.5, color=INK)
    ax.set_yticks([])
    for yy, m in zip(y, ("nave", "whalevad", "yolo")):
        ax.text(0.1, yy + 0.42, MODEL_NAMES[m], fontsize=12, color=COLOURS[m], fontweight="bold", va="bottom")
    ax.set_ylim(-0.6, 2.95)
    ax.set_xlim(0, 14)
    ax.axvline(1, color=MID, lw=1, ls=":")
    ax.set_xlabel("saliency inside the call box,\nper unit of its area (1 = no focus)", fontsize=11)
    ax.set_title("60 missed vs 60 found D-calls\nof the same SNR", fontsize=13, loc="left")
    ax.grid(False)
    save(fig, "24t_misses_talk", "21c_misses_talk")


def t9_summary():
    rows = [("yolo", ["a line in the picture,\nat any pitch: an 8 s tone at\n102 Hz counts as a Z-call",
                      "only the call box;\nthe Z chorus gets in its way\n(Z score +43 % without it)",
                      "short, faint D-calls,\nwhich it still looks at"]),
            ("whalevad", ["a tone at the training pitch;\ncalls 1 Hz lower are lost\n(the 2019/20 calls)",
                          "a few seconds around the call;\nfinds a quarter of its D-calls\nthrough the chorus (-5 % without)",
                          "short, faint D-calls;\nD recall 12 %"]),
            ("nave", ["a tone at the training pitch,\nsame edge 1 Hz below;\ndraws real calls when asked",
                      "the whole minute: finds 58 % of\nits D-calls through the 26 Hz\nchorus; loud stretches hide calls",
                      "short, faint D-calls, looks\nright at them; confident false\nalarms look like real calls"])]
    heads = ["the call itself", "around the call", "when it fails"]
    fig, ax = plt.subplots(figsize=(W + 4, H + 1.2))
    ax.set_xlim(0, 3.6)
    ax.set_ylim(0, 3.5)
    ax.axis("off")
    for j, h in enumerate(heads):
        ax.text(0.6 + j + 0.5, 3.3, h, ha="center", va="center", fontsize=17, fontweight="bold", color=INK)
    for i, (m, cells) in enumerate(rows):
        y = 2.5 - i
        ax.text(0.55, y, MODEL_NAMES[m], ha="right", va="center", fontsize=18, fontweight="bold", color=COLOURS[m])
        for j, txt in enumerate(cells):
            ax.add_patch(FancyBboxPatch((0.62 + j, y - 0.42), 0.96, 0.84, boxstyle="round,pad=0.01",
                                        fc=COLOURS[m], alpha=0.10, ec=COLOURS[m], lw=1.2))
            ax.text(0.6 + j + 0.5, y, txt, ha="center", va="center", fontsize=12.5, color=INK, linespacing=1.3)
    save(fig, "9_summary", "21d_summary")


def g_gallery():
    from . import gallery
    gallery.figures()


def g_shortcut():
    from . import cue, fix, shortcut
    shortcut.figures()
    fix.figures()
    cue.figures()


SLIDES = {1: s1_pitch_window, 2: s2_stimuli, 3: s3_faint, 4: s4_context_example, 5: s5_context_reach,
          6: s6_nave_parts, 7: s7_wvad_units, 8: s8_fa_atlas, 9: s9_unit_atlas, 10: s10_nave_channels,
          11: s11_type_structure, 12: s12_training_paths,
          13: s13_fa_average, 14: s14_ice, 15: s15_shap, 16: s16_neurons, 17: s17_dream,
          18: s18_saliency, 19: s19_tcav, 20: s20_tree, 21: s21_neighbours, 22: s22_depth, 23: s18b_yolo,
          24: s24_misses, 25: s24b_frontend, 26: t0_hero, 27: t18_saliency_talk, 28: t24_misses_talk,
          29: t9_summary, 30: g_gallery, 31: g_shortcut}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", type=int, choices=list(SLIDES))
    a = p.parse_args(argv)
    for k in a.only or SLIDES:
        SLIDES[k]()


if __name__ == "__main__":
    main()
