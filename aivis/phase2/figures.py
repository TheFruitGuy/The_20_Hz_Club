"""All Phase II figures, made from the tables in outputs/phase2/tables (results/phase2/figures, PNG + PDF).

    python -m aivis.phase2.figures [--only 7a 8b ...]

Every figure is skipped when its table does not exist yet. Colours and font follow the Phase I slides:
YOLO grey, Whale-VAD teal, NAVE orange; classes green (BMABZ), red (D), blue (BP). Every figure with more
than one series has a legend or labels, so identity never rests on colour alone.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from . import common              # noqa: E402
from .common import CLASS_COLOURS, CLASSES, COLOURS, FIGURES, MODEL_NAMES, MODELS, say   # noqa: E402

# the palette of the Phase I slides (aivis.phase1.slidefigs)
TEAL, ORANGE, INK, GREY, MID, LIGHT, GRID, PALE, TINT = ("#026E97", "#E8702A", "#1F2327", "#5B6770", "#8A949C",
                                                       "#F1F3F5", "#E3E7EA", "#C9D0D5", "#E8F2F6")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.edgecolor": PALE, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY, "text.color": INK,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 160, "figure.dpi": 100})
CLASS_NAMES = {"bmabz": "BMABZ", "d": "D", "bp": "BP"}


def tag(msg):
    say("figures", msg)


def table(name: str) -> pd.DataFrame | None:
    f = common.TABLES / f"{name}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    tag(name)


def model_legend(ax, models=MODELS, **kw):
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=COLOURS[m], marker="o", lw=2) for m in models], [MODEL_NAMES[m] for m in models], **kw)


# ------------------------------------------------------------------------------ idea 7

def fig_7a():
    e = table("evidence")
    if e is None:
        return
    r = e[(e.method == "rise") & (e.variant == "orig")]
    cats = r.groupby("category").share_box.mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(cats) + 1.4))
    y = np.arange(len(cats))
    for k, m in enumerate(MODELS):
        g = r[r.model == m].groupby("category").share_box.mean().reindex(cats)
        ax.scatter(g.values, y + (k - 1) * 0.22, color=COLOURS[m], s=36, zorder=3, edgecolor="white", linewidth=1)
    area = r.groupby("category").area_box.mean().reindex(cats)
    ax.scatter(area.values, y, marker="|", color=INK, s=120, zorder=2, label="area of the box")
    ax.set_yticks(y, cats)
    ax.set_xlabel("share of the positive RISE relevance inside the event box")
    ax.set_title("7a  How much of the evidence lies in the call itself")
    model_legend(ax, loc="lower right")
    ax.text(0.99, 0.01, "| = share the box would get if relevance were spread evenly", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color=GREY)
    save(fig, "7a_evidence_in_box")


def fig_7b():
    e, iv = table("evidence"), table("interventions")
    if e is None or iv is None:
        return
    r = e[(e.method == "rise") & (e.variant == "orig")].merge(iv[["event_id", "variant", "model", "box_removed_rel"]],
                                                              on=["event_id", "variant", "model"])
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharex=True, sharey=True)
    for ax, m in zip(axs, MODELS):
        g = r[r.model == m]
        ax.scatter(g.share_box, 1 - g.box_removed_rel, color=COLOURS[m], s=16, alpha=0.8, edgecolor="white", linewidth=0.5)
        rho = common.rank_corr(g.share_box.to_numpy(), (1 - g.box_removed_rel).to_numpy())
        ax.set_title(f"{MODEL_NAMES[m]}  (Spearman {rho:.2f})" if np.isfinite(rho) else MODEL_NAMES[m])
        ax.set_xlabel("RISE share inside the box")
    axs[0].set_ylabel("score drop when the box is replaced\n(1 = down to the background score)")
    fig.suptitle("7b  Attribution against intervention: two techniques that should agree", y=1.03, fontweight="bold")
    save(fig, "7b_share_vs_box_removal")


def fig_7c():
    e = table("evidence")
    if e is None or "rand_corr" not in e:
        return
    r = e.dropna(subset=["rand_corr"])
    if r.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    labels = []
    for k, (m, meth) in enumerate([(m, me) for m in MODELS for me in ("rise", "ig")]):
        v = r[(r.model == m) & (r.method == meth)].rand_corr.to_numpy()
        ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, color=COLOURS[m], s=14)
        if len(v):
            ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color=INK, lw=2)
        labels.append(f"{MODEL_NAMES[m]}\n{meth.upper()}")
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("rank correlation, trained vs\nrandomised weights")
    ax.set_title("7c  Sanity check: maps must change when the weights are randomised")
    save(fig, "7c_sanity_randomised")


def fig_7d():
    ev = table("evidence")
    maps = common.ROOT / "evidence" / "maps"
    if ev is None or not maps.exists():
        return
    picks = []
    ref = ev[(ev.category == "ref_hit_all") & (ev.variant == "orig")]
    for c in CLASSES:
        ids = ref[ref.cls == c].event_id.unique()
        if len(ids):
            picks.append(ids[0])
    picks = [p for p in picks if (maps / f"{p}_orig.npz").exists()]
    if not picks:
        return
    fig, axs = plt.subplots(len(picks), 4, figsize=(12, 2.4 * len(picks)), squeeze=False)
    for i, eid in enumerate(picks):
        z = np.load(maps / f"{eid}_orig.npz")
        t0, t1, f0, f1 = z["box"]
        lo, hi = max(0, t0 - 15), min(60, t1 + 15)
        tt = common.grid_times(z["spec_db"].shape[1])
        sel = (tt >= lo) & (tt <= hi)
        ext = [tt[sel][0], tt[sel][-1], 0, 125]
        sp = z["spec_db"].astype(float)[:, sel]
        axs[i, 0].imshow(sp, origin="lower", aspect="auto", extent=ext, cmap="Greys", vmin=np.percentile(sp, 5), vmax=np.percentile(sp, 99.5))
        axs[i, 0].set_title(f"{eid} {CLASS_NAMES[str(z['cls'])]}: spectrogram", fontsize=9)
        for j, m in enumerate(MODELS):
            ax = axs[i, j + 1]
            rel = z[f"rise_{m}"].astype(float)[:, sel]
            v = np.nanpercentile(np.abs(rel), 99) or 1
            ax.imshow(rel, origin="lower", aspect="auto", extent=ext, cmap="RdBu_r", vmin=-v, vmax=v)
            ax.set_title(f"{MODEL_NAMES[m]} RISE", fontsize=9, color=INK)
        for ax in axs[i]:
            ax.add_patch(plt.Rectangle((t0, f0), t1 - t0, f1 - f0, fill=False, ec="#111111", lw=1.2, ls="--"))
            ax.set_ylim(0, 125)
            ax.grid(False)
        axs[i, 0].set_ylabel("Hz")
    for ax in axs[-1]:
        ax.set_xlabel("s in the clip")
    fig.suptitle("7d  Example maps (red = keeping this part raises the score, blue = lowers it; dashed = label)",
                 y=1.01, fontweight="bold")
    save(fig, "7d_example_maps")


def fig_7e():
    ig = table("ig_channels")
    if ig is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for ax, m in zip(axs, ("whalevad", "nave")):
        g = ig[ig.model == m]
        if g.empty:
            continue
        chans = list(dict.fromkeys(g.channel))
        variants = [v for v in ("orig", "level+20") if v in set(g.variant)]
        w = 0.8 / max(len(variants), 1)
        for k, v in enumerate(variants):
            s = g[g.variant == v].groupby("channel").share_abs.mean().reindex(chans)
            ax.bar(np.arange(len(chans)) + (k - (len(variants) - 1) / 2) * w, s.values, width=w * 0.92,
                   color=COLOURS[m], alpha=1.0 if v == "orig" else 0.45, label=v)
        ax.set_xticks(range(len(chans)), chans)
        ax.set_title(MODEL_NAMES[m])
        ax.legend()
    axs[0].set_ylabel("share of |IG attribution|")
    fig.suptitle("7e  Which input channel carries the evidence (orig and +20 dB)", y=1.03, fontweight="bold")
    save(fig, "7e_ig_channels")


def fig_7f():
    e = table("evidence")
    if e is None:
        return
    r = e[(e.method == "rise") & e.variant.str.startswith("paste")].copy()
    if r.empty:
        return
    r["shift"] = r.variant.str[5:].astype(float)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for m in MODELS:
        g = r[r.model == m]
        ref = g[g["shift"] == 0].set_index("event_id")
        g = g.assign(dc=g.centroid_hz - g.event_id.map(ref.centroid_hz),
                     ds=g.score_orig / g.event_id.map(ref.score_orig).where(lambda s: s > 1e-6))
        a = g.groupby("shift")[["dc", "ds"]].median()
        axs[0].plot(a.index, a.dc, color=COLOURS[m], marker="o", label=MODEL_NAMES[m])
        axs[1].plot(a.index, a.ds, color=COLOURS[m], marker="o", label=MODEL_NAMES[m])
    lim = np.array([r["shift"].min(), r["shift"].max()])
    axs[0].plot(lim, lim, color=GREY, lw=1, ls="--", label="follows the call")
    axs[0].set_xlabel("shift of the pasted call (Hz)")
    axs[0].set_ylabel("move of the relevance centroid (Hz)")
    axs[1].set_xlabel("shift of the pasted call (Hz)")
    axs[1].set_ylabel("score / score at 0 Hz")
    axs[0].legend(fontsize=8)
    fig.suptitle("7f  Kerguelen Z-calls shifted: does the evidence follow the call? (C6)", y=1.03, fontweight="bold")
    save(fig, "7f_drift_evidence")


def fig_7g():
    e = table("evidence")
    if e is None:
        return
    r = e[(e.method == "rise") & (e.variant == "orig") & e.box_second_half.notna()]
    if r.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    for k, c in enumerate(CLASSES):
        for j, m in enumerate(MODELS):
            v = r[(r.cls == c) & (r.model == m)].box_second_half
            if len(v):
                x = k + (j - 1) * 0.25
                ax.bar(x, v.mean(), width=0.22, color=COLOURS[m], label=MODEL_NAMES[m] if k == 0 else None)
                ax.errorbar(x, v.mean(), yerr=v.std() / np.sqrt(max(len(v), 1)), color=INK, lw=1, capsize=2)
    ax.axhline(0.5, color=GREY, lw=1, ls="--")
    ax.set_xticks(range(3), [CLASS_NAMES[c] for c in CLASSES])
    ax.set_ylabel("share of the in-box relevance\nin the second half of the call")
    ax.set_title("7g  Which half of a call carries the decision (C2)")
    ax.legend()
    save(fig, "7g_call_halves")


# ------------------------------------------------------------------------------ idea 8

def fig_8a():
    erf = table("span_erf")
    f = common.ROOT / "span" / "profiles.npz"
    if erf is None or not f.exists():
        return
    z = np.load(f)
    lag = np.arange(-37.5, 22.5, 0.02)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    for ax, c in zip(axs, CLASSES):
        ids = erf[erf.cls == c].event_id.unique()
        for m in MODELS:
            prof = [z[f"{i}_{m}"] for i in ids if f"{i}_{m}" in z.files]
            if not prof:
                continue
            P = np.stack([p[:len(lag)] / max(p.sum(), 1e-12) for p in prof if len(p) >= len(lag)])
            if len(P):
                y = np.convolve(P.mean(0) / 0.02, np.ones(25) / 25, mode="same")      # 0.5 s running mean
                ax.plot(lag, y, color=COLOURS[m], lw=1.5, label=MODEL_NAMES[m])
        d = erf[erf.cls == c].duration.median()
        ax.axvspan(-d / 2, d / 2, color="#EFEFEF", zorder=0)
        ax.set_title(f"{CLASS_NAMES[c]} (grey: median call length)")
        ax.set_xlabel("s from the call centre")
        ax.set_xlim(-30, 20)
    axs[0].set_ylabel("gradient mass per s")
    axs[0].legend()
    fig.suptitle("8a  Effective receptive field: where the gradient of the event score lands", y=1.03, fontweight="bold")
    save(fig, "8a_receptive_field")


def fig_8b():
    t = table("span_context")
    if t is None:
        return
    both = t[t.context.str.startswith("both")].copy()
    both["d"] = both.context.str[4:].astype(float)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    for ax, c in zip(axs, CLASSES):
        for m in MODELS:
            g = both[(both.cls == c) & (both.model == m)].groupby("d").retention.median()
            if len(g):
                ax.plot(g.index, g.values, color=COLOURS[m], marker="o", ms=4, label=MODEL_NAMES[m])
            for k, (nm, mk) in enumerate((("past10", "<"), ("future10", ">"))):
                v = t[(t.cls == c) & (t.model == m) & (t.context == nm)].retention.median()
                if np.isfinite(v):
                    ax.scatter(10.6 + 0.6 * k, v, marker=mk, color=COLOURS[m], s=30)
        ax.axhline(1, color=GREY, lw=1, ls="--")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_title(CLASS_NAMES[c])
        ax.set_xlabel("context kept on each side (s)")
    axs[0].set_ylabel("score retained")
    axs[0].legend()
    fig.suptitle("8b  How much context each model needs (perturbation counterpart of 8a)", y=1.03, fontweight="bold")
    fig.text(0.5, -0.06, "markers at the right: < only the 10 s before the call kept, > only the 10 s after it",
             ha="center", fontsize=8, color=GREY)
    save(fig, "8b_context")


def fig_8c():
    t = table("span_direction")
    if t is None:
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    cols = [("forward_off_rel", "forward (past) off", 1.0), ("backward_off_rel", "backward (future) off", 0.5),
            ("both_off_rel", "both off", 0.2)]
    for k, c in enumerate(CLASSES):
        g = t[t.cls == c]
        for j, (col, lab, al) in enumerate(cols):
            ax.bar(k + (j - 1) * 0.25, g[col].median(), width=0.22, color=COLOURS["whalevad"], alpha=al, label=lab if k == 0 else None)
    ax.axhline(1, color=GREY, lw=1, ls="--")
    ax.set_xticks(range(3), [CLASS_NAMES[c] for c in CLASSES])
    ax.set_ylabel("score / original score")
    ax.set_title("8c  Whale-VAD: one direction of the last BiLSTM layer switched off")
    ax.legend(fontsize=8)
    save(fig, "8c_bilstm_direction")


def fig_8d():
    t = table("span_attention")
    if t is None:
        return
    fig, axs = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    blocks = sorted(t.block.unique())
    shades = np.linspace(0.35, 1.0, len(blocks))
    for ax, c in zip(axs, CLASSES):
        g = t[t.cls == c]
        for b, al in zip(blocks, shades):
            s = g[(g.block == b) & (g.kind == "event")].groupby(["event_id", "lag"]).mass.mean().groupby("lag").mean()
            ax.plot(s.index, s.values, color=COLOURS["nave"], alpha=al, lw=1.2, label=f"block {b}")
        s = g[g.kind == "background"].groupby(["event_id", "lag"]).mass.mean().groupby("lag").mean()
        ax.plot(s.index, s.values, color=GREY, lw=1, ls="--", label="background")
        if c == "bp":
            for x in (-13, 13):
                ax.axvline(x, color=CLASS_COLOURS["bp"], lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_xlim(-40, 40)
        ax.set_title(CLASS_NAMES[c] + (" (dotted: 13 s pulse interval)" if c == "bp" else ""))
        ax.set_xlabel("lag key - query (s)")
    axs[0].set_ylabel("attention mass per 0.5 s (mean over heads)")
    axs[0].legend(fontsize=7)
    fig.suptitle("8d  NAVE: how far the attention reaches from the frames of a call", y=1.03, fontweight="bold")
    save(fig, "8d_nave_attention")


def fig_8e():
    t = table("span_psa")
    if t is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9, 3))
    for ax, axis, unit in zip(axs, ("time", "freq"), ("s", "Hz")):
        g = t[t.axis == axis]
        for c in CLASSES:
            s = g[g.cls == c].groupby("dist").mass.mean()
            if len(s):
                ax.plot(s.index, s.values, color=CLASS_COLOURS[c], marker="o", ms=3, label=CLASS_NAMES[c])
        ax.set_xlabel(f"distance from the box ({unit})")
        ax.set_title(f"along {axis}")
    axs[0].set_ylabel("attention mass")
    axs[0].legend()
    fig.suptitle("8e  YOLO C2PSA (stride 32): where the tokens inside a box attend", y=1.03, fontweight="bold")
    save(fig, "8e_yolo_psa")


# ------------------------------------------------------------------------------ idea 9

def fig_9a():
    P = table("represent_probes")
    if P is None:
        return
    tasks = [("site_bg", "all", "site from background"), ("split_bg", "all", "train / dev / eval site"),
             ("class", "all", "class"), ("fine", "d", "D: bmd vs bpd"), ("fine", "bmabz", "BMABZ fine label"),
             ("snr", "d", "D: SNR tertile")]
    tasks = [t for t in tasks if ((P.task == t[0]) & (P.subset == t[1])).any()]
    if not tasks:
        return
    fig, axs = plt.subplots(1, len(tasks), figsize=(3 * len(tasks), 3), sharey=True, squeeze=False)
    for ax, (task, sub, title) in zip(axs[0], tasks):
        g = P[(P.task == task) & (P.subset == sub)]
        for m in MODELS:
            h = g[g.model == m].sort_values("depth_index")
            if len(h):
                ax.plot(h.depth_index, h.lin_mean, color=COLOURS[m], marker="o", ms=4, label=MODEL_NAMES[m])
                ax.plot(h.depth_index, h.shuffled_mean, color=COLOURS[m], lw=0.8, ls=":", alpha=0.7)
        ax.axhline(g.chance.mean(), color=GREY, lw=1, ls="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("depth (input -> output)")
    axs[0, 0].set_ylabel("balanced accuracy\n(dotted: shuffled labels, dashed: chance)")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("9a  What can be read out linearly at each depth", y=1.04, fontweight="bold")
    save(fig, "9a_probes")


def fig_9b():
    C = table("represent_cka")
    if C is None:
        return
    keys = list(dict.fromkeys(zip(C.model_a, C.depth_a)))
    order = [k for m in MODELS for k in keys if k[0] == m]
    idx = {k: i for i, k in enumerate(order)}
    M = np.full((len(order), len(order)), np.nan)
    for r in C.itertuples():
        a, b = (r.model_a, r.depth_a), (r.model_b, r.depth_b)
        if a in idx and b in idx:
            M[idx[a], idx[b]] = r.cka
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(M, cmap="Purples", vmin=0, vmax=1)
    ax.set_xticks(range(len(order)), [f"{MODEL_NAMES[m][:4]} {d}" for m, d in order], rotation=90, fontsize=7)
    ax.set_yticks(range(len(order)), [f"{MODEL_NAMES[m][:4]} {d}" for m, d in order], fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="linear CKA")
    ax.set_title("9b  How similar the representations are (same items)")
    save(fig, "9b_cka")


def fig_9c():
    pr = table("represent_proj")
    f = common.ROOT / "represent" / "items.parquet"
    if pr is None or not f.exists():
        return
    it = pd.read_parquet(f)
    last = {m: pr[pr.model == m].depth.unique()[-1] for m in MODELS if (pr.model == m).any()}
    fig, axs = plt.subplots(2, len(last), figsize=(3.6 * len(last), 6.6), squeeze=False)
    split_col = {"train": "#4D4D4D", "validation": "#1F6FB2", "evaluation": "#C62828"}
    for j, (m, d) in enumerate(last.items()):
        g = pr[(pr.model == m) & (pr.depth == d)].merge(it, on="item_id")
        b = g[g.kind == "background"]
        for s, col in split_col.items():
            h = b[b.split == s]
            axs[0, j].scatter(h.x, h.y, s=6, color=col, alpha=0.7, label=s)
        lab = g[g.kind == "label"]
        for c in CLASSES:
            h = lab[lab.cls == c]
            axs[1, j].scatter(h.x, h.y, s=6, color=CLASS_COLOURS[c], alpha=0.7, label=CLASS_NAMES[c])
        axs[0, j].set_title(f"{MODEL_NAMES[m]} {d}: background by split", fontsize=9)
        axs[1, j].set_title(f"{MODEL_NAMES[m]} {d}: calls by class", fontsize=9)
        for ax in axs[:, j]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    axs[0, 0].legend(fontsize=7, markerscale=2)
    axs[1, 0].legend(fontsize=7, markerscale=2)
    fig.suptitle(f"9c  Projections of the last depth ({pr.method.iloc[0]}; for looking only, see 9a)", y=1.01, fontweight="bold")
    save(fig, "9c_projections")


# ----------------------------------------------------------------------------- idea 10

def fig_10a():
    t = table("spec_yolo_occlusion")
    ev = table_events()
    if t is None:
        return
    if ev is not None:
        t = t.merge(ev[["event_id", "cls"]], on="event_id", how="left")
    base = t[t.occluded == "none"].set_index("event_id").score
    t = t.assign(rel=t.score / t.event_id.map(base).where(lambda s: s > 1e-6))
    fig, ax = plt.subplots(figsize=(6, 3))
    parts = ["onset", "body", "offset"]
    for k, c in enumerate(CLASSES):
        for j, p in enumerate(parts):
            v = t[(t.cls == c) & (t.occluded == p)].rel
            if len(v):
                ax.bar(k + (j - 1) * 0.25, v.median(), width=0.22, color=COLOURS["yolo"], alpha=[1, 0.6, 0.3][j],
                       label=p if k == 0 else None)
    ax.axhline(1, color=GREY, lw=1, ls="--")
    ax.set_xticks(range(3), [CLASS_NAMES[c] for c in CLASSES])
    ax.set_ylabel("YOLO score / unoccluded")
    ax.set_title("10a  YOLO with a third of the call replaced by background")
    ax.legend()
    save(fig, "10a_yolo_occlusion")


def table_events():
    try:
        from . import events
        return events.load()
    except FileNotFoundError:
        return None


def fig_10b():
    t = table("spec_yolo_shift")
    if t is None or "box_moves_hz" not in t:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    g = t.groupby("shift_hz")[["box_moves_hz", "score"]].median()
    axs[0].plot(g.index, g.box_moves_hz, color=COLOURS["yolo"], marker="o", label="YOLO box centre")
    axs[0].plot(g.index, g.index, color=GREY, ls="--", lw=1, label="follows the call")
    axs[0].set_xlabel("shift of the call (Hz)")
    axs[0].set_ylabel("move of the box (Hz)")
    axs[0].legend()
    ref = t[t.shift_hz == 0].set_index("event_id").score
    r = t.assign(rel=t.score / t.event_id.map(ref).where(lambda s: s > 1e-6)).groupby("shift_hz").rel.median()
    axs[1].plot(r.index, r.values, color=COLOURS["yolo"], marker="o")
    axs[1].axhline(1, color=GREY, lw=1, ls="--")
    axs[1].set_xlabel("shift of the call (Hz)")
    axs[1].set_ylabel("score / score at 0 Hz")
    fig.suptitle("10b  YOLO: does the box move with a shifted call, and does its score survive?", y=1.03, fontweight="bold")
    save(fig, "10b_yolo_shift")


def fig_10c():
    t = table("spec_wvad_outputs")
    if t is None:
        return
    cols = [f"out{k}" for k in range(7)]
    M = t.groupby("kind")[cols].mean()
    fig, ax = plt.subplots(figsize=(6, 1.8))
    im = ax.imshow(M.values, cmap="Oranges", aspect="auto", vmin=0)
    ax.set_xticks(range(7), ["0", "1", "2", "3", "4", "5", "6"])
    ax.set_yticks(range(len(M)), M.index)
    for i in range(M.shape[0]):
        for j in range(7):
            ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color=INK)
    ax.set_xlabel("raw Whale-VAD output (0-2 joined to BMABZ, 3-4 to D, 5-6 to BP)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title("10c  Which raw outputs fire for D detections")
    save(fig, "10c_wvad_outputs")


def fig_10d():
    t = table("spec_nave_fdy")
    if t is None or "dist_to_train" not in t:
        return
    order = [s for sp in ("train", "validation", "evaluation") for s in common.paths.SITES[sp] if s in set(t.dataset)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [2, 1]})
    col = {"train": "#4D4D4D", "validation": "#1F6FB2", "evaluation": "#C62828"}
    for k, s in enumerate(order):
        g = t[t.dataset == s]
        axs[0].scatter(np.full(len(g), k) + np.random.default_rng(k).uniform(-0.2, 0.2, len(g)), g.dist_to_train,
                       s=6, color=col[g.split.iloc[0]], alpha=0.6)
        axs[0].plot([k - 0.3, k + 0.3], [g.dist_to_train.median()] * 2, color=INK, lw=2)
    axs[0].set_xticks(range(len(order)), order, rotation=60, ha="right", fontsize=7)
    axs[0].set_ylabel("distance to the training tiles")
    axs[0].set_title("FDY fingerprint per site (grey train, blue dev, red eval)", fontsize=9)
    h = t.dropna(subset=["detections"])
    if len(h):
        for sp in ("validation", "evaluation"):
            g = h[h.split == sp]
            axs[1].scatter(g.dist_to_train, g.detections, s=8, color=col[sp], alpha=0.6, label=sp)
        axs[1].set_xlabel("distance to the training tiles")
        axs[1].set_ylabel("NAVE detections in the tile")
        axs[1].legend(fontsize=7)
    fig.suptitle("10d  NAVE's FDY mixing as a site detector (C9, H7)", y=1.03, fontweight="bold")
    save(fig, "10d_nave_fdy")


def fig_10e():
    t = table("spec_channel_swap")
    if t is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for ax, m in zip(axs, ("whalevad", "nave")):
        g = t[t.model == m]
        chans = list(dict.fromkeys(g.channel))
        for k, v in enumerate([v for v in ("orig", "level+20") if v in set(g.variant)]):
            s = g[g.variant == v].groupby("channel").drop_rel.median().reindex(chans)
            ax.bar(np.arange(len(chans)) + (k - 0.5) * 0.38, s.values, width=0.35, color=COLOURS[m],
                   alpha=1 if v == "orig" else 0.45, label=v)
        ax.set_xticks(range(len(chans)), chans)
        ax.set_title(MODEL_NAMES[m])
        ax.legend(fontsize=8)
    axs[0].set_ylabel("score drop when the channel\ncomes from the background (1 = all)")
    fig.suptitle("10e  Channel interventions (to compare with 7e)", y=1.03, fontweight="bold")
    save(fig, "10e_channel_swap")


# ----------------------------------------------------------------------------- 11, 12

def fig_11a():
    S = table("nbr_summary")
    if S is None:
        return
    cats = sorted(S.category.unique())
    fig, axs = plt.subplots(1, 3, figsize=(12, 0.3 * len(cats) + 1.5), sharey=True)
    for ax, m in zip(axs, MODELS):
        g = S[S.model == m].set_index("category").reindex(cats)
        left = np.zeros(len(cats))
        for col, lab, colr in (("same_class_label", "label, same class", COLOURS[m]),
                               ("other_class_label", "label, other class", "#BDBDBD"),
                               ("negative", "training negative", "#EEEEEE")):
            v = g[col].fillna(0).to_numpy()
            ax.barh(range(len(cats)), v, left=left, color=colr, edgecolor="white", linewidth=1, label=lab)
            left += v
        ax.set_title(MODEL_NAMES[m])
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of the 10 nearest training items")
    axs[0].set_yticks(range(len(cats)), cats)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("11a  What the nearest training examples are", y=1.02, fontweight="bold")
    save(fig, "11a_neighbours")


def fig_12a():
    parts = [table(n) for n in ("dyn_nave", "dyn_yolo")]
    parts = [p for p in parts if p is not None]
    if not parts:
        return
    t = pd.concat(parts)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for m in t.model.unique():
        g = t[t.model == m]
        for c in CLASSES:
            s = g[(g.kind == "label") & (g.cls == c)].groupby("epoch").detected.mean()
            axs[0].plot(s.index, s.values, color=CLASS_COLOURS[c], ls="-" if m == "nave" else "--",
                        label=f"{MODEL_NAMES[m]} {CLASS_NAMES[c]}")
        s = g[g.kind == "false_alarm"].groupby("epoch").detected.mean()
        axs[1].plot(s.index, s.values, color=COLOURS[m], label=MODEL_NAMES[m])
    axs[0].set_title("labels detected")
    axs[1].set_title("false alarms that fire")
    for ax in axs:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    axs[0].set_ylabel("share")
    fig.suptitle("12a  When each model learns what (H10)", y=1.03, fontweight="bold")
    save(fig, "12a_dynamics")


# ------------------------------------------------------------------------------ training dynamics and pitch

GROUPS = ["found by all 5", "found by 1 to 4", "missed by all 5"]
GROUP_COLOURS = {"found by all 5": TEAL, "found by 1 to 4": MID, "missed by all 5": ORANGE}


def phase1_groups(L: pd.DataFrame) -> pd.Series:
    return pd.Series(np.select([L.n_seeds_hit == 5, L.n_seeds_hit == 0], ["found by all 5", "missed by all 5"],
                               "found by 1 to 4"), index=L.index)


def fig_12b():
    """Pitch window over training: BMABZ detection per epoch and shift, base runs against frequency-shift augmentation."""
    pr, W = table("epochs_probes"), table("epochs_window")
    if pr is None or W is None:
        return
    sh = pd.concat([pr[(pr.probe == "shift") & (pr.cls == "bmabz")],
                    pr[(pr.probe == "base") & (pr.cls == "bmabz")].assign(value=0.0)])
    variants = [v for v in ("base", "aug") if v in set(sh.variant)]
    names = {"base": "NAVE as trained", "aug": "NAVE trained with pitch shifts (AUG)"}
    fig, axs = plt.subplots(1, len(variants), figsize=(4.6 * len(variants), 3.8), sharey=True, squeeze=False)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("det", ["#FFFFFF", TINT, TEAL])
    for ax, v in zip(axs[0], variants):
        m = sh[sh.variant == v].groupby(["epoch", "value"]).detected.mean().unstack()
        x, y = m.columns.to_numpy(float), m.index.to_numpy(int)
        im = ax.pcolormesh(np.r_[x - 0.25, x[-1] + 0.25], np.r_[np.arange(len(y)), len(y)], m.to_numpy(),
                           cmap=cmap, vmin=0, vmax=1, shading="flat")
        w = W[W.variant == v].groupby("epoch")[["lo", "hi"]].mean().reindex(y)
        ax.plot(w.lo, np.arange(len(y)) + 0.5, color=ORANGE, lw=1.6)
        ax.plot(w.hi, np.arange(len(y)) + 0.5, color=ORANGE, lw=1.6, label="half of the 0 Hz detection")
        ax.axvline(-0.6, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.text(-0.65, len(y) - 0.4, "drift to 2019/20", ha="right", va="top", fontsize=7.5, color=INK)
        keep = [i for i, e in enumerate(y) if e == 1 or e % 5 == 0]
        ax.set_yticks(np.array(keep) + 0.5, y[keep])
        ax.set_xlabel("pitch shift of the call (Hz)")
        ax.set_title(names[v], loc="left")
        ax.grid(False)
    axs[0, 0].set_ylabel("epoch")
    axs[0, 0].legend(loc="lower left", fontsize=7.5)
    fig.colorbar(im, ax=axs[0].tolist(), label="BMABZ probe calls found (mean of seeds)", shrink=0.85)
    fig.suptitle("12b  BMABZ probe calls found by pitch shift and training epoch (mean of the seeds)", y=1.02,
                 fontweight="bold", x=0.02, ha="left")
    save(fig, "12b_pitch_window_epochs")


def fig_12c():
    """Learning order: every sampled label (rows) over the epochs, coloured by how many seeds find it."""
    lab, L = table("epochs_labels"), table("epochs_learning")
    if lab is None or L is None or "n_seeds_hit" not in L:
        return
    first = L.groupby("label_id").agg(n_seeds_hit=("n_seeds_hit", "first"), mean_learned=("learned_at", "mean"))
    first["group"] = phase1_groups(first)
    pick = pd.concat([g.sample(min(250, len(g)), random_state=1) for _, g in first.groupby("group")])
    pick["order"] = pick.group.map({g: i for i, g in enumerate(GROUPS)})
    pick = pick.sort_values(["order", "mean_learned"], na_position="last")
    n = lab[lab.label_id.isin(pick.index)].groupby(["label_id", "epoch"]).hit.sum().unstack().reindex(pick.index)
    from matplotlib.colors import LinearSegmentedColormap
    n_seeds = int(lab.seed.nunique())
    cmap = LinearSegmentedColormap.from_list("seeds", ["#FFFFFF", PALE, TEAL], N=n_seeds + 1)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(n.to_numpy(float), aspect="auto", interpolation="nearest", cmap=cmap, vmin=-0.5, vmax=n_seeds + 0.5)
    ep = n.columns.astype(int).to_numpy()
    keep = [i for i, e in enumerate(ep) if e == 1 or e % 5 == 0]
    ax.set_xticks(keep, ep[keep])
    ax.set_xlabel("epoch")
    ax.set_yticks([])
    y0 = 0
    for g in GROUPS:
        k = int((pick.group == g).sum())
        if k:
            ax.axhline(y0 - 0.5, color=INK, lw=0.8)
            ax.text(-0.8, y0 + k / 2, f"{g}\n(Phase I, {k} labels)", ha="right", va="center", fontsize=8,
                    color=GROUP_COLOURS[g], fontweight="bold")
        y0 += k
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, ticks=range(n_seeds + 1), shrink=0.7)
    cb.set_label(f"seeds that find the call at this epoch (of {n_seeds})")
    ax.set_title("12c  Learning order: calls sorted by when the seeds learn them", loc="left")
    save(fig, "12c_learning_order")


def fig_12d():
    """Share of labels hit per epoch, by Phase I group; thin lines per seed, thick the mean."""
    lab, L = table("epochs_labels"), table("epochs_learning")
    if lab is None or L is None or "n_seeds_hit" not in L:
        return
    grp = L.drop_duplicates("label_id").set_index("label_id")
    grp = phase1_groups(grp)
    t = lab.assign(group=lab.label_id.map(grp))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for g in GROUPS:
        s = t[t.group == g].groupby(["seed", "epoch"]).hit.mean().unstack(0)
        for col in s:
            ax.plot(s.index, s[col], color=GROUP_COLOURS[g], lw=0.8, alpha=0.45)
        ax.plot(s.index, s.mean(1), color=GROUP_COLOURS[g], lw=2.4, label=g)
    ax.set_xlabel("epoch")
    ax.set_ylabel("share of the labels hit")
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.legend(title="Phase I (best epoch, five seeds)", fontsize=8, title_fontsize=8, loc="upper left")
    ax.set_title("12d  Easy or impossible from the start?", loc="left")
    save(fig, "12d_learning_by_group")


def fig_12e():
    """Z-call pitch of every training and dev site-year against NAVE's pitch window."""
    t, w = table("train_zcall_pitch"), table("train_zcall_window")
    if t is None or w is None:
        return
    lo, hi = float(w.lo_hz.iloc[0]), float(w.hi_hz.iloc[0])
    f = common.P1_TABLES / "zcall_peak_by_year.parquet"
    if f.exists():                              # Phase I: Z-calls all three models detect at Kerguelen 2019/20
        z = pd.read_parquet(f)
        z = z[z.source == "detections"]
        t = pd.concat([t, pd.DataFrame({"split": "evaluation", "dataset": "kerguelen 2019/20", "year": 2020,
                                        "hz": z.hz.to_numpy()})], ignore_index=True)
    order = t.groupby("dataset").year.first().sort_values(kind="stable").index.tolist()
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.axhspan(lo, hi, color=TINT, zorder=0)
    ax.text(len(order) - 0.5, hi - 0.03, "where NAVE listens", ha="right", va="top", fontsize=8.5, color=TEAL,
            fontweight="bold")
    rng = np.random.default_rng(0)
    for i, site in enumerate(order):
        h = t[t.dataset == site].hz.to_numpy()
        col = {"train": TEAL, "validation": MID}.get(t[t.dataset == site].split.iloc[0], ORANGE)
        ax.scatter(i + rng.uniform(-0.28, 0.28, len(h)), h, s=5, color=col, alpha=0.55, lw=0, zorder=2)
        ax.plot([i - 0.34, i + 0.34], [np.median(h)] * 2, color=INK, lw=2, zorder=3)
        inside = ((h >= lo) & (h <= hi)).mean()
        ax.text(i, 23.25, f"{inside:.0%}", ha="center", fontsize=7.5, color=INK)
    ax.text(-0.6, 23.25, "inside:", ha="right", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(order)), [o.replace("islands", " isl. ").replace("island", " isl. ") for o in order],
                  rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Z-call pitch (Hz)")
    ax.set_ylim(23.0, 28.6)
    ax.grid(axis="x", visible=False)
    ax.set_title("12e  Z-call pitch: training sites (teal), dev sites (grey), 2019/20 detections (orange)", loc="left")
    save(fig, "12e_training_pitch")


def fig_9d():
    """Call against background per depth: are the calls every seed misses separable from background inside NAVE?"""
    cb = table("represent_callbg")
    if cb is None or not len(cb):
        return
    models = [m for m in MODELS if m in set(cb.model)]
    fig, axs = plt.subplots(len(CLASSES), len(models), figsize=(3.3 * len(models), 2.5 * len(CLASSES)),
                            sharey=True, squeeze=False)
    for j, m in enumerate(models):
        for i, c in enumerate(CLASSES):
            ax = axs[i, j]
            g = cb[(cb.model == m) & (cb.cls == c)]
            depths = g.drop_duplicates("depth_index").sort_values("depth_index")
            for grp in GROUPS:
                s = g[g.group == grp].set_index("depth_index").share_call.reindex(depths.depth_index)
                ax.plot(range(len(s)), s.values, color=GROUP_COLOURS[grp], marker="o", ms=3, label=grp)
            b = g[g.group == "background"].set_index("depth_index").share_call.reindex(depths.depth_index)
            ax.plot(range(len(b)), b.values, color=INK, ls=(0, (3, 2)), lw=1.2, label="background (false call)")
            ax.set_xticks(range(len(depths)), depths.depth, rotation=45, ha="right", fontsize=7)
            ax.set_ylim(0, 1)
            if j == 0:
                ax.set_ylabel(f"{CLASS_NAMES[c]}\nshare called a call")
            if i == 0:
                ax.set_title(MODEL_NAMES[m], color=COLOURS[m])
    axs[0, -1].legend(fontsize=7, loc="lower right")
    fig.suptitle("9d  Are the calls every NAVE seed misses separable from background, and at which depth?",
                 y=1.01, fontweight="bold", x=0.02, ha="left")
    save(fig, "9d_call_vs_background")


def fig_9f():
    """Projection of the last depth, labels coloured by how many NAVE seeds find them (Phase I)."""
    pr = table("represent_proj")
    f = common.ROOT / "represent" / "items.parquet"
    if pr is None or not f.exists():
        return
    it = pd.read_parquet(f)
    if "n_seeds_hit" not in it:
        return
    lab = it[it.kind == "label"].copy()
    lab["group"] = phase1_groups(lab)
    models = [m for m in MODELS if (pr.model == m).any()]
    fig, axs = plt.subplots(len(models), len(CLASSES), figsize=(3.4 * len(CLASSES), 3.2 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        d = pr[pr.model == m].depth.unique()[-1]
        g = pr[(pr.model == m) & (pr.depth == d)].merge(lab, on="item_id")
        for j, c in enumerate(CLASSES):
            ax = axs[i, j]
            h = g[g.cls == c]
            for grp in GROUPS:                       # missed drawn last, on top
                k = h[h.group == grp]
                ax.scatter(k.x, k.y, s=6, color=GROUP_COLOURS[grp], alpha=0.75, lw=0, label=grp)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(f"{MODEL_NAMES[m]} {d}, {CLASS_NAMES[c]}", fontsize=9)
    axs[0, 0].legend(fontsize=7, markerscale=2.5, loc="best")
    fig.suptitle("9f  Where the calls all NAVE seeds miss lie in each model's last layer (UMAP of the calls)",
                 y=1.01, fontweight="bold", x=0.02, ha="left")
    save(fig, "9f_projection_by_outcome")


def fig_9e():
    """CKA between the five NAVE seeds at every depth (mean and range over the seed pairs)."""
    C = table("represent_cka")
    if C is None:
        return
    nav = C[C.model_a.str.startswith("nave") & C.model_b.str.startswith("nave") & (C.model_a < C.model_b)
            & (C.depth_a == C.depth_b)]
    if not len(nav):
        return
    order = ["stem", "proj", "block1", "block2", "block3", "block4"]
    g = nav.groupby("depth_a").cka.agg(["mean", "min", "max"]).reindex([d for d in order if d in set(nav.depth_a)])
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    x = np.arange(len(g))
    ax.fill_between(x, g["min"], g["max"], color=ORANGE, alpha=0.18, lw=0)
    ax.plot(x, g["mean"], color=ORANGE, marker="o")
    ax.set_xticks(x, g.index)
    ax.set_ylim(0, 1)
    ax.set_ylabel("linear CKA between seeds")
    ax.set_title("9e  Do the five NAVE seeds learn the same representation?", loc="left")
    save(fig, "9e_cka_seeds")


# ------------------------------------------------------------------------------ W24 to W27

def fig_13a():
    """W24: observed recall against the recall each model's SNR curve predicts, per SNR bin."""
    B, S = table("faint_bins"), table("faint_summary")
    if B is None or S is None:
        return
    from .faint import BIN_NAMES as names
    fig, axs = plt.subplots(1, len(CLASSES), figsize=(4.2 * len(CLASSES), 3.4), sharey=True)
    for ax, c in zip(axs, CLASSES):
        for m in MODELS:
            g = B[(B.model == m) & (B.cls == c)].set_index("bin_index").reindex(range(len(names)))
            ax.plot(g.index, g.observed, color=COLOURS[m], marker="o", ms=4, label=f"{MODEL_NAMES[m]} observed")
            ax.plot(g.index, g.predicted, color=COLOURS[m], ls=(0, (3, 2)), lw=1.5, label=f"{MODEL_NAMES[m]} from SNR")
        n = B[(B.model == "nave") & (B.cls == c)].set_index("bin_index").n.reindex(range(len(names)))
        for i, v in n.items():
            if np.isfinite(v):
                ax.text(i, 1.02, f"{int(v)}", ha="center", fontsize=6.5, color=GREY)
        s = S[(S.model == "nave") & (S.cls == c) & (S.group == "missed by all 5 NAVE seeds")]
        if len(s):
            ax.text(0.02, 0.86, f"missed by all 5 seeds (n = {int(s.n.iloc[0])}):\nNAVE's curve predicts "
                    f"{s.predicted.iloc[0]:.0%} found", transform=ax.transAxes, va="top", fontsize=7.5, color=ORANGE)
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=7.5)
        ax.set_ylim(0, 1.08)
        ax.set_title(CLASS_NAMES[c])
        ax.set_xlabel("SNR of the label, call / noise (dB)")
    axs[0].set_ylabel("recall")
    axs[0].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
    axs[0].legend(fontsize=6.5, loc="lower right")
    fig.suptitle("13a  Are the missed calls just too faint? Observed recall against the SNR probe's prediction "
                 "(numbers: labels per bin)", y=1.03, fontweight="bold", x=0.02, ha="left")
    save(fig, "13a_faint")


def fig_13b():
    """W25: share of held-out calls a linear probe calls a call at the output's false-alarm rate, per depth."""
    G = table("readout_gap")
    if G is None or not len(G):
        return
    models = [m for m in ("nave", "whalevad", "yolo") if m in set(G.model)]
    fig, axs = plt.subplots(len(models), len(CLASSES), figsize=(3.6 * len(CLASSES), 3.2 * len(models)),
                            sharey=True, squeeze=False)
    fig.subplots_adjust(hspace=0.75, wspace=0.12, bottom=0.12)
    for i, m in enumerate(models):
        for j, c in enumerate(CLASSES):
            ax = axs[i, j]
            g = G[(G.model == m) & (G.cls == c)]
            depths = g.drop_duplicates("depth_index").sort_values("depth_index").depth.tolist()
            x_out = len(depths)
            groups = [(grp, GROUP_COLOURS[grp], "-") for grp in GROUPS]
            if c == "d" and (g.group == "fine bpd").any():
                groups.append(("fine bpd", INK, (0, (3, 2))))
            for grp, col, ls in groups:
                s = g[g.group == grp].set_index("depth").probe.reindex(depths)
                if s.notna().any():
                    ax.plot(range(len(depths)), s.values, color=col, ls=ls, marker="o", ms=3,
                            label=grp.replace("fine bpd", "bpd (fin whale downsweep)"))
                    o = g[g.group == grp].output
                    if len(o):
                        ax.scatter([x_out], [o.iloc[0]], color=col, marker="s", s=28, zorder=3)
            if m == "nave":
                for sd in sorted(set(G.model) - set(MODELS)):
                    h = G[(G.model == sd) & (G.cls == c) & (G.group == "missed by all 5")].set_index("depth").probe
                    h = h.reindex(depths)
                    if h.notna().any():
                        ax.plot(range(len(depths)), h.values, color=ORANGE, lw=0.7, alpha=0.5)
            ax.set_xticks(range(x_out + 1), depths + ["output"], rotation=45, ha="right", fontsize=7)
            ax.set_ylim(0, 1)
            fa = g.fa_output.iloc[0] if len(g) else np.nan
            ax.set_title(f"{MODEL_NAMES[m]} {CLASS_NAMES[c]} (false alarms {fa:.1%})", fontsize=9, color=COLOURS[m])
            if j == 0:
                ax.set_ylabel("share called a call")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=GROUP_COLOURS[g], marker="o", ms=3, label=g) for g in GROUPS]
    handles += [Line2D([], [], color=INK, ls=(0, (3, 2)), marker="o", ms=3, label="bpd (fin whale downsweep, D)"),
                Line2D([], [], color=ORANGE, lw=0.7, alpha=0.5, label="missed by all 5, other four NAVE seeds"),
                Line2D([], [], color=GREY, marker="s", ls="none", label="model output at its LOSO threshold")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.suptitle("13b  Does the network know more than its output says? Probe per depth (line) and output (square) "
                 "at the same false-alarm rate", y=0.95, fontweight="bold", x=0.02, ha="left")
    save(fig, "13b_readout_gap")


def fig_13c():
    """W26: BMABZ detection of pure tones and shifted calls over the offset from the call's pitch; paste, reversed and
    tone at the pitch for every class."""
    R, W = table("stimuli_rates"), table("stimuli_window")
    if R is None or not len(R):
        return
    models = [m for m in MODELS if m in set(R.model)]
    fig, axs = plt.subplots(1, 1 + len(CLASSES), figsize=(4.6 + 3.0 * len(CLASSES), 3.4),
                            gridspec_kw={"width_ratios": [1.6] + [1] * len(CLASSES)})
    ax = axs[0]
    z = R[R.cls == "bmabz"]
    for m in models:
        g = z[z.model == m]
        tn = g[g.variant == "tone"].set_index("offset").detected.sort_index()
        sh = g[g.variant.isin(["shift", "paste"])].groupby("offset").detected.mean().sort_index()
        ax.plot(tn.index, tn.values, color=COLOURS[m], marker="o", ms=3, label=f"{MODEL_NAMES[m]} tone")
        ax.plot(sh.index, sh.values, color=COLOURS[m], ls=(0, (3, 2)), lw=1.4, label=f"{MODEL_NAMES[m]} shifted call")
    aug = z[z.model.str.startswith("aug_s") & (z.variant == "tone")]
    if len(aug):
        a = aug.groupby("offset").detected.mean().sort_index()
        ax.plot(a.index, a.values, color=ORANGE, alpha=0.45, lw=1.2, label="NAVE AUG tone (mean of seeds)")
    ax.axvline(0, color=PALE, lw=1, zorder=0)
    if W is not None and len(W[W.model == "nave"]):
        wn = W[W.model == "nave"].set_index("variant")
        lines = [f"{v}: {wn.loc[v, 'lo']:+.2f} to {wn.loc[v, 'hi']:+.2f} Hz" for v in ("tone", "shift")
                 if v in wn.index and np.isfinite(wn.loc[v, "lo"])]
        if lines:
            ax.text(0.02, 0.97, "NAVE at half its 0 Hz detection\n" + "\n".join(lines), transform=ax.transAxes,
                    va="top", fontsize=7, color=ORANGE)
    ax.set_xlabel("offset from the call's own pitch (Hz)")
    ax.set_ylabel("detected as BMABZ")
    ax.set_ylim(0, 1)
    ax.set_title("BMABZ: tone vs shifted call", loc="left")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    variants = [("paste", INK), ("reversed", GREY), ("tone", PALE)]
    for ax, c in zip(axs[1:], CLASSES):
        x = np.arange(len(models))
        for k, (v, col) in enumerate(variants):
            g = R[(R.cls == c) & (R.variant == v) & (R.offset == 0)].set_index("model").detected.reindex(models)
            ax.bar(x + (k - 1) * 0.27, g.values, width=0.26, color=col, label={"tone": "tone at the pitch"}.get(v, v))
        ax.set_xticks(x, [MODEL_NAMES[m] for m in models], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(CLASS_NAMES[c], loc="left")
        ax.grid(axis="x", visible=False)
    axs[-1].legend(fontsize=7, loc="upper right")
    fig.suptitle("13c  A call or a tone? Pure tones, shifted and time-reversed calls in call-free background",
                 y=1.03, fontweight="bold", x=0.02, ha="left")
    save(fig, "13c_tones_reversed")


def fig_13d():
    """W27: share of the 10 nearest training items that are labels of the query's class, by Phase I group."""
    S = table("readout_nbr_summary")
    if S is None or not len(S):
        return
    models = [m for m in MODELS if m in set(S.model)]
    fig, axs = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.0), sharey=True, squeeze=False)
    for ax, m in zip(axs[0], models):
        x = np.arange(len(CLASSES))
        for k, grp in enumerate(GROUPS):
            g = S[(S.model == m) & (S.p1group == grp)].set_index("cls").same_class_label.reindex(CLASSES)
            ax.bar(x + (k - 1) * 0.27, g.values, width=0.26, color=GROUP_COLOURS[grp], label=grp)
        ax.set_xticks(x, [CLASS_NAMES[c] for c in CLASSES])
        ax.set_title(MODEL_NAMES[m], color=COLOURS[m])
        ax.grid(axis="x", visible=False)
    axs[0, 0].set_ylabel("labelled calls of the class\namong the 10 nearest training items")
    axs[0, -1].legend(fontsize=7, title="NAVE seeds (Phase I)", title_fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("13d  Do the training data hold labelled calls like the ones every NAVE seed misses?",
                 y=1.04, fontweight="bold", x=0.02, ha="left")
    save(fig, "13d_training_neighbours")


def fig_14a():
    """W28: norms of NAVE's attention LayerNorm gain and first feed-forward layer per block over the training epochs."""
    W = table("nave_weights")
    if W is None or not len(W):
        return
    ep = W[W.source == "base"]
    if not len(ep):
        return
    parts = [("attn_gain", "attention (LayerNorm gain)"), ("ffn1_in", "feed-forward 1 (first layer)"),
             ("conv_dw", "conv module (depthwise kernel)")]
    blocks = sorted(ep.block.unique())
    fig, axs = plt.subplots(len(parts), len(blocks), figsize=(3.2 * len(blocks), 2.3 * len(parts)), sharex=True,
                            squeeze=False)
    seeds = sorted(ep.seed.unique())
    shades = plt.cm.Oranges(np.linspace(0.45, 0.95, len(seeds)))
    for i, (col, name) in enumerate(parts):
        top = float(np.nanmax(ep[col])) * 1.05 or 1
        for j, b in enumerate(blocks):
            ax = axs[i, j]
            for s, c in zip(seeds, shades):
                g = ep[(ep.seed == s) & (ep.block == b)].sort_values("epoch")
                ax.plot(g.epoch, g[col], color=c, lw=1.3, label=f"seed {s}")
            ax.axhline(0.01, color=GREY, lw=0.8, ls=(0, (3, 2)))
            ax.set_ylim(0, top)
            if i == 0:
                ax.set_title(f"block {b}")
            if j == 0:
                ax.set_ylabel(name, fontsize=8)
            if i == len(parts) - 1:
                ax.set_xlabel("epoch")
    axs[0, -1].legend(fontsize=7, loc="upper right")
    fig.suptitle("14a  Which parts of NAVE stay on during training? Weight norms per block (dashed: 0.01, off below)",
                 y=1.02, fontweight="bold", x=0.02, ha="left")
    save(fig, "14a_nave_weights")


def fig_14b():
    """W29, W30: Whale-VAD's BiLSTM: memory of its units, units that carry the calls, forward share of the readout."""
    U, R = table("wvad_units"), table("wvad_readout")
    if U is None or not len(U):
        return
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1.4, 1.2, 0.8]})
    ax = axs[0]
    styles = {(1, "forward"): (TEAL, "-"), (1, "backward"): (TEAL, (0, (3, 2))),
              (2, "forward"): (INK, "-"), (2, "backward"): (INK, (0, (3, 2)))}
    bins = np.logspace(-2, 2, 41)
    for (l, d), g in U.groupby(["layer", "direction"]):
        col, ls = styles.get((l, d), (GREY, "-"))
        ax.hist(g.tau.clip(bins[0], bins[-1]), bins=bins, histtype="step", color=col, ls=ls, lw=1.6,
                label=f"layer {l} {d} (median {g.tau.median():.2f} s)")
    ax.set_xscale("log")
    ax.set_xlabel("memory of a unit: forget-gate time constant (s)")
    ax.set_ylabel("units")
    ax.legend(fontsize=6.5, loc="upper right")
    ax.set_title("How long the units remember", loc="left")
    ax = axs[1]
    keys = [(1, "forward"), (1, "backward"), (2, "forward"), (2, "backward")]
    x = np.arange(len(CLASSES))
    for k, (l, d) in enumerate(keys):
        g = U[(U.layer == l) & (U.direction == d)]
        vals = [int((g[f"d_{c}"].abs() > 1).sum()) for c in CLASSES]
        col, ls = styles[(l, d)]
        ax.bar(x + (k - 1.5) * 0.2, vals, width=0.19, color=col, alpha=1.0 if d == "forward" else 0.45,
               label=f"layer {l} {d}")
    ax.set_xticks(x, [CLASS_NAMES[c] for c in CLASSES])
    ax.set_ylabel("units with |d'| above 1 (of 128)")
    ax.set_title("Units that tell calls from background", loc="left")
    ax.legend(fontsize=6.5)
    ax.grid(axis="x", visible=False)
    ax = axs[2]
    if R is not None and len(R):
        r = R[R.output < 0].set_index("cls").forward_share.reindex(CLASSES)
        ax.bar(range(len(CLASSES)), r.values, color=[CLASS_COLOURS.get(c, GREY) for c in CLASSES], width=0.6)
        ax.axhline(0.5, color=GREY, lw=1, ls=(0, (3, 2)))
        ax.set_xticks(range(len(CLASSES)), [CLASS_NAMES[c] for c in CLASSES])
        ax.set_ylim(0, 1)
        ax.set_ylabel("forward share of the readout weights")
        ax.set_title("Which direction the output reads", loc="left")
        ax.grid(axis="x", visible=False)
    fig.suptitle("14b  What Whale-VAD's BiLSTM does", y=1.03, fontweight="bold", x=0.02, ha="left")
    save(fig, "14b_wvad_lstm")


def fig_14c():
    """W33, W34: a faint call with call neighbours, and hits with a louder or quieter context."""
    N, L = table("ctx_neighbours"), table("ctx_level")
    if (N is None or not len(N)) and (L is None or not len(L)):
        return
    fig, axs = plt.subplots(1, len(CLASSES) + 1, figsize=(3.4 * (len(CLASSES) + 1), 3.3))
    ls = {"alone": "-", "same class": (0, (3, 2)), "other class": (0, (1, 1.5))}
    if N is not None and len(N):
        for ax, c in zip(axs, CLASSES):
            g = N[N.cls == c]
            for m in [m for m in MODELS if m in set(g.model)]:
                for v, st in ls.items():
                    s = g[(g.model == m) & (g.variant == v)].groupby("snr").detected.mean()
                    ax.plot(s.index, s.values, color=COLOURS[m], ls=st, marker="o" if v == "alone" else None, ms=3,
                            label=f"{MODEL_NAMES[m]} {v}" if c == CLASSES[0] else None)
            ax.set_ylim(0, 1)
            ax.set_xlabel("SNR of the target (dB, call / noise)")
            ax.set_title(f"{CLASS_NAMES[c]}: faint call with neighbours", loc="left", fontsize=9)
        axs[0].set_ylabel("target detected")
        axs[0].legend(fontsize=6, loc="upper left")
    ax = axs[-1]
    if L is not None and len(L):
        med = L.pivot_table(index="level_db", columns="model", values="retention", aggfunc="median")
        med.loc[0.0] = 1.0
        med = med.sort_index()
        for m in [m for m in MODELS if m in med.columns]:
            ax.plot(med.index, med[m], color=COLOURS[m], marker="o", ms=4, label=MODEL_NAMES[m])
        ax.axhline(1, color=PALE, lw=1)
        ax.set_xlabel("level of the context (dB, call untouched)")
        ax.set_ylabel("median retention of hits")
        ax.set_title("Louder or quieter context", loc="left", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("14c  Do the models use the context? Call neighbours (W33) and the context level (W34)",
                 y=1.04, fontweight="bold", x=0.02, ha="left")
    save(fig, "14c_context")


FREEZE_NAMES = {"normal": "normal", "input": "input", "input+global": "input and\ntile averages",
                "demean": "demean", "pcen": "PCEN", "fdy": "FDY\naverage", "attn": "attention"}


def fig_15a():
    """W35: retention under a louder context with the normalisation statistics of the original clip."""
    T, D = table("norm_freeze"), table("norm_depth")
    if T is None or not len(T):
        return
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.4), gridspec_kw={"width_ratios": [1.0, 1.7, 0.9, 1.2]})
    t10 = T[T.level_db == 10.0]
    med = t10.groupby(["model", "variant"]).retention.median()
    ax, ms = axs[0], [m for m in MODELS if m in set(T.model)]
    for i, m in enumerate(ms):
        vs = ["normal", "input"] + (["input+global"] if m == "nave" else [])
        for j, v in enumerate(vs):
            y = med.get((m, v), np.nan)
            x = i + (j - (len(vs) - 1) / 2) * 0.27
            ax.bar(x, y, 0.25, color=COLOURS[m] if v != "normal" else PALE, hatch="//" if v == "input+global" else None,
                   edgecolor="white")
            ax.text(x, y + 0.02, f"{y:.2f}", ha="center", fontsize=6.5, color=GREY)
    ax.set_xticks(range(len(ms)), [MODEL_NAMES[m] for m in ms])
    ax.set_ylim(0, 1.15)
    ax.axhline(1, color=PALE, lw=1)
    ax.set_ylabel("median retention of hits")
    ax.set_title("+10 dB: normal and frozen", loc="left", fontsize=9)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=PALE), Patch(color=GREY), Patch(facecolor=GREY, hatch="//", edgecolor="white")],
              ["normal", "input frozen", "input and tile averages frozen"], fontsize=6.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax = axs[1]
    if "nave" in ms:
        vs = ["normal", "demean", "pcen", "fdy", "attn", "input", "input+global"]
        for g, alpha in ((10.0, 1.0), (20.0, 0.45)):
            mm = T[(T.model == "nave") & (T.level_db == g)].groupby("variant").retention.median()
            off = -0.2 if g == 10.0 else 0.2
            ax.bar([i + off for i in range(len(vs))], [mm.get(v, np.nan) for v in vs], 0.38, color=COLOURS["nave"],
                   alpha=alpha, label=f"+{g:.0f} dB")
        ax.set_xticks(range(len(vs)), [FREEZE_NAMES[v] for v in vs], fontsize=6.5)
        ax.set_ylim(0, 1.1)
        ax.axhline(1, color=PALE, lw=1)
        ax.legend(fontsize=7, loc="upper left")
        ax.set_title("NAVE: one statistic frozen at a time", loc="left", fontsize=9)
    if D is not None and len(D):
        from .adapters import NAVE_DEPTHS, WVAD_DEPTHS
        for ax, m, ds in ((axs[2], "whalevad", WVAD_DEPTHS), (axs[3], "nave", NAVE_DEPTHS)):
            g = D[D.model == m]
            if not len(g):
                ax.axis("off")
                continue
            for lv, st in ((10.0, "-"), (20.0, (0, (3, 2)))):
                q = g[g.level_db == lv].groupby("depth").rel_change.quantile([0.25, 0.5, 0.75]).unstack().reindex(ds)
                ax.plot(range(len(ds)), q[0.5], color=COLOURS[m], ls=st, marker="o", ms=4, label=f"+{lv:.0f} dB")
                if lv == 10.0:
                    ax.fill_between(range(len(ds)), q[0.25], q[0.75], color=COLOURS[m], alpha=0.15, lw=0)
            ax.set_xticks(range(len(ds)), ds, fontsize=7)
            ax.set_ylim(bottom=0)
            ax.set_title(f"{MODEL_NAMES[m]}: event frames", loc="left", fontsize=9)
        axs[2].legend(fontsize=7, loc="upper left")
        axs[2].set_ylabel("change of the features\n|difference| / |original| (median, IQR)")
    fig.suptitle("15a  Where does a louder context take the score? Fixed input normalisation or inside the network (W35)",
                 y=1.04, fontweight="bold", x=0.02, ha="left")
    fig.subplots_adjust(wspace=0.38)
    save(fig, "15a_norm_freeze")


TRACE_STYLES = (("orig", "-"), ("loud", (0, (1, 1.2))), ("frozen", (0, (4, 2))))


def fig_15b():
    """W35 example: what the models see of one event with a context 10 dB louder."""
    f = common.ROOT / "norm" / "example.npz"
    if not f.exists():
        return
    z = np.load(f, allow_pickle=False)
    t0, t1, f0, f1 = (float(z[k]) for k in ("t0", "t1", "f0", "f1"))
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(13, 8.2))
    gs = GridSpec(3, 6, figure=fig, hspace=0.55, wspace=0.45)
    lo, hi = np.percentile(z["spec_orig"], [5, 99.5])
    for j, (k, title) in enumerate((("spec_orig", "original"), ("spec_loud", "context +10 dB (event and 1 s untouched)"))):
        ax = fig.add_subplot(gs[0, 3 * j:3 * j + 3])
        ax.imshow(z[k], origin="lower", aspect="auto", cmap="magma", vmin=lo, vmax=hi,
                  extent=[0, 60, 0, 125])
        ax.add_patch(Rectangle((t0, f0), t1 - t0, f1 - f0, fill=False, ec="white", lw=1.2))
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("s")
        ax.grid(False)
        if j == 0:
            ax.set_ylabel("Hz")
    if "yolo_orig" in z:
        w0 = float(z["yolo_w0"])
        for j, (k, title) in enumerate((("yolo_orig", "YOLO image, original"),
                                        ("yolo_loud", "+10 dB, scaled by its own loudest pixels"),
                                        ("yolo_loud_frozen", "+10 dB, scaled as the original"))):
            ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
            ax.imshow(z[k], aspect="auto", cmap="gray", vmin=0, vmax=255, extent=[w0, w0 + 30, 0, 125])
            ax.add_patch(Rectangle((t0, f0), t1 - t0, f1 - f0, fill=False, ec=ORANGE, lw=1.2))
            ax.set_title(title, loc="left", fontsize=9)
            ax.grid(False)
            ax.set_xlabel("s")
    hop = common.FRAME_HOP_S
    for j, m in enumerate([m for m in MODELS if f"trace_{m}_orig" in z]):
        ax = fig.add_subplot(gs[2, 2 * j:2 * j + 2])
        for k, st in TRACE_STYLES:
            y = z[f"trace_{m}_{k}"]
            ax.plot(np.arange(len(y)) * hop, y, color=COLOURS[m], ls=st, lw=1.5)
        ax.axvspan(t0, t1, color=TINT, zorder=0)
        ax.set_xlim(max(0, t0 - 15), min(60, t1 + 15))
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{MODEL_NAMES[m]}: {CLASS_NAMES.get(str(z['cls']), str(z['cls']))} score", loc="left", fontsize=9)
        ax.set_xlabel("s")
        if j == 0:
            ax.set_ylabel("probability / confidence")
            from matplotlib.lines import Line2D
            ax.legend([Line2D([], [], color=INK, ls=st, lw=1.5) for _, st in TRACE_STYLES],
                      ["original", "+10 dB", "+10 dB, frozen"], fontsize=7, loc="upper left")
    frz = "input frozen; NAVE also its tile averages"
    fig.suptitle(f"15b  One event, its context 10 dB louder: what the models see and score ({frz}, W35)",
                 y=0.97, fontweight="bold", x=0.02, ha="left")
    save(fig, "15b_norm_example")


def fig_15c():
    """W36: fin whale pulses among other pulses, in the dev labels and with synthetic pulse trains."""
    B, T, R = table("norm_trains_dev_bins"), table("norm_trains_dev"), table("norm_trains")
    if (B is None or not len(B)) and (R is None or not len(R)):
        return
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.5))
    ax = axs[0]
    if B is not None and len(B):
        for m in [m for m in MODELS if m in set(B.model)]:
            g = B[B.model == m].sort_values("n_nb")
            lab = MODEL_NAMES[m]
            if T is not None and m in set(T.model):
                r = T[T.model == m].iloc[0]
                lab += f"  b = {r.coef_n_nb:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"
            ax.plot(g.n_nb, g.hit_rate, color=COLOURS[m], marker="o", ms=4, label=lab)
        g = B.drop_duplicates("n_nb").sort_values("n_nb")
        ax.set_xticks(g.n_nb, [f"{int(k)}{'+' if k == g.n_nb.max() else ''}\n{int(n)}" for k, n in zip(g.n_nb, g.n)],
                      fontsize=7)
        ax.set_xlabel("other BP labels 2 to 15 s away (count, labels)")
        ax.set_ylabel("hit rate (LOSO)")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=6.5, loc="upper right", title="b: per pulse, at equal SNR and site", title_fontsize=6.5)
        ax.set_title("Dev BP labels", loc="left", fontsize=9)
    if R is not None and len(R):
        from .norm import TRAIN_FREEZES
        for ax, lvl in ((axs[1], "louder"), (axs[2], "equal")):
            for m in [m for m in MODELS if m in set(R.model)]:
                for v, st in (("normal", "-"), (TRAIN_FREEZES[m][-1], (0, (3, 2)))):
                    g = R[(R.model == m) & (R.variant == v) & ((R.nb_level == lvl) | (R.k == 0))]
                    s = g.groupby("k").detected.mean()
                    ax.plot(s.index, s.values, color=COLOURS[m], ls=st, marker="o" if v == "normal" else None, ms=4,
                            label=f"{MODEL_NAMES[m]}" + ("" if v == "normal" else " frozen") if lvl == "louder" else None)
            ax.set_xticks([0, 2, 4, 6])
            ax.set_ylim(0, 1)
            ax.set_xlabel("other pulses in the clip, 8.5 s apart")
            ax.set_title(f"Synthetic, other pulses {'10 dB louder' if lvl == 'louder' else 'as loud'}",
                         loc="left", fontsize=9)
        axs[1].set_ylabel("target detected (-3 to +3 dB)")
        axs[1].legend(fontsize=6.5, loc="upper right", ncol=2)
    fig.suptitle("15c  Do fin whale pulse trains hide their own pulses? (W36)", y=1.04, fontweight="bold", x=0.02, ha="left")
    fig.subplots_adjust(wspace=0.3)
    save(fig, "15c_pulse_trains")


RELEASED_TILE = {"nave": 60.0, "whalevad": 30.0, "yolo": 30.0}


def tile_style(m: str, L: float):
    """Released tile length solid, half of it dashed, a quarter dotted."""
    r = L / RELEASED_TILE.get(m, L)
    return "-" if r > 0.75 else (0, (4, 2)) if r > 0.375 else (0, (1, 1.2))


def tile_alpha(m: str, L: float) -> float:
    return min(1.0, 0.3 + 0.7 * L / RELEASED_TILE.get(m, L))


def fig_16a():
    """W37: hit rate of dev labels against the level of their surroundings, at equal local SNR."""
    L, F = table("level_dev"), table("level_dev_fit")
    if L is None or not len(L):
        return
    ms = [m for m in MODELS if f"hit_{m}" in L]
    fig, axs = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 3.4), sharey=True)
    L = L[np.isfinite(L.ctx_db) & np.isfinite(L.local_snr_db)].copy()
    L["ctxq"] = pd.qcut(L.ctx_db, 4, labels=False)
    L["snrq"] = pd.qcut(L.local_snr_db, 3, labels=["low", "middle", "high"])
    mids = L.groupby("ctxq").ctx_db.median()
    shades = {"low": PALE, "middle": MID, "high": INK}
    for ax, m in zip(np.atleast_1d(axs), ms):
        for q, col in shades.items():
            s = L[L.snrq == q].groupby("ctxq")[f"hit_{m}"].mean()
            ax.plot(mids[s.index], s.values, color=col, marker="o", ms=4, label=f"{q} local SNR")
        s = L.groupby("ctxq")[f"hit_{m}"].mean()
        ax.plot(mids[s.index], s.values, color=COLOURS[m], lw=2.5, marker="o", ms=5, label="all")
        t = f"{MODEL_NAMES[m]}"
        if F is not None and len(F[(F.model == m) & (F.labels == "all labels")]):
            r = F[(F.model == m) & (F.labels == "all labels")].iloc[0]
            t += f"   b = {r.coef_ctx:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"
        ax.set_title(t, loc="left", fontsize=9)
        ax.set_xlabel("context level over local noise (dB, quarter medians)")
        ax.set_ylim(0, 1)
    np.atleast_1d(axs)[0].set_ylabel("hit rate (LOSO)")
    np.atleast_1d(axs)[0].legend(fontsize=6.5, loc="upper right")
    fig.suptitle("16a  Real recordings: hit rate against the level of the surroundings (W37; b per dB at equal "
                 "local SNR, class and site)", y=1.04, fontweight="bold", x=0.02, ha="left")
    save(fig, "16a_context_level_dev")


def fig_16b():
    """W38, W39 (a): retention with a loud 10 s stretch at a distance before the event, per tile length."""
    T = table("level_distance")
    if T is None or not len(T):
        return
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 3.5), sharey=True)
    from matplotlib.lines import Line2D
    for ax, ms in ((axs[0], ["nave"]), (axs[1], ["whalevad", "yolo"])):
        for m in [m for m in ms if m in set(T.model)]:
            for L in sorted(set(T[T.model == m].tile_s), reverse=True):
                g = T[(T.model == m) & (T.tile_s == L)].groupby("d").retention
                q = g.quantile([0.25, 0.5, 0.75]).unstack()
                ax.plot(q.index, q[0.5], color=COLOURS[m], ls=tile_style(m, L), marker="o", ms=4)
                if L == RELEASED_TILE[m]:
                    ax.fill_between(q.index, q[0.25], q[0.75], color=COLOURS[m], alpha=0.12, lw=0)
        ax.axhline(1, color=PALE, lw=1)
        ax.set_xticks([2, 4, 8, 16])
        ax.set_xlim(0, 17)
        ax.set_xlabel("gap between the loud stretch and the event (s)")
        hs = [Line2D([], [], color=COLOURS[m], ls=tile_style(m, L), lw=2)
              for m in ms if m in set(T.model) for L in sorted(set(T[T.model == m].tile_s), reverse=True)]
        ls = [f"{MODEL_NAMES[m]}, {L:g} s tiles" for m in ms if m in set(T.model)
              for L in sorted(set(T[T.model == m].tile_s), reverse=True)]
        ax.legend(hs, ls, fontsize=7, loc="lower right")
    axs[0].axvspan(0, 6, color=TINT, zorder=0)
    axs[0].set_ylabel("median retention of hits (IQR: released tiles)")
    axs[0].set_title("NAVE (shaded: its convolutions reach about 6 s)", loc="left", fontsize=9)
    axs[1].set_title("Whale-VAD and YOLO", loc="left", fontsize=9)
    ax = axs[2]
    g = T[(T.model == "nave") & (T.tile_s == RELEASED_TILE["nave"])]
    for c in [c for c in CLASSES if c in set(g.cls)]:
        s = g[g.cls == c].groupby("d").retention.median()
        ax.plot(s.index, s.values, color=CLASS_COLOURS[c], marker="o", ms=4,
                label=f"{CLASS_NAMES[c]} ({g[g.cls == c].event_id.nunique()} hits)")
    ax.axhline(1, color=PALE, lw=1)
    ax.set_xticks([2, 4, 8, 16])
    ax.set_xlim(0, 17)
    ax.set_xlabel("gap between the loud stretch and the event (s)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("NAVE, 60 s tiles, by class", loc="left", fontsize=9)
    fig.suptitle("16b  A 10 s stretch 20 dB louder before the call: does its distance matter? (W38, W39 a)",
                 y=1.04, fontweight="bold", x=0.02, ha="left")
    save(fig, "16b_distance_tiles")


def fig_16c():
    """W39 (b): the frame models with shorter tiles on the dev validation sites."""
    Lb, F, D = table("level_tiles_labels"), table("level_tiles_f1"), table("level_dev")
    if Lb is None or not len(Lb):
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axs[0]
    if D is not None and len(D):
        q = pd.qcut(D.ctx_db, 4, labels=["quietest", "2nd", "3rd", "loudest"])
        t = Lb.merge(D.assign(quarter=q)[["label_id", "quarter"]], on="label_id")
        for (m, L), g in t.groupby(["model", "tile_s"]):
            s = g.groupby("quarter", observed=False).hit.mean()
            ax.plot(range(4), s.values, color=COLOURS[m], ls=tile_style(m, L), marker="o", ms=4,
                    label=f"{MODEL_NAMES[m]}, {L:g} s")
        ax.set_xticks(range(4), ["quietest", "2nd", "3rd", "loudest"])
        ax.set_xlabel("quarter of the context level (W37)")
        ax.set_ylabel("hit rate (LOSO)")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=6.5, loc="lower left", ncol=2)
        ax.set_title("Dev labels by the level of their surroundings", loc="left", fontsize=9)
    ax = axs[1]
    if F is not None and len(F):
        j = F[F.dataset == "joined"].pivot_table(index=["model", "tile_s"], columns="cls", values="f1")
        j["macro"] = j[[c for c in CLASSES if c in j.columns]].mean(axis=1)
        cols = [c for c in CLASSES if c in j.columns] + ["macro"]
        n = len(j)
        for k, ((m, L), r) in enumerate(j.iterrows()):
            x = np.arange(len(cols)) + (k - (n - 1) / 2) * 0.8 / n
            ax.bar(x, r[cols].values, 0.8 / n, color=COLOURS[m], alpha=tile_alpha(m, L), label=f"{MODEL_NAMES[m]}, {L:g} s",
                   edgecolor="white")
        ax.set_xticks(range(len(cols)), [CLASS_NAMES.get(c, c) for c in cols])
        ax.set_ylabel("F1 (LOSO, IoU 0.3)")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=6.5, loc="upper left", ncol=2)
        ax.set_title("Detection on the dev validation sites", loc="left", fontsize=9)
    fig.suptitle("16c  Shorter tiles on real data (W39 b)", y=1.04, fontweight="bold", x=0.02, ha="left")
    fig.subplots_adjust(wspace=0.25)
    save(fig, "16c_tiles_dev")


FIGS = {k[4:]: v for k, v in globals().items() if k.startswith("fig_")}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(FIGS))
    a = p.parse_args(argv)
    for k in (a.only or FIGS):
        try:
            FIGS[k]()
        except Exception as e:      # one broken figure must not stop the others
            tag(f"{k} failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
