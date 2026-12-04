import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import median_filter
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "aivis-whale-detectors"))

from aivis.phase1 import core
from decode_sweep import CLS, ensure_probs, f1, sweep_task

RULES = ["oracle: site's own best", "labelled, other sites", "label-free: detection rate",
         "label-free: frame fraction", "checkpoint (in-sample)"]
MARK = dict(zip(RULES, ["o", "x", "^", "s", "*"]))
SITE_COL = ["#0077BB", "#EE7733", "#009988", "#CC3311"]
NB = 1000


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", nargs="+", default=["casey2017", "kerguelen2014", "kerguelen2015"])
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default=None)
    return p.parse_args()


def exc_count(H, s, c, t):
    return H[(s, c)][int(round(t * NB)):].sum()


def run_rules(G, H, hours, stored, sites):
    rows = []
    for ci, c in enumerate(CLS):
        gc = G[G.cls == c]
        for h in sites:
            trs = [s for s in sites if s != h]
            tr = gc[gc.site.isin(trs)].groupby("thr")[["tp", "fp", "fn"]].sum()
            tr["f1"] = f1(tr.tp, tr.fp, tr.fn)
            t_tr = tr.f1.idxmax()
            tgt_rate = (tr.loc[t_tr, "tp"] + tr.loc[t_tr, "fp"]) / sum(hours[s] for s in trs)
            tgt_exc = sum(exc_count(H, s, c, t_tr) for s in trs) / sum(H[(s, c)].sum() for s in trs)
            te = gc[gc.site == h].set_index("thr").sort_index()
            te["f1"] = f1(te.tp, te.fp, te.fn)
            rate = (te.tp + te.fp).to_numpy() / hours[h]
            exc = np.array([exc_count(H, h, c, t) for t in te.index]) / H[(h, c)].sum()
            thr_idx = te.index.to_numpy()
            picks = {RULES[0]: te.f1.idxmax(),
                     RULES[1]: t_tr,
                     RULES[2]: thr_idx[np.argmin(np.abs(np.log((rate + 1e-3) / (tgt_rate + 1e-3))))],
                     RULES[3]: thr_idx[np.argmin(np.abs(np.log((exc + 1e-6) / (tgt_exc + 1e-6))))],
                     RULES[4]: thr_idx[np.argmin(np.abs(thr_idx - stored[ci]))]}
            for k, t in picks.items():
                r = te.loc[t]
                rows.append({"cls": c, "heldout": h, "rule": k, "thr": float(t), "tp": int(r.tp), "fp": int(r.fp),
                             "fn": int(r.fn), "f1": float(r.f1)})
    return pd.DataFrame(rows)


def main():
    a = parse_args()
    root = HERE / "threshold_outputs"
    root.mkdir(exist_ok=True)
    from aivis.recordings import list_recordings
    recs = sorted(list_recordings(split="validation", sites=a.sites), key=lambda r: (r.dataset, r.filename))
    if a.smoke:
        labelled = set(core.load_labels("validation", a.sites).filename)
        kept, n = [], {}
        for r in recs:
            if r.filename in labelled and n.get(r.dataset, 0) < 3:
                kept.append(r)
                n[r.dataset] = n.get(r.dataset, 0) + 1
        recs = kept
    probs, stored = ensure_probs(recs, a)
    hours = {s: sum(sf.info(str(r.path)).duration for r in recs if r.dataset == s) / 3600 for s in a.sites}
    H = {(s, c): np.zeros(NB) for s in a.sites for c in CLS}
    for r in tqdm(recs, desc="probability histograms", unit="file"):
        with np.load(probs[(r.dataset, r.filename)]) as z:
            p = z["p"].astype(np.float32)
        for ci, c in enumerate(CLS):
            h, _ = np.histogram(median_filter(p[:, ci], size=25), bins=NB, range=(0, 1))
            H[(r.dataset, c)] += h
    thrs = sorted(set(round(float(t), 4) for t in np.arange(a.thr_step, 0.981, a.thr_step)) | {float(t) for t in stored})
    tag = hashlib.md5("|".join([str(sorted(probs)), str(thrs)]).encode()).hexdigest()[:8]
    outdir = root / f"grid_{tag}"
    outdir.mkdir(exist_ok=True)
    print(f"sites {a.sites} | hours {({s: round(v, 1) for s, v in hours.items()})} | {len(thrs)} thresholds | "
          f"default decoder (500 ms median, 0.5 s merge, 0.5 s min) | stored thresholds {dict(zip(CLS, stored))} | workers {a.workers}")
    tasks = [(s, c, 500, [(r.filename, str(probs[(r.dataset, r.filename)])) for r in recs if r.dataset == s],
              thrs, [0.5], [0.5], str(outdir)) for s in a.sites for c in range(3)]
    files = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(sweep_task, *t) for t in tasks]
        for f in tqdm(as_completed(futs), total=len(futs), desc="threshold sweep", unit="task"):
            files.append(f.result())
    G = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    G["f1"] = f1(G.tp, G.fp, G.fn)
    G.to_csv(root / "threshold_grid.csv", index=False)

    gt = core.load_labels("validation", a.sites)
    gt = gt[gt.filename.isin({r.filename for r in recs})]
    prof = []
    for c in CLS:
        for s in a.sites:
            g = G[(G.cls == c) & (G.site == s)]
            b = g.loc[g.f1.idxmax()]
            ti = g.thr.to_numpy()
            fv = g.set_index("thr").f1.sort_index()
            lo = fv.iloc[np.argmin(np.abs(fv.index.to_numpy() - (b.thr - 0.1)))]
            hi = fv.iloc[np.argmin(np.abs(fv.index.to_numpy() - (b.thr + 0.1)))]
            prof.append({"class": c, "site": s, "labels_per_h": round(((gt.cls == c) & (gt.dataset == s)).sum() / hours[s], 2),
                         "best_thr": b.thr, "best_F1": round(b.f1, 3), "dets_per_h_at_best": round((b.tp + b.fp) / hours[s], 2),
                         "F1_loss_thr-0.1": round(b.f1 - lo, 3), "F1_loss_thr+0.1": round(b.f1 - hi, 3)})
    prof = pd.DataFrame(prof)
    prof.to_csv(root / "threshold_profile.csv", index=False)
    print("\nper site and class: label density, site-optimal threshold, and how much F1 a threshold error of 0.1 costs")
    print(prof.to_string(index=False))

    L = run_rules(G, H, hours, stored, a.sites)
    L.to_csv(root / "threshold_rules_folds.csv", index=False)
    P = L.groupby(["cls", "rule"])[["tp", "fp", "fn"]].sum()
    P["precision"] = P.tp / (P.tp + P.fp)
    P["recall"] = P.tp / (P.tp + P.fn)
    P["f1"] = f1(P.tp, P.fp, P.fn)
    P = P.reset_index()
    pooled = P.pivot(index="cls", columns="rule", values="f1").reindex(CLS)[RULES]
    pooled.to_csv(root / "threshold_rules_pooled.csv")
    print("\npooled F1 over the three held-out sites, by threshold rule (all other settings default)")
    print(pooled.round(3).to_string())
    print("\nloss against the oracle (site's own best threshold)")
    print(pooled.sub(pooled[RULES[0]], axis=0).round(3).to_string())
    print("\nper held-out site F1")
    print(L.pivot_table(index=["cls", "heldout"], columns="rule", values="f1")[RULES].reindex(CLS, level=0).round(3).to_string())
    print("\nthresholds chosen")
    print(L.pivot_table(index=["cls", "heldout"], columns="rule", values="thr")[RULES].reindex(CLS, level=0).round(3).to_string())

    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    for i, c in enumerate(CLS):
        for k, s in enumerate(a.sites):
            g = G[(G.cls == c) & (G.site == s)].sort_values("thr")
            ax[0, i].plot(g.thr, g.f1, color=SITE_COL[k % 4], label=s)
            for rule in RULES:
                r = L[(L.cls == c) & (L.heldout == s) & (L.rule == rule)].iloc[0]
                ax[0, i].scatter([r.thr], [r.f1], marker=MARK[rule], color=SITE_COL[k % 4], s=45, zorder=3)
        ax[0, i].set_xlabel("threshold")
        ax[0, i].set_ylabel("F1")
        ax[0, i].set_title(f"{c}: F1 vs threshold per site")
        ax[0, i].legend(fontsize=8)
        ax[1, i].bar(range(len(RULES)), pooled.loc[c].values, color=["#222222", "#0077BB", "#EE7733", "#009988", "#BBBBBB"])
        ax[1, i].set_xticks(range(len(RULES)))
        ax[1, i].set_xticklabels(RULES, rotation=30, ha="right", fontsize=8)
        ax[1, i].set_ylabel("pooled held-out F1")
        ax[1, i].set_ylim(max(0, pooled.loc[c].min() - 0.1), pooled.loc[c].max() + 0.05)
        ax[1, i].set_title(f"{c}: threshold rules")
    handles = [plt.Line2D([], [], marker=MARK[r], color="#555555", ls="", label=r) for r in RULES]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8)
    fig.suptitle("Threshold transfer to unseen dev sites, NAVE, official scorer (strict per site)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(root / "threshold_transfer.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"results in {root}")


if __name__ == "__main__":
    main()
