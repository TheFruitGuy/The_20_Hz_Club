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
from scipy.ndimage import median_filter
from tqdm import tqdm

HERE = Path(__file__).resolve().parent

from aivis import paths

OUT = paths.ROOT / "outputs" / "phase2" / "drift"   # all outputs and caches, not in git
from aivis.phase1 import core

CLS = list(paths.CLASSES)
HOP = 0.02
MAX_DUR = 30.0
BASE_K, BASE_G, BASE_M = 500, 0.5, 0.5
CFG = ["kernel", "gap", "mind", "thr"]
COLORS = {"bmabz": "#0077BB", "d": "#EE7733", "bp": "#009988"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", nargs="+", default=["casey2017", "kerguelen2014", "kerguelen2015"])
    p.add_argument("--kernels", nargs="+", type=int, default=[100, 250, 500, 1000])
    p.add_argument("--gaps", nargs="+", type=float, default=[0.0, 0.25, 0.5, 1.0, 2.0])
    p.add_argument("--min-durs", nargs="+", type=float, default=[0.5, 0.2])
    p.add_argument("--thr-step", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default=None)
    return p.parse_args()


def f1(tp, fp, fn):
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def cache_paths(rec):
    stem = Path(rec.filename).stem
    return (OUT / "decode_outputs" / "cache" / rec.dataset / f"{stem}.npz",
            OUT / "tta_outputs" / "cache" / "nave" / rec.dataset / f"{stem}__+0.000.npz")


def ensure_probs(recs, a):
    import torch
    from aivis import frames
    from aivis.models import nave as nave_model
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    net, spec, stored = nave_model.load(paths.weights("nave"), device)
    stored_thr = [float(t) for t in stored] if stored is not None else [0.3] * 3

    def forward(x):
        return torch.sigmoid(net(spec(x.to(device)))).float().cpu().numpy()

    out, todo = {}, []
    for r in recs:
        mine, tta = cache_paths(r)
        if mine.exists():
            out[(r.dataset, r.filename)] = mine
        elif tta.exists():
            out[(r.dataset, r.filename)] = tta
        else:
            todo.append(r)
    print(f"device {device} | {len(recs)} files | {len(recs) - len(todo)} cached | {len(todo)} to run | batch size {a.batch_size}")
    for r in tqdm(todo, desc="nave inference", unit="file"):
        p = frames.run_recording(r, forward, 60.0, 2.0, a.batch_size, False, "mean")
        mine, _ = cache_paths(r)
        mine.parent.mkdir(parents=True, exist_ok=True)
        tmp = mine.with_name(mine.stem + ".tmp.npz")
        np.savez_compressed(tmp, p=p.astype(np.float16))
        tmp.replace(mine)
        out[(r.dataset, r.filename)] = mine
    del net
    if device == "cuda":
        torch.cuda.empty_cache()
    return out, stored_thr


def sweep_task(site, c, kernel, files, thrs, gaps, mins, outdir):
    f_out = Path(outdir) / f"{site}_{CLS[c]}_{kernel}.csv"
    if f_out.exists():
        return str(f_out)
    names = [fn for fn, _ in files]
    gt = core.load_labels("validation", [site])
    gt = gt[(gt.cls == CLS[c]) & gt.filename.isin(set(names))].reset_index(drop=True)
    k = max(1, kernel // 20)
    k += int(k % 2 == 0)
    sm = []
    for _, path in files:
        with np.load(path) as z:
            col = z["p"][:, c].astype(np.float32)
        sm.append(median_filter(col, size=k))
    fe = core.epochs(pd.Series(names))
    fn_arr = np.array(names)
    rows = []
    for t in thrs:
        runs = []
        for p in sm:
            act = p > np.float64(t)
            d = np.diff(act.astype(np.int8), prepend=0, append=0)
            runs.append((np.flatnonzero(d == 1) * HOP, np.flatnonzero(d == -1) * HOP))
        for g in gaps:
            merged = []
            for st, en in runs:
                if len(st) == 0:
                    merged.append((st, en))
                    continue
                brk = np.r_[True, st[1:] - en[:-1] > g]
                last = np.r_[brk[1:], True]
                merged.append((st[brk], en[last]))
            for m in mins:
                S, E, I = [], [], []
                for i, (st, en) in enumerate(merged):
                    if len(st) == 0:
                        continue
                    dur = en - st
                    kp = (dur >= m) & (dur <= MAX_DUR)
                    if kp.any():
                        S.append(st[kp])
                        E.append(en[kp])
                        I.append(np.full(int(kp.sum()), i))
                if S:
                    S, E, I = np.concatenate(S), np.concatenate(E), np.concatenate(I)
                else:
                    S, E, I = np.empty(0), np.empty(0), np.empty(0, dtype=int)
                pred = pd.DataFrame({"dataset": site, "filename": fn_arr[I], "cls": CLS[c],
                                     "t0": fe[I] + S, "t1": fe[I] + E})
                pm, gm = core.official_match(pred, gt, 0.3)
                tp = int((gm >= 0).sum())
                rows.append({"site": site, "cls": CLS[c], "kernel": kernel, "gap": g, "mind": m, "thr": t,
                             "tp": tp, "fp": int((pm < 0).sum()), "fn": len(gt) - tp})
    pd.DataFrame(rows).to_csv(f_out, index=False)
    return str(f_out)


def loso(G, sites):
    out = []
    for c in CLS:
        gc = G[G.cls == c]
        for h in sites:
            tr = gc[gc.site != h].groupby(CFG, as_index=False)[["tp", "fp", "fn"]].sum()
            tr["f1"] = f1(tr.tp, tr.fp, tr.fn)
            tb = tr[(tr.kernel == BASE_K) & (tr.gap == BASE_G) & (tr.mind == BASE_M)]
            te = gc[gc.site == h]
            for name, b in (("default decoder", tb.loc[tb.f1.idxmax()]), ("tuned decoder", tr.loc[tr.f1.idxmax()])):
                r = te[(te.kernel == b.kernel) & (te.gap == b.gap) & (te.mind == b.mind) & (te.thr == b.thr)].iloc[0]
                out.append({"cls": c, "heldout": h, "decoder": name, "kernel": int(b.kernel), "gap": b.gap,
                            "mind": b.mind, "thr": b.thr, "tp": r.tp, "fp": r.fp, "fn": r.fn})
    L = pd.DataFrame(out)
    L["f1"] = f1(L.tp, L.fp, L.fn)
    return L


def main():
    a = parse_args()
    kernels = sorted(set(a.kernels) | {BASE_K})
    gaps = sorted(set(a.gaps) | {BASE_G})
    mins = sorted(set(a.min_durs) | {BASE_M})
    root = OUT / "decode_outputs"
    root.mkdir(parents=True, exist_ok=True)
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
    grid = [round(float(t), 4) for t in np.arange(a.thr_step, 0.951, a.thr_step)]
    thrs = sorted(set(grid) | {float(t) for t in stored})
    tag = hashlib.md5("|".join([str(sorted(probs)), str(thrs), str(gaps), str(mins)]).encode()).hexdigest()[:8]
    outdir = root / f"grid_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"sites {a.sites} | kernels {kernels} ms | merge gaps {gaps} s | min durations {mins} s | "
          f"{len(thrs)} thresholds | stored thresholds {dict(zip(CLS, stored))} | workers {a.workers}")
    tasks = [(s, c, k, [(r.filename, str(probs[(r.dataset, r.filename)])) for r in recs if r.dataset == s],
              thrs, gaps, mins, str(outdir)) for s in a.sites for c in range(3) for k in kernels]
    files = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(sweep_task, *t) for t in tasks]
        for f in tqdm(as_completed(futs), total=len(futs), desc="decoder sweep", unit="task"):
            files.append(f.result())
    G = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    G.to_csv(root / "decode_grid.csv", index=False)

    J = G.groupby(["cls"] + CFG, as_index=False)[["tp", "fp", "fn"]].sum()
    J["f1"] = f1(J.tp, J.fp, J.fn)
    ref = []
    for i, c in enumerate(CLS):
        r = J[(J.cls == c) & (J.kernel == BASE_K) & (J.gap == BASE_G) & (J.mind == BASE_M) & np.isclose(J.thr, stored[i])]
        ref.append({"class": c, "stored_thr": round(stored[i], 3), "F1_default_decoder_stored_thr": round(float(r.f1.iloc[0]), 3)})
    print("\nreference: default decoder (500 ms median, 0.5 s merge, 0.5 s min) at the checkpoint thresholds, all dev sites pooled (in-sample)")
    print(pd.DataFrame(ref).to_string(index=False))

    L = loso(G, a.sites)
    L.to_csv(root / "decode_loso_folds.csv", index=False)
    P = L.groupby(["cls", "decoder"])[["tp", "fp", "fn"]].sum()
    P["precision"] = P.tp / (P.tp + P.fp)
    P["recall"] = P.tp / (P.tp + P.fn)
    P["f1"] = f1(P.tp, P.fp, P.fn)
    P = P.reset_index()
    d0, d1 = P[P.decoder == "default decoder"].set_index("cls"), P[P.decoder == "tuned decoder"].set_index("cls")
    pooled = pd.DataFrame({"F1_default": d0.f1, "F1_tuned": d1.f1, "delta": d1.f1 - d0.f1,
                           "P_default": d0.precision, "R_default": d0.recall,
                           "P_tuned": d1.precision, "R_tuned": d1.recall}).reindex(CLS)
    pooled.to_csv(root / "decode_loso_pooled.csv")
    print("\nleave-one-site-out, held-out sites pooled; thresholds (and for 'tuned' also decoder settings) chosen on the other two sites")
    print(pooled.round(3).to_string())
    piv = L.pivot_table(index=["cls", "heldout"], columns="decoder", values="f1")
    piv["delta"] = piv["tuned decoder"] - piv["default decoder"]
    print("\nper held-out site F1")
    print(piv.reindex(CLS, level=0).round(3).to_string())
    cfg = L[L.decoder == "tuned decoder"][["cls", "heldout", "kernel", "gap", "mind", "thr"]]
    print("\nsettings chosen for each fold (tuned decoder)")
    print(cfg.to_string(index=False))

    print("\nin-sample sensitivity: best joined F1 over all other settings, per setting value")
    for fac, lab in (("kernel", "median kernel (ms)"), ("gap", "merge gap (s)"), ("mind", "min duration (s)")):
        print(f"\n{lab}")
        print(J.groupby(["cls", fac]).f1.max().unstack(fac).reindex(CLS).round(3).to_string())

    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    for i, c in enumerate(CLS):
        h = J[J.cls == c].groupby(["kernel", "gap"]).f1.max().unstack()
        ax[0, i].imshow(h.values, aspect="auto", cmap="viridis")
        ax[0, i].set_xticks(range(len(h.columns)))
        ax[0, i].set_xticklabels([f"{g:g}" for g in h.columns])
        ax[0, i].set_yticks(range(len(h.index)))
        ax[0, i].set_yticklabels(h.index)
        ax[0, i].set_xlabel("merge gap (s)")
        ax[0, i].set_ylabel("median kernel (ms)")
        ax[0, i].set_title(f"{c}: best joined F1 (in-sample)")
        lo, hi = np.nanmin(h.values), np.nanmax(h.values)
        for y in range(h.shape[0]):
            for x in range(h.shape[1]):
                v = h.values[y, x]
                ax[0, i].text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=8,
                              color="black" if (v - lo) / max(hi - lo, 1e-9) > 0.5 else "white")
        dl = piv.loc[c]["delta"].reindex(a.sites)
        vals = list(dl.values) + [pooled.loc[c, "delta"]]
        ax[1, i].bar(range(len(vals)), vals, color=[COLORS[c]] * len(a.sites) + ["#222222"])
        ax[1, i].axhline(0, color="#888888", lw=0.8)
        ax[1, i].set_xticks(range(len(vals)))
        ax[1, i].set_xticklabels(a.sites + ["pooled"], rotation=20, ha="right")
        ax[1, i].set_ylabel("F1 gain, tuned vs default decoder")
        ax[1, i].set_title(f"{c}: leave-one-site-out gain")
    fig.suptitle("NAVE decoder settings per class, dev sites, official scorer (strict per site)")
    fig.tight_layout()
    fig.savefig(root / "decode_sweep.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"results in {root}")


if __name__ == "__main__":
    main()
