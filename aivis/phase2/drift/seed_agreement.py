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
sys.path.insert(0, str(HERE))

from aivis import paths

OUT = paths.ROOT / "outputs" / "phase2" / "drift"   # all outputs and caches, not in git
from aivis.phase1 import core
from decode_sweep import CLS, cache_paths, f1, sweep_task

HOP = 0.02


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", nargs="+", default=["casey2017", "kerguelen2014", "kerguelen2015"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 42, 666, 1337])
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--agree-iou", type=float, default=0.3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default=None)
    return p.parse_args()


def seed_path(seed, rec):
    if seed == 666:
        for q in cache_paths(rec):
            if q.exists():
                return q
    return OUT / "seed_outputs" / "cache" / f"seed{seed}" / rec.dataset / f"{Path(rec.filename).stem}.npz"


def ens_path(seeds, rec):
    tag = "-".join(str(s) for s in seeds)
    return OUT / "seed_outputs" / "cache" / f"ensemble_{tag}" / rec.dataset / f"{Path(rec.filename).stem}.npz"


def load_p(f):
    with np.load(f) as z:
        return z["p"].astype(np.float32)


def save_p(f, p):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez_compressed(tmp, p=p.astype(np.float16))
    tmp.replace(f)


def infer_seed(seed, todo, a, device):
    import torch
    from aivis import frames
    from aivis.models import nave as nave_model
    net, spec, _ = nave_model.load(paths.ROOT / "checkpoints" / "nave_seeds" / f"nave_k153_seed{seed}.pt", device)

    def forward(x):
        return torch.sigmoid(net(spec(x.to(device)))).float().cpu().numpy()

    for r in tqdm(todo, desc=f"seed {seed}", unit="file"):
        save_p(seed_path(seed, r), frames.run_recording(r, forward, 60.0, 2.0, a.batch_size, False, "mean"))
    del net
    if device == "cuda":
        torch.cuda.empty_cache()


def events(p, thr):
    act = p > thr
    d = np.diff(act.astype(np.int8), prepend=0, append=0)
    st, en = np.flatnonzero(d == 1) * HOP, np.flatnonzero(d == -1) * HOP
    if len(st) == 0:
        return st, en
    brk = np.r_[True, st[1:] - en[:-1] > 0.5]
    st, en = st[brk], en[np.r_[brk[1:], True]]
    keep = (en - st >= 0.5) & (en - st <= 30.0)
    return st[keep], en[keep]


def hit(a_s, a_e, b_s, b_e, thr):
    if len(a_s) == 0:
        return np.zeros(0, bool)
    if len(b_s) == 0:
        return np.zeros(len(a_s), bool)
    inter = np.clip(np.minimum(a_e[:, None], b_e[None]) - np.maximum(a_s[:, None], b_s[None]), 0, None)
    union = (a_e - a_s)[:, None] + (b_e - b_s)[None] - inter
    return ((inter / np.maximum(union, 1e-9)) >= thr).any(axis=1)


def predict_system(name, pathfn, recs, thr, fe):
    cols = {k: [] for k in ("dataset", "filename", "cls", "s", "e", "fe")}
    for i, r in enumerate(tqdm(recs, desc=f"events {name}", unit="file", leave=False)):
        p = load_p(pathfn(r))
        for ci, c in enumerate(CLS):
            st, en = events(median_filter(p[:, ci], size=25), np.float64(thr[(c, r.dataset)]))
            n = len(st)
            if n:
                cols["dataset"] += [r.dataset] * n
                cols["filename"] += [r.filename] * n
                cols["cls"] += [c] * n
                cols["s"] += list(st)
                cols["e"] += list(en)
                cols["fe"] += [fe[i]] * n
    P = pd.DataFrame(cols)
    P["t0"], P["t1"] = P.fe + P.s, P.fe + P.e
    return P


def match_system(P, gt):
    matched = np.zeros(len(P), bool)
    hits = np.zeros(len(gt), bool)
    for ds, g in gt.groupby("dataset", sort=False):
        ip = np.flatnonzero((P.dataset == ds).to_numpy())
        pm, gm = core.official_match(P.iloc[ip].reset_index(drop=True), g.reset_index(drop=True), 0.3)
        matched[ip] = pm >= 0
        hits[g.index.to_numpy()] = gm >= 0
    return matched, hits


def macro_b(c3):
    tp, fp, fn = c3[:, 0], c3[:, 1], c3[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        p, r = tp / (tp + fp), tp / (tp + fn)
    pm, rm = np.nanmean(p) if (~np.isnan(p)).any() else 0.0, np.nanmean(r)
    return 0.0 if pm + rm == 0 else 2 * pm * rm / (pm + rm)


def class_prf(c3):
    tp, fp, fn = c3[:, 0], c3[:, 1], c3[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)


def main():
    a = parse_args()
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = OUT / "seed_outputs"
    out.mkdir(parents=True, exist_ok=True)
    from aivis.recordings import list_recordings
    recs = sorted(list_recordings(split="validation", sites=a.sites), key=lambda r: (r.dataset, r.filename))
    gt = core.load_labels("validation", a.sites)
    if a.smoke:
        labelled = set(gt.filename)
        kept, n = [], {}
        for r in recs:
            if r.filename in labelled and n.get(r.dataset, 0) < 3:
                kept.append(r)
                n[r.dataset] = n.get(r.dataset, 0) + 1
        recs = kept
    gt = gt[gt.filename.isin({r.filename for r in recs})].reset_index(drop=True)
    seeds = list(a.seeds)
    print(f"device {device} | {len(recs)} files | seeds {seeds} | batch size {a.batch_size} | workers {a.workers} | "
          f"default decoder, leave-one-site-out thresholds on a {a.thr_step:g} grid for every system")
    for s in seeds:
        todo = [r for r in recs if not seed_path(s, r).exists()]
        print(f"seed {s}: {len(recs) - len(todo)} cached, {len(todo)} to run")
        if todo:
            infer_seed(s, todo, a, device)
    for r in tqdm(recs, desc="ensemble (mean probability)", unit="file"):
        f = ens_path(seeds, r)
        if not f.exists():
            save_p(f, np.mean([load_p(seed_path(s, r)) for s in seeds], axis=0))
    systems = {f"seed{s}": (lambda r, s=s: seed_path(s, r)) for s in seeds}
    systems["ensemble"] = lambda r: ens_path(seeds, r)
    thrs = sorted(set(round(float(t), 4) for t in np.arange(a.thr_step, 0.981, a.thr_step)))
    tag = hashlib.md5("|".join([str([(r.dataset, r.filename) for r in recs]), str(thrs), str(seeds)]).encode()).hexdigest()[:8]
    futs = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name, fn in systems.items():
            od = out / f"grid_{tag}" / name
            od.mkdir(parents=True, exist_ok=True)
            for s in a.sites:
                files = [(r.filename, str(fn(r))) for r in recs if r.dataset == s]
                for c in range(3):
                    futs[pool.submit(sweep_task, s, c, 500, files, thrs, [0.5], [0.5], str(od))] = name
        parts = {n: [] for n in systems}
        for f in tqdm(as_completed(futs), total=len(futs), desc="threshold sweeps", unit="task"):
            parts[futs[f]].append(f.result())
    G = {n: pd.concat([pd.read_csv(f) for f in fl], ignore_index=True) for n, fl in parts.items()}

    thr_of = {}
    for n, g in G.items():
        d = {}
        for c in CLS:
            gc = g[g.cls == c]
            for h in a.sites:
                tr = gc[gc.site != h].groupby("thr")[["tp", "fp", "fn"]].sum()
                d[(c, h)] = float(f1(tr.tp, tr.fp, tr.fn).idxmax())
        thr_of[n] = d
    pd.DataFrame([{"system": n, "cls": c, "heldout": h, "thr": t} for n, d in thr_of.items() for (c, h), t in d.items()]
                 ).to_csv(out / "seed_loso_thresholds.csv", index=False)

    fe = core.epochs(pd.Series([r.filename for r in recs]))
    fidx = {(r.dataset, r.filename): i for i, r in enumerate(recs)}
    lf = np.array([fidx[(d, f)] for d, f in zip(gt.dataset, gt.filename)])
    lc = np.array([CLS.index(c) for c in gt.cls])
    cnt, preds, hits = {}, {}, {}
    for n, fn in systems.items():
        P = predict_system(n, fn, recs, thr_of[n], fe)
        P["matched"], h = match_system(P, gt)
        c3 = np.zeros((len(recs), 3, 3))
        np.add.at(c3, (lf[h], lc[h], 0), 1)
        np.add.at(c3, (lf[~h], lc[~h], 2), 1)
        un = P[~P.matched]
        np.add.at(c3, (np.array([fidx[(d, f)] for d, f in zip(un.dataset, un.filename)], dtype=int),
                       np.array([CLS.index(c) for c in un.cls], dtype=int), 1), 1)
        cnt[n], preds[n], hits[n] = c3, P, h

    names = list(systems)
    site_of = np.array([r.dataset for r in recs])
    groups = [np.flatnonzero(site_of == s) for s in a.sites]
    rng = np.random.default_rng(a.boot_seed)
    draws = {n: [] for n in names}
    for _ in tqdm(range(a.boot), desc="bootstrap", unit="rep"):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        for n in names:
            draws[n].append(macro_b(cnt[n][idx].sum(0)))
    D = {n: np.array(v) for n, v in draws.items()}
    seed_names = [f"seed{s}" for s in seeds]
    mean_seed_draw = np.mean([D[n] for n in seed_names], axis=0)
    rows = []
    for n in names:
        p, r, ff = class_prf(cnt[n].sum(0))
        lo, hi = np.percentile(D[n], [2.5, 97.5])
        rows.append({"system": n, "macro_B": macro_b(cnt[n].sum(0)), "ci_low": lo, "ci_high": hi,
                     **{f"F1_{c}": ff[i] for i, c in enumerate(CLS)}, **{f"P_{c}": p[i] for i, c in enumerate(CLS)},
                     **{f"R_{c}": r[i] for i, c in enumerate(CLS)}})
    S = pd.DataFrame(rows)
    S.to_csv(out / "seed_scores.csv", index=False)
    print("\nleave-one-site-out scores, held-out sites pooled, 95% CI over files")
    print(S.round(3).to_string(index=False))
    sv = S[S.system.isin(seed_names)].macro_B
    diff = D["ensemble"] - mean_seed_draw
    print(f"\nsingle seeds: mean macro B {sv.mean():.3f}, sd {sv.std():.3f}, range {sv.min():.3f} to {sv.max():.3f}")
    print(f"ensemble minus mean of the single seeds: {macro_b(cnt['ensemble'].sum(0)) - np.mean([macro_b(cnt[n].sum(0)) for n in seed_names]):+.3f} "
          f"[{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]")

    K = np.sum([hits[n] for n in seed_names], axis=0)
    lrows, kdist = [], {}
    for ci, c in enumerate(CLS):
        m = lc == ci
        rec_s = [hits[n][m].mean() for n in seed_names]
        ind = np.array([1.0])
        for r in rec_s:
            ind = np.convolve(ind, [1 - r, r])
        obs = np.bincount(K[m], minlength=len(seeds) + 1) / m.sum()
        kdist[c] = (obs, ind)
        for k in range(len(seeds) + 1):
            lrows.append({"cls": c, "seeds_that_hit": k, "labels": int((K[m] == k).sum()), "share": obs[k], "share_if_seeds_were_independent": ind[k]})
    L = pd.DataFrame(lrows)
    L.to_csv(out / "seed_label_agreement.csv", index=False)
    print(f"\nhow many of the {len(seeds)} seeds hit each label (each seed at its own leave-one-site-out thresholds); "
          "the last column is what you would see if seeds failed independently with the same recall")
    print(L.round(3).to_string(index=False))

    keyed = {}
    for n in seed_names:
        P = preds[n]
        keyed[n] = {k: (P.s.to_numpy()[ix], P.e.to_numpy()[ix]) for k, ix in P.groupby(["dataset", "filename", "cls"]).indices.items()}
    arows, agr = [], {}
    for n in seed_names:
        P = preds[n]
        ag = np.zeros(len(P), int)
        for key, ix in P.groupby(["dataset", "filename", "cls"]).indices.items():
            s_, e_ = P.s.to_numpy()[ix], P.e.to_numpy()[ix]
            for o in seed_names:
                if o != n and key in keyed[o]:
                    ag[ix] += hit(s_, e_, keyed[o][key][0], keyed[o][key][1], a.agree_iou)
        agr[n] = ag
    allp = pd.concat([preds[n].assign(agree=agr[n], system=n) for n in seed_names], ignore_index=True)
    for c in CLS:
        g = allp[allp.cls == c]
        for k in range(len(seeds)):
            gk = g[g.agree == k]
            arows.append({"cls": c, "other_seeds_that_agree": k, "events": len(gk), "precision": gk.matched.mean() if len(gk) else np.nan})
    Ag = pd.DataFrame(arows)
    Ag.to_csv(out / "seed_event_agreement.csv", index=False)
    print("\nprecision of an event by the number of other seeds that produce an overlapping event (pooled over seeds)")
    print(Ag.round(3).to_string(index=False))

    nl = np.array([(lc == ci).sum() for ci in range(3)])
    frows = []
    for k in range(len(seeds)):
        b, pp, rr = [], [], []
        for n in seed_names:
            P = preds[n][agr[n] >= k]
            tp = np.array([(P.matched & (P.cls == c)).sum() for c in CLS], float)
            fp = np.array([((~P.matched) & (P.cls == c)).sum() for c in CLS], float)
            c3 = np.stack([tp, fp, nl - tp], axis=1)
            b.append(macro_b(c3))
            p_, r_, _ = class_prf(c3)
            pp.append(np.nanmean(p_))
            rr.append(np.mean(r_))
        frows.append({"keep_events_agreed_by_at_least_k_other_seeds": k, "mean_precision": np.mean(pp), "mean_recall": np.mean(rr), "macro_B": np.mean(b)})
    Fr = pd.DataFrame(frows)
    Fr.to_csv(out / "seed_agreement_filter.csv", index=False)
    print("\nfiltering a single seed's events by seed agreement (mean over seeds; a removed event is not replaced, "
          "so this ignores re-matching), against the ensemble")
    print(Fr.round(3).to_string(index=False))
    print(f"ensemble macro B {macro_b(cnt['ensemble'].sum(0)):.3f}, mean single seed {sv.mean():.3f}")

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    x = np.arange(len(names))
    ax[0, 0].bar(x, S.macro_B, color=["#999999"] * len(seed_names) + ["#CC3311"],
                 yerr=[S.macro_B - S.ci_low, S.ci_high - S.macro_B], capsize=3)
    ax[0, 0].set_xticks(x)
    ax[0, 0].set_xticklabels(names, rotation=20)
    ax[0, 0].set_ylim(max(0, S.ci_low.min() - 0.05), S.ci_high.max() + 0.03)
    ax[0, 0].set_ylabel("macro B (leave-one-site-out)")
    ax[0, 0].set_title("single seeds and the mean-probability ensemble")
    w = 0.8 / 3
    cols = ["#0077BB", "#EE7733", "#009988"]
    for ci, c in enumerate(CLS):
        obs, ind = kdist[c]
        ax[0, 1].bar(np.arange(len(obs)) + ci * w, obs, w, color=cols[ci], label=c)
        ax[0, 1].scatter(np.arange(len(obs)) + ci * w, ind, color="black", marker="_", s=120, zorder=3, label="if independent" if ci == 0 else None)
    ax[0, 1].set_xticks(np.arange(len(seeds) + 1) + w)
    ax[0, 1].set_xticklabels(range(len(seeds) + 1))
    ax[0, 1].set_xlabel("number of seeds that hit the label")
    ax[0, 1].set_ylabel("share of labels")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].set_title("are misses shared between seeds?")
    for ci, c in enumerate(CLS):
        g = Ag[Ag.cls == c]
        ax[1, 0].plot(g.other_seeds_that_agree, g.precision, marker="o", color=cols[ci], label=c)
    ax[1, 0].set_xlabel("number of other seeds that agree")
    ax[1, 0].set_ylabel("precision of the event")
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].set_title("does seed agreement predict a true detection?")
    ax[1, 1].plot(Fr.iloc[:, 0], Fr.macro_B, marker="o", color="#222222", label="single seed, agreement-filtered")
    ax[1, 1].axhline(macro_b(cnt["ensemble"].sum(0)), color="#CC3311", label="ensemble")
    ax[1, 1].axhline(sv.mean(), color="#999999", ls="--", label="mean single seed")
    ax[1, 1].set_xlabel("keep events agreed by at least k other seeds")
    ax[1, 1].set_ylabel("macro B")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].set_title("agreement filtering vs ensembling")
    fig.tight_layout()
    fig.savefig(out / "seed_agreement.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"results in {out}")


if __name__ == "__main__":
    main()
