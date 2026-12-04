import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import hilbert
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from aivis import paths

OUT = paths.ROOT / "outputs" / "phase2" / "drift"   # all outputs and caches, not in git
from aivis.phase1 import core
from decode_sweep import CLS, f1, sweep_task
from seed_agreement import class_prf, events, load_p, macro_b, match_system, predict_system, save_p, seed_path

QN = ["macro_B"] + [f"P_{c}" for c in CLS] + [f"R_{c}" for c in CLS] + [f"F1_{c}" for c in CLS]
COL = {"no TTA": "#999999", "restricted": "#4477AA", "full": "#EE6677"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", nargs="+", default=["casey2017", "kerguelen2014", "kerguelen2015"])
    p.add_argument("--real-sites", nargs="+", default=["kerguelen2019", "kerguelen2020"])
    p.add_argument("--real-files-per-site", type=int, default=40)
    p.add_argument("--seeds", nargs="+", type=int, default=[666])
    p.add_argument("--shifts", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0])
    p.add_argument("--restricted-max", type=float, default=1.0)
    p.add_argument("--thr-steps", nargs="+", type=float, default=[0.05, 0.02])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default=None)
    return p.parse_args()


def r3(x):
    return round(float(x), 3)


def pass_path(seed, rec, t):
    stem = Path(rec.filename).stem
    own = OUT / "tta_dev_outputs" / "cache" / f"seed{seed}" / rec.dataset / f"{stem}__{t:+.3f}.npz"
    cands = [own]
    if abs(t) < 1e-9:
        cands.append(seed_path(seed, rec))
    if seed == 666:
        for root in ("tta_outputs", "tta_kerguelen_outputs"):
            cands.append(HERE / root / "cache" / "nave" / rec.dataset / f"{stem}__{t:+.3f}.npz")
    for q in cands:
        if q.exists():
            return q
    return own


def shifted(rec, hz, tmp):
    x, sr = sf.read(str(rec.path), dtype="float64", always_2d=True)
    x = x[:, 0]
    y = np.real(hilbert(x) * np.exp(2j * np.pi * hz * np.arange(len(x)) / sr))
    dst = tmp / rec.dataset / f"{Path(rec.filename).stem}__{hz:+.3f}.wav"
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), y.astype(np.float32), sr, subtype="FLOAT", format="WAV")
    return replace(rec, path=dst)


def infer_passes(seed, todo, a, device, tmp):
    import torch
    from aivis import frames
    from aivis.models import nave as nave_model
    net, spec, _ = nave_model.load(paths.ROOT / "checkpoints" / "nave_seeds" / f"nave_k153_seed{seed}.pt", device)

    def forward(x):
        return torch.sigmoid(net(spec(x.to(device)))).float().cpu().numpy()

    for r, t in tqdm(todo, desc=f"seed {seed} passes", unit="pass"):
        src = r if abs(t) < 1e-9 else shifted(r, t, tmp)
        save_p(pass_path(seed, r, t), frames.run_recording(src, forward, 60.0, 2.0, a.batch_size, False, "mean"))
        if src is not r:
            src.path.unlink()
    del net
    if device == "cuda":
        torch.cuda.empty_cache()


def combine(seed, rec, ts):
    return np.max([load_p(pass_path(seed, rec, t)) for t in ts], axis=0)


def comb_path(seed, tag, rec):
    return OUT / "tta_dev_outputs" / "cache" / "combined" / f"seed{seed}" / tag / rec.dataset / f"{Path(rec.filename).stem}.npz"


def vec(c3):
    p, r, f = class_prf(c3)
    return np.concatenate([[macro_b(c3)], p, r, f])


def loso_thr(g, grid, sites):
    out = {}
    g = g[g.thr.isin(grid)]
    for c in CLS:
        gc = g[g.cls == c]
        for h in sites:
            tr = gc[gc.site != h].groupby("thr")[["tp", "fp", "fn"]].sum()
            out[(c, h)] = float(f1(tr.tp, tr.fp, tr.fn).idxmax())
    return out


def main():
    a = parse_args()
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = OUT / "tta_dev_outputs"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "tmp_audio"
    from aivis.recordings import list_recordings
    recs = sorted(list_recordings(split="validation", sites=a.sites), key=lambda r: (r.dataset, r.filename))
    gt = core.load_labels("validation", a.sites)
    real = []
    for s in a.real_sites:
        rs = list_recordings(split="evaluation", sites=[s])
        step = max(1, int(np.ceil(len(rs) / a.real_files_per_site)))
        real += rs[::step][:a.real_files_per_site]
    if a.smoke:
        a.boot = 100
        labelled = set(gt.filename)
        kept, n = [], {}
        for r in recs:
            if r.filename in labelled and n.get(r.dataset, 0) < 3:
                kept.append(r)
                n[r.dataset] = n.get(r.dataset, 0) + 1
        recs = kept
        real = [r for i, r in enumerate(real) if i % a.real_files_per_site < 2]
    gt = gt[gt.filename.isin({r.filename for r in recs})].reset_index(drop=True)
    full = [0.0] + [r3(s) for s in a.shifts]
    restr = [t for t in full if t <= a.restricted_max + 1e-9]
    conds = {"no TTA": [0.0], "restricted": restr, "full": full}
    tags = {k: "none" if v == [0.0] else "max_" + "_".join(f"{t:+.1f}" for t in v) for k, v in conds.items()}
    grids = {f"{s:g}": sorted(set(round(float(t), 4) for t in np.arange(s, 0.981 if s < 0.05 else 0.951, s))) for s in a.thr_steps}
    head = f"{a.thr_steps[0]:g}"
    thrs = sorted(set(t for g in grids.values() for t in g))
    hours = sum(r.duration_s for r in recs) / 3600
    print(f"device {device} | {len(recs)} dev files ({hours:.0f} h), {len(real)} files from {a.real_sites} | seeds {a.seeds} | "
          f"max over shifts: no TTA {conds['no TTA']}, restricted {restr}, full {full} Hz | threshold grids {list(grids)} (headline {head}) | "
          f"batch size {a.batch_size} | workers {a.workers}")
    for seed in a.seeds:
        todo = sorted([(r, t) for r in recs + real for t in full if not pass_path(seed, r, t).exists()], key=lambda x: (x[1], x[0].dataset, x[0].filename))
        print(f"seed {seed}: {len(recs + real) * len(full) - len(todo)} passes cached, {len(todo)} to run")
        if todo:
            infer_passes(seed, todo, a, device, tmp)
    for seed in a.seeds:
        for cname, ts in conds.items():
            for r in tqdm(recs, desc=f"combine seed {seed} {cname}", unit="file", leave=False):
                f = comb_path(seed, tags[cname], r)
                if not f.exists():
                    save_p(f, combine(seed, r, ts))
    tag = hashlib.md5("|".join([str([(r.dataset, r.filename) for r in recs]), str(thrs), str(full), str(a.seeds)]).encode()).hexdigest()[:8]
    futs = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for seed in a.seeds:
            for cname in conds:
                od = out / f"grid_{tag}" / f"seed{seed}" / cname.replace(" ", "_")
                od.mkdir(parents=True, exist_ok=True)
                for s in a.sites:
                    files = [(r.filename, str(comb_path(seed, tags[cname], r))) for r in recs if r.dataset == s]
                    for c in range(3):
                        futs[pool.submit(sweep_task, s, c, 500, files, thrs, [0.5], [0.5], str(od))] = (seed, cname)
        parts = {}
        for f in tqdm(as_completed(futs), total=len(futs), desc="threshold sweeps", unit="task"):
            parts.setdefault(futs[f], []).append(f.result())
    G = {k: pd.concat([pd.read_csv(f) for f in fl], ignore_index=True) for k, fl in parts.items()}

    fe = core.epochs(pd.Series([r.filename for r in recs]))
    fidx = {(r.dataset, r.filename): i for i, r in enumerate(recs)}
    lf = np.array([fidx[(d, f)] for d, f in zip(gt.dataset, gt.filename)])
    lc = np.array([CLS.index(c) for c in gt.cls])
    cnt, evh, thr_rows = {}, {}, []
    for seed in a.seeds:
        for cname in conds:
            for gname, grid in grids.items():
                thr = loso_thr(G[(seed, cname)], grid, a.sites)
                P = predict_system(f"seed{seed} {cname} {gname}", lambda r, seed=seed, cname=cname: comb_path(seed, tags[cname], r), recs, thr, fe)
                P["matched"], h = match_system(P, gt)
                c3 = np.zeros((len(recs), 3, 3))
                np.add.at(c3, (lf[h], lc[h], 0), 1)
                np.add.at(c3, (lf[~h], lc[~h], 2), 1)
                un = P[~P.matched]
                np.add.at(c3, (np.array([fidx[(d, f)] for d, f in zip(un.dataset, un.filename)], dtype=int),
                               np.array([CLS.index(c) for c in un.cls], dtype=int), 1), 1)
                cnt[(seed, cname, gname)] = c3
                evh[(seed, cname, gname)] = {c: (P.cls == c).sum() / hours for c in CLS}
                for (c, hs), t in thr.items():
                    thr_rows.append({"seed": seed, "condition": cname, "grid": gname, "cls": c, "heldout": hs, "thr": t})
    pd.DataFrame(thr_rows).to_csv(out / "tta_dev_thresholds.csv", index=False)

    site_of = np.array([r.dataset for r in recs])
    groups = [np.flatnonzero(site_of == s) for s in a.sites]
    rng = np.random.default_rng(a.boot_seed)
    keys = list(cnt)
    draws = {k: np.zeros((a.boot, len(QN))) for k in keys}
    for b in tqdm(range(a.boot), desc="bootstrap", unit="rep"):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        for k in keys:
            draws[k][b] = vec(cnt[k][idx].sum(0))
    point = {k: vec(cnt[k].sum(0)) for k in keys}
    if len(a.seeds) > 1:
        for cname in conds:
            for gname in grids:
                ks = [(s, cname, gname) for s in a.seeds]
                point[("mean", cname, gname)] = np.mean([point[k] for k in ks], axis=0)
                draws[("mean", cname, gname)] = np.mean([draws[k] for k in ks], axis=0)
    rows = []
    for (seed, cname, gname), pv in point.items():
        base = (seed, "no TTA", gname)
        dd = draws[(seed, cname, gname)] - draws[base]
        for qi, q in enumerate(QN):
            lo, hi = np.nanpercentile(draws[(seed, cname, gname)][:, qi], [2.5, 97.5])
            dlo, dhi = np.nanpercentile(dd[:, qi], [2.5, 97.5])
            rows.append({"seed": seed, "grid": gname, "condition": cname, "quantity": q, "estimate": pv[qi], "lo": lo, "hi": hi,
                         "delta_vs_no_TTA": pv[qi] - point[base][qi], "delta_lo": dlo, "delta_hi": dhi})
    R = pd.DataFrame(rows)
    R.to_csv(out / "tta_dev_scores.csv", index=False)

    def fmt(r):
        return f"{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]"

    def fmtd(r):
        return f"{r.delta_vs_no_TTA:+.3f} [{r.delta_lo:+.3f}, {r.delta_hi:+.3f}]"

    for gname in grids:
        print(f"\nmacro B, dev sites joined, LOSO thresholds on the {gname} grid, 95% CI over files; delta is against no TTA (paired)")
        m = R[(R.grid == gname) & (R.quantity == "macro_B")]
        print(pd.DataFrame({"seed": m.seed, "condition": m.condition, "macro_B": [fmt(r) for r in m.itertuples()],
                            "delta": [fmtd(r) for r in m.itertuples()]}).to_string(index=False))
    print(f"\nper class precision, recall and F1 on the {head} grid, with the change against no TTA, and detections per hour of audio")
    for c in CLS:
        print(f"\n{c}")
        rows2 = []
        for (seed, cname, gname), pv in point.items():
            if gname != head:
                continue
            x = {q: R[(R.seed == seed) & (R.grid == head) & (R.condition == cname) & (R.quantity == q)].iloc[0] for q in (f"P_{c}", f"R_{c}", f"F1_{c}")}
            rows2.append({"seed": seed, "condition": cname, "precision": fmt(x[f"P_{c}"]), "d_precision": fmtd(x[f"P_{c}"]),
                          "recall": fmt(x[f"R_{c}"]), "d_recall": fmtd(x[f"R_{c}"]), "F1": f"{x[f'F1_{c}'].estimate:.3f}",
                          "d_F1": fmtd(x[f"F1_{c}"]), "events_per_h": round(float(np.mean([evh[(s, cname, head)][c] for s in (a.seeds if seed == 'mean' else [seed])])), 2)})
        print(pd.DataFrame(rows2).to_string(index=False))
    tr = pd.DataFrame(thr_rows)
    tr = tr[tr.grid == head].groupby(["seed", "condition", "cls"]).thr.apply(lambda x: "/".join(f"{v:.2f}" for v in x)).unstack("cls")
    print(f"\nLOSO thresholds chosen on the {head} grid (one per held-out site: {a.sites})")
    print(tr.to_string())

    rr = []
    for seed in a.seeds:
        for cname, ts in conds.items():
            g = G[(seed, cname)]
            g = g[g.thr.isin(grids[head])].groupby(["cls", "thr"])[["tp", "fp", "fn"]].sum().reset_index()
            thr_all = {c: float(g[g.cls == c].assign(f=lambda d: f1(d.tp, d.fp, d.fn)).set_index("thr").f.idxmax()) for c in CLS}
            n = {}
            for r in tqdm(real, desc=f"real data seed {seed} {cname}", unit="file", leave=False):
                p = combine(seed, r, ts)
                for ci, c in enumerate(CLS):
                    n[(r.dataset, c)] = n.get((r.dataset, c), 0) + len(events(median_filter(p[:, ci], size=25), np.float64(thr_all[c]))[0])
            for s in a.real_sites + ["both"]:
                hs = sum(r.duration_s for r in real if s == "both" or r.dataset == s) / 3600
                row = {"seed": seed, "condition": cname, "site": s, "hours": round(hs, 1), "thresholds": "/".join(f"{thr_all[c]:.2f}" for c in CLS)}
                for c in CLS:
                    row[f"{c}_per_h"] = sum(v for (d, cc), v in n.items() if cc == c and (s == "both" or d == s)) / hs
                rr.append(row)
    RR = pd.DataFrame(rr)
    for c in CLS:
        RR[f"{c}_x"] = [r[f"{c}_per_h"] / RR[(RR.seed == r.seed) & (RR.condition == "no TTA") & (RR.site == r.site)][f"{c}_per_h"].iloc[0] for _, r in RR.iterrows()]
    RR.to_csv(out / "tta_real_rates.csv", index=False)
    print(f"\nreal data {a.real_sites}: detections per hour with thresholds tuned on all three dev sites for each condition (the {head} grid, in-sample); _x is relative to no TTA")
    print(RR.round(2).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    h0 = R[(R.grid == head) & (R.quantity == "macro_B")]
    seeds_plot = ["mean"] if len(a.seeds) > 1 else a.seeds
    for k, cname in enumerate(conds):
        for si, sd in enumerate(seeds_plot):
            x = h0[(h0.seed == sd) & (h0.condition == cname)].iloc[0]
            ax[0].bar(si + k * 0.27, x.delta_vs_no_TTA, 0.27, color=COL[cname], label=cname if si == 0 else None,
                      yerr=[[x.delta_vs_no_TTA - x.delta_lo], [x.delta_hi - x.delta_vs_no_TTA]], capsize=3)
    ax[0].axhline(0, color="#888888", lw=0.8)
    ax[0].set_xticks([si + 0.27 for si in range(len(seeds_plot))])
    ax[0].set_xticklabels([str(s) for s in seeds_plot])
    ax[0].set_ylabel("macro B change vs no TTA")
    ax[0].set_title(f"cost on dev, LOSO thresholds ({head} grid)")
    ax[0].legend(fontsize=8)
    sd = seeds_plot[0]
    for k, cname in enumerate(conds):
        for qi, q in enumerate(["P_bp", "R_bp"]):
            x = R[(R.seed == sd) & (R.grid == head) & (R.condition == cname) & (R.quantity == q)].iloc[0]
            ax[1].bar(qi + k * 0.27, x.estimate, 0.27, color=COL[cname], yerr=[[x.estimate - x.lo], [x.hi - x.estimate]], capsize=3,
                      label=cname if qi == 0 else None)
    ax[1].set_xticks([0.27, 1.27])
    ax[1].set_xticklabels(["BP precision", "BP recall"])
    ax[1].set_title("BP, dev, LOSO thresholds")
    ax[1].legend(fontsize=8)
    b = RR[(RR.site == "both") & (RR.seed == a.seeds[0])]
    for k, cname in enumerate(conds):
        x = b[b.condition == cname].iloc[0]
        for ci, c in enumerate(CLS):
            ax[2].bar(ci + k * 0.27, x[f"{c}_x"], 0.27, color=COL[cname], label=cname if ci == 0 else None)
    ax[2].axhline(1, color="#888888", lw=0.8)
    ax[2].set_xticks([0.27 + i for i in range(3)])
    ax[2].set_xticklabels(CLS)
    ax[2].set_ylabel("detections per hour relative to no TTA")
    ax[2].set_title(f"real data {a.real_sites}, retuned thresholds")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "tta_dev.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"results in {out}")


if __name__ == "__main__":
    main()
