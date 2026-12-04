import argparse
import hashlib
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import hilbert
from tqdm import tqdm

try:
    import tomllib
except ModuleNotFoundError:
    import tomli
    sys.modules["tomllib"] = tomli

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from aivis import paths

OUT = paths.ROOT / "outputs" / "phase2" / "drift"   # all outputs and caches, not in git
from aivis.phase1 import core
from decode_sweep import CLS, sweep_task
from seed_agreement import events, load_p, match_system, save_p
from shift_max_dev import QN, combine, comb_path, loso_thr, pass_path, r3, vec

CONTRASTS = [
    ("cost of drift (plain)", "drift plain", "no drift plain"),
    ("recovery under drift (BMABZ-only TTA vs plain)", "drift BMABZ-only TTA", "drift plain"),
    ("remaining gap (drift BMABZ-only TTA vs no drift plain)", "drift BMABZ-only TTA", "no drift plain"),
    ("cost without drift (BMABZ-only TTA vs plain)", "no drift BMABZ-only TTA", "no drift plain"),
]
SYSTEMS = ["no drift plain", "no drift BMABZ-only TTA", "drift plain", "drift all-class TTA", "drift BMABZ-only TTA"]
COND = ("np", "nt", "dp", "dt")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", nargs="+", default=["casey2017", "kerguelen2014", "kerguelen2015"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 42, 666, 1337])
    p.add_argument("--drift-hz", type=float, default=0.5)
    p.add_argument("--shifts", nargs="+", type=float, default=[0.5, 1.0])
    p.add_argument("--thr-steps", nargs="+", type=float, default=[0.05, 0.02])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) // 2)))
    p.add_argument("--prefetch", type=int, default=3)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default=None)
    return p.parse_args()


def tg(ts):
    return "none" if ts == [0.0] else "max_" + "_".join(f"{t:+.1f}" for t in ts)


def prep_audio(rec, t):
    x, sr = sf.read(str(rec.path), dtype="float64", always_2d=True)
    x = x[:, 0]
    if abs(t) >= 1e-9:
        x = np.real(hilbert(x) * np.exp(2j * np.pi * t * np.arange(len(x)) / sr))
    return x.astype(np.float32), sr


def stitch(outs, hop):
    total = max(s + p.shape[0] * hop for s, p in outs) // hop + 1
    acc = np.zeros((total, outs[0][1].shape[1]), dtype=np.float64)
    cnt = np.zeros(total, dtype=np.float64)
    for s, p in outs:
        f0 = s // hop
        acc[f0:f0 + len(p)] += p
        cnt[f0:f0 + len(p)] += 1
    return (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)


def infer(items, recs, a, device):
    import torch
    from aivis import frames
    from aivis.models import nave as nave_model
    torch.backends.cudnn.benchmark = True
    seeds = sorted({s for _, _, ss in items for s in ss})
    nets, spec = {}, None
    for s in seeds:
        net, sp, _ = nave_model.load(paths.ROOT / "checkpoints" / "nave_seeds" / f"nave_k153_seed{s}.pt", device)
        nets[s] = net
        if spec is None:
            spec = sp
    use_amp = a.amp and device == "cuda"
    hop = frames.HOP
    bar = tqdm(total=sum(len(ss) for _, _, ss in items), desc="inference", unit="pass")
    pending = []
    with torch.inference_mode(), ThreadPoolExecutor(a.prefetch) as pre, ThreadPoolExecutor(2) as wr:
        q, it = deque(), iter(items)

        def feed():
            while len(q) < a.prefetch + 1:
                nxt = next(it, None)
                if nxt is None:
                    return
                q.append((nxt, pre.submit(prep_audio, recs[nxt[0]], nxt[1])))

        feed()
        while q:
            (i, t, ss), fut = q.popleft()
            feed()
            audio, sr = fut.result()
            by_len = {}
            for s0, e0 in frames.tiles(len(audio), sr, 60.0, 2.0, False):
                by_len.setdefault(e0 - s0, []).append((s0, e0))
            outs = {s: [] for s in ss}
            for group in by_len.values():
                for k in range(0, len(group), a.batch_size):
                    chunk = group[k:k + a.batch_size]
                    x = torch.from_numpy(np.stack([audio[s0:e0] for s0, e0 in chunk])).to(device)
                    feat = spec(x)
                    for s in ss:
                        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                            o = nets[s](feat)
                        pr = torch.sigmoid(o.float()).cpu().numpy()
                        for (s0, e0), pj in zip(chunk, pr):
                            outs[s].append((s0, pj[:min((e0 - s0) // hop, pj.shape[0])]))
            for s in ss:
                pending.append(wr.submit(save_p, pass_path(s, recs[i], t), stitch(outs[s], hop)))
            bar.update(len(ss))
            still = []
            for f in pending:
                if f.done():
                    f.result()
                else:
                    still.append(f)
            pending = still
        for f in pending:
            f.result()
    bar.close()
    del nets
    if device == "cuda":
        torch.cuda.empty_cache()


def legacy_dir(seed, cname, sites, thrs):
    sub = "no_TTA" if cname == "ref plain" else "restricted"
    cands = sorted((OUT / "tta_bmabz_outputs").glob(f"grid_*/seed{seed}/{sub}"), key=lambda p: p.stat().st_mtime, reverse=True)
    for d in cands:
        fs = [d / f"{s}_{CLS[c]}_500.csv" for s in sites for c in range(3)]
        if all(f.exists() for f in fs) and set(np.round(pd.read_csv(fs[0]).thr, 4)) == set(thrs):
            return d
    return None


def spot_task(d, site, c, files, thrs, tmpd):
    Path(tmpd).mkdir(parents=True, exist_ok=True)
    new = pd.read_csv(sweep_task(site, c, 500, files, [0.8], [0.5], [0.5], str(tmpd)))
    old = pd.read_csv(Path(d) / f"{site}_{CLS[c]}_500.csv")
    old = old[np.isclose(old.thr, 0.8)]
    return all(int(new[k].iloc[0]) == int(old[k].iloc[0]) for k in ("tp", "fp", "fn"))


def seed_counts(job):
    seed, recs, gt, fe, thr, tags, gnames = job
    fidx = {(r.dataset, r.filename): i for i, r in enumerate(recs)}
    lf = np.array([fidx[(d, f)] for d, f in zip(gt.dataset, gt.filename)])
    lc = np.array([CLS.index(c) for c in gt.cls])
    acc = {(g, c): {k: [] for k in ("dataset", "filename", "cls", "s", "e", "fe")} for g in gnames for c in COND}
    for i, r in enumerate(recs):
        for cond in COND:
            p = load_p(comb_path(seed, tags[cond], r))
            sm = [median_filter(p[:, ci], size=25) for ci in range(len(CLS))]
            which = "plain" if cond in ("np", "dp") else "tta"
            for g in gnames:
                cols = acc[(g, cond)]
                for ci, c in enumerate(CLS):
                    st, en = events(sm[ci], np.float64(thr[(g, which)][(c, r.dataset)]))
                    n = len(st)
                    if n:
                        cols["dataset"] += [r.dataset] * n
                        cols["filename"] += [r.filename] * n
                        cols["cls"] += [c] * n
                        cols["s"] += list(st)
                        cols["e"] += list(en)
                        cols["fe"] += [fe[i]] * n
    res = {}
    for key, cols in acc.items():
        P = pd.DataFrame(cols)
        P["t0"], P["t1"] = P.fe + P.s, P.fe + P.e
        P["matched"], h = match_system(P, gt)
        c3 = np.zeros((len(recs), 3, 3))
        np.add.at(c3, (lf[h], lc[h], 0), 1)
        np.add.at(c3, (lf[~h], lc[~h], 2), 1)
        un = P[~P.matched]
        np.add.at(c3, (np.array([fidx[(d, f)] for d, f in zip(un.dataset, un.filename)], dtype=int),
                       np.array([CLS.index(c) for c in un.cls], dtype=int), 1), 1)
        res[key] = c3
    return seed, res


def main():
    a = parse_args()
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()
    out = OUT / "tta_drift_outputs"
    out.mkdir(parents=True, exist_ok=True)
    from aivis.recordings import list_recordings
    recs = sorted(list_recordings(split="validation", sites=a.sites), key=lambda r: (r.dataset, r.filename))
    gt = core.load_labels("validation", a.sites)
    if a.smoke:
        a.boot = 100
        a.seeds = a.seeds[:1]
        labelled = set(gt.filename)
        kept, n = [], {}
        for r in recs:
            if r.filename in labelled and n.get(r.dataset, 0) < 3:
                kept.append(r)
                n[r.dataset] = n.get(r.dataset, 0) + 1
        recs = kept
    gt = gt[gt.filename.isin({r.filename for r in recs})].reset_index(drop=True)
    d = a.drift_hz
    ts_tta = [0.0] + [r3(s) for s in a.shifts]
    nets = {"ref plain": [0.0], "ref TTA": ts_tta, "drift plain": [r3(-d)], "drift TTA": [r3(t - d) for t in ts_tta]}
    all_t = sorted(set(t for v in nets.values() for t in v))
    grids = {f"{s:g}": sorted(set(round(float(t), 4) for t in np.arange(s, 0.981 if s < 0.05 else 0.951, s))) for s in a.thr_steps}
    head = f"{a.thr_steps[0]:g}"
    thrs = sorted(set(t for g in grids.values() for t in g))
    k_b = next(i for i, c in enumerate(CLS) if c.lower().startswith("bmabz"))
    print(f"device {device} | {len(recs)} dev files | seeds {a.seeds} | drift -{d} Hz | TTA shifts on the drifted audio {ts_tta} | "
          f"net shifts of the original audio {all_t} | threshold grids {list(grids)} (headline {head}) | batch size {a.batch_size} | "
          f"workers {a.workers} | prefetch threads {a.prefetch} | amp {a.amp and device == 'cuda'}")
    print("thresholds are tuned LOSO on the unshifted dev sites and applied unchanged to the drifted audio")

    items = []
    for i, r in enumerate(recs):
        for t in all_t:
            miss = [s for s in a.seeds if not pass_path(s, r, t).exists()]
            if miss:
                items.append((i, t, miss))
    items.sort(key=lambda x: (x[1], recs[x[0]].dataset, recs[x[0]].filename))
    n_pass = sum(len(ss) for _, _, ss in items)
    print(f"{len(recs) * len(all_t) * len(a.seeds) - n_pass} passes cached, {n_pass} to run ({len(items)} shifted or plain audio files, all seeds that need a file run on one read)")
    t0 = time.perf_counter()
    if items:
        infer(items, recs, a, device)
    t_inf = time.perf_counter() - t0

    t0 = time.perf_counter()
    jobs = [(seed, ts, r) for seed in a.seeds for ts in nets.values() for r in recs if not comb_path(seed, tg(ts), r).exists()]
    jobs = list({(s, tg(ts), r.dataset, r.filename): (s, ts, r) for s, ts, r in jobs}.values())
    with ThreadPoolExecutor(a.workers) as ex:
        list(tqdm(ex.map(lambda j: save_p(comb_path(j[0], tg(j[1]), j[2]), combine(j[0], j[2], j[1])), jobs),
                  total=len(jobs), desc="combine passes", unit="file"))

    tag = hashlib.md5("|".join([str([(r.dataset, r.filename) for r in recs]), str(thrs), str(nets), str(a.seeds)]).encode()).hexdigest()[:8]
    sweep_files, G = {}, {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        reuse = {}
        if not a.smoke:
            futs = {}
            for seed in a.seeds:
                for cname in ("ref plain", "ref TTA"):
                    if cname == "ref TTA" and ts_tta != [0.0, 0.5, 1.0]:
                        continue
                    ld = legacy_dir(seed, cname, a.sites, thrs)
                    if ld is None:
                        continue
                    files = [(r.filename, str(comb_path(seed, tg(nets[cname]), r))) for r in recs if r.dataset == a.sites[0]]
                    h = hashlib.md5(str(files).encode()).hexdigest()[:8]
                    futs[pool.submit(spot_task, str(ld), a.sites[0], 0, files, thrs, str(out / "spot" / f"{seed}_{cname.replace(' ', '_')}_{h}"))] = (seed, cname, ld)
            for f in tqdm(as_completed(futs), total=len(futs), desc="checking earlier sweeps", unit="check"):
                if f.result():
                    reuse[futs[f][:2]] = futs[f][2]
        print(f"{len(reuse)} of {2 * len(a.seeds)} threshold sweeps reused from tta_bmabz_outputs after a spot check")
        futs = {}
        for seed in a.seeds:
            for cname in ("ref plain", "ref TTA"):
                if (seed, cname) in reuse:
                    sweep_files[(seed, cname)] = [reuse[(seed, cname)] / f"{s}_{CLS[c]}_500.csv" for s in a.sites for c in range(3)]
                    continue
                od = out / f"grid_{tag}" / f"seed{seed}" / cname.replace(" ", "_")
                od.mkdir(parents=True, exist_ok=True)
                for s in a.sites:
                    files = [(r.filename, str(comb_path(seed, tg(nets[cname]), r))) for r in recs if r.dataset == s]
                    for c in range(3):
                        futs[pool.submit(sweep_task, s, c, 500, files, thrs, [0.5], [0.5], str(od))] = (seed, cname)
        for f in tqdm(as_completed(futs), total=len(futs), desc="threshold sweeps", unit="task"):
            sweep_files.setdefault(futs[f], []).append(f.result())
    for k, fl in sweep_files.items():
        G[k] = pd.concat([pd.read_csv(f) for f in fl], ignore_index=True)
    t_prep = time.perf_counter() - t0

    t0 = time.perf_counter()
    fe = core.epochs(pd.Series([r.filename for r in recs]))
    tags = {"np": tg(nets["ref plain"]), "nt": tg(nets["ref TTA"]), "dp": tg(nets["drift plain"]), "dt": tg(nets["drift TTA"])}
    cjobs = []
    for seed in a.seeds:
        thr = {}
        for gname, grid in grids.items():
            thr[(gname, "plain")] = loso_thr(G[(seed, "ref plain")], grid, a.sites)
            thr[(gname, "tta")] = loso_thr(G[(seed, "ref TTA")], grid, a.sites)
        cjobs.append((seed, recs, gt, fe, thr, tags, list(grids)))
    cnt = {}
    with ProcessPoolExecutor(max_workers=min(len(cjobs), a.workers)) as pool:
        for f in tqdm(as_completed([pool.submit(seed_counts, j) for j in cjobs]), total=len(cjobs), desc="events and matching per seed", unit="seed"):
            seed, res = f.result()
            for gname in grids:
                c_np, c_nt, c_dp, c_dt = (res[(gname, c)] for c in COND)

                def hybrid(base, other):
                    h = base.copy()
                    h[:, k_b, :] = other[:, k_b, :]
                    return h

                cnt[(seed, "no drift plain", gname)] = c_np
                cnt[(seed, "no drift BMABZ-only TTA", gname)] = hybrid(c_np, c_nt)
                cnt[(seed, "drift plain", gname)] = c_dp
                cnt[(seed, "drift all-class TTA", gname)] = c_dt
                cnt[(seed, "drift BMABZ-only TTA", gname)] = hybrid(c_dp, c_dt)

    site_of = np.array([r.dataset for r in recs])
    groups = [np.flatnonzero(site_of == s) for s in a.sites]
    rng = np.random.default_rng(a.boot_seed)
    idx = np.stack([np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(a.boot)])
    keys = list(cnt)
    draws = {}
    for k in tqdm(keys, desc="bootstrap", unit="system"):
        draws[k] = np.stack([vec(x) for x in cnt[k][idx].sum(axis=1)])
    point = {k: vec(cnt[k].sum(0)) for k in keys}
    seed_labels = list(a.seeds)
    if len(a.seeds) > 1:
        seed_labels.append("mean")
        for sname in SYSTEMS:
            for gname in grids:
                ks = [(s, sname, gname) for s in a.seeds]
                point[("mean", sname, gname)] = np.mean([point[k] for k in ks], axis=0)
                draws[("mean", sname, gname)] = np.mean([draws[k] for k in ks], axis=0)

    rows = []
    for (seed, sname, gname), pv in point.items():
        for qi, q in enumerate(QN):
            lo, hi = np.nanpercentile(draws[(seed, sname, gname)][:, qi], [2.5, 97.5])
            rows.append({"seed": seed, "grid": gname, "system": sname, "quantity": q, "estimate": pv[qi], "lo": lo, "hi": hi})
    R = pd.DataFrame(rows)
    suf = "" if len(a.seeds) > 1 else f"_seed{a.seeds[0]}"   # one file per seed when seeds run in parallel
    R.to_csv(out / f"tta_drift_scores{suf}.csv", index=False)

    qb = [f"P_{CLS[k_b]}", f"R_{CLS[k_b]}", f"F1_{CLS[k_b]}"]
    qsel = ["macro_B"] + qb
    crow = []
    for seed in seed_labels:
        for gname in grids:
            for cname, sa, sb in CONTRASTS:
                dd = draws[(seed, sa, gname)] - draws[(seed, sb, gname)]
                dp = point[(seed, sa, gname)] - point[(seed, sb, gname)]
                for q in qsel:
                    qi = QN.index(q)
                    lo, hi = np.nanpercentile(dd[:, qi], [2.5, 97.5])
                    crow.append({"seed": seed, "grid": gname, "contrast": cname, "quantity": q, "delta": dp[qi], "lo": lo, "hi": hi})
    C = pd.DataFrame(crow)
    C.to_csv(out / f"tta_drift_contrasts{suf}.csv", index=False)

    def fmt(x, lo, hi, sign=False):
        s = "+" if sign else ""
        return f"{x:{s}.3f} [{lo:{s}.3f}, {hi:{s}.3f}]"

    for gname in grids:
        print(f"\nmacro B and BMABZ precision, recall, F1, dev sites joined, thresholds tuned LOSO on the unshifted dev sites, {gname} grid, 95% CI over files")
        m = R[(R.grid == gname) & (R.quantity.isin(qsel))]
        t = pd.DataFrame([{"seed": str(r.seed), "system": r.system, "q": r.quantity, "v": fmt(r.estimate, r.lo, r.hi)} for r in m.itertuples()])
        t = t.pivot_table(index=["seed", "system"], columns="q", values="v", aggfunc="first")[qsel]
        t = t.reindex(sorted(t.index, key=lambda x: ([str(s) for s in seed_labels].index(x[0]), SYSTEMS.index(x[1]))))
        print(t.to_string())
        print(f"\npaired differences on the {gname} grid")
        c = C[C.grid == gname]
        t = pd.DataFrame([{"seed": str(r.seed), "contrast": r.contrast, "q": r.quantity, "v": fmt(r.delta, r.lo, r.hi, True)} for r in c.itertuples()])
        t = t.pivot_table(index=["seed", "contrast"], columns="q", values="v", aggfunc="first")[qsel]
        order = [x[0] for x in CONTRASTS]
        t = t.reindex(sorted(t.index, key=lambda x: ([str(s) for s in seed_labels].index(x[0]), order.index(x[1]))))
        print(t.to_string())
    t_end = time.perf_counter() - t0
    print(f"\ntimes: inference {t_inf / 60:.1f} min, combine and sweeps {t_prep / 60:.1f} min, events, matching and bootstrap {t_end / 60:.1f} min, total {(time.perf_counter() - t_start) / 60:.1f} min")
    print(f"wrote {out / f'tta_drift_scores{suf}.csv'} and {out / f'tta_drift_contrasts{suf}.csv'}")


if __name__ == "__main__":
    main()
