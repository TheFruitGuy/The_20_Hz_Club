import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, sosfiltfilt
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
from shift_max_dev import QN, comb_path, loso_thr, pass_path, r3, vec
from drift_recovery import legacy_dir, stitch, tg

SH = [0.5, 1.0]
LABEL = {"none": "raw", "mean": "mean removed", "hp2": "2 Hz high-pass"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--sites", nargs="+", default=["casey2017", "kerguelen2014", "kerguelen2015"])
    p.add_argument("--drifts", nargs="+", type=float, default=[0.75, 0.5])
    p.add_argument("--dc-drift", type=float, default=0.5)
    p.add_argument("--pre", nargs="+", default=["mean", "hp2"], choices=["mean", "hp2"])
    p.add_argument("--chain-pre", default="none", choices=["none", "mean", "hp2"])
    p.add_argument("--thr-steps", nargs="+", type=float, default=[0.05, 0.02])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) // 2)))
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default=None)
    return p.parse_args()


def make_audio(rec, pre, chain):
    x, sr = sf.read(str(rec.path), dtype="float64", always_2d=True)
    x = x[:, 0]
    if pre == "mean":
        x = x - x.mean()
    elif pre == "hp2":
        x = sosfiltfilt(butter(4, 2.0, "highpass", fs=sr, output="sos"), x)
    for t in chain:
        x = np.real(hilbert(x) * np.exp(2j * np.pi * t * np.arange(len(x)) / sr))
    return x.astype(np.float32), sr


def vpath(seed, rec, pre, chain):
    if pre == "none" and len(chain) == 1:
        return pass_path(seed, rec, r3(chain[0])), False
    key = pre + "".join(f"_{r3(t):+.3f}" for t in chain)
    return OUT / "tta_drift_checks_outputs" / "cache" / f"seed{seed}" / key / rec.dataset / f"{Path(rec.filename).stem}.npz", True


def infer(items, a, device):
    import torch
    from aivis import frames
    from aivis.models import nave as nave_model
    torch.backends.cudnn.benchmark = True
    net, spec, _ = nave_model.load(paths.ROOT / "checkpoints" / "nave_seeds" / f"nave_k153_seed{a.seed}.pt", device)
    hop = frames.HOP

    def run(it):
        rec, pre, chain, out = it
        audio, sr = make_audio(rec, pre, chain)
        by_len = {}
        for s0, e0 in frames.tiles(len(audio), sr, 60.0, 2.0, False):
            by_len.setdefault(e0 - s0, []).append((s0, e0))
        outs = []
        with torch.inference_mode():
            for group in by_len.values():
                for k in range(0, len(group), a.batch_size):
                    chunk = group[k:k + a.batch_size]
                    x = torch.from_numpy(np.stack([audio[s0:e0] for s0, e0 in chunk])).to(device)
                    pr = torch.sigmoid(net(spec(x)).float()).cpu().numpy()
                    for (s0, e0), pj in zip(chunk, pr):
                        outs.append((s0, pj[:min((e0 - s0) // hop, pj.shape[0])]))
        save_p(out, stitch(outs, hop))

    with ThreadPoolExecutor(a.threads) as ex:
        for _ in tqdm(ex.map(run, items), total=len(items), desc="inference", unit="pass"):
            pass
    del net
    if device == "cuda":
        torch.cuda.empty_cache()


def count_task(job):
    name, plist, thr, recs, gt, fe, gnames = job
    fidx = {(r.dataset, r.filename): i for i, r in enumerate(recs)}
    lf = np.array([fidx[(d, f)] for d, f in zip(gt.dataset, gt.filename)])
    lc = np.array([CLS.index(c) for c in gt.cls])
    acc = {g: {k: [] for k in ("dataset", "filename", "cls", "s", "e", "fe")} for g in gnames}
    for i, r in enumerate(recs):
        ps = [load_p(f) for f in plist[i]]
        p = ps[0] if len(ps) == 1 else np.max(ps, axis=0)
        sm = [median_filter(p[:, ci], size=25) for ci in range(len(CLS))]
        for g in gnames:
            cols = acc[g]
            for ci, c in enumerate(CLS):
                st, en = events(sm[ci], np.float64(thr[g][(c, r.dataset)]))
                n = len(st)
                if n:
                    cols["dataset"] += [r.dataset] * n
                    cols["filename"] += [r.filename] * n
                    cols["cls"] += [c] * n
                    cols["s"] += list(st)
                    cols["e"] += list(en)
                    cols["fe"] += [fe[i]] * n
    res = {}
    for g, cols in acc.items():
        P = pd.DataFrame(cols)
        P["t0"], P["t1"] = P.fe + P.s, P.fe + P.e
        P["matched"], h = match_system(P, gt)
        c3 = np.zeros((len(recs), 3, 3))
        np.add.at(c3, (lf[h], lc[h], 0), 1)
        np.add.at(c3, (lf[~h], lc[~h], 2), 1)
        un = P[~P.matched]
        np.add.at(c3, (np.array([fidx[(d, f)] for d, f in zip(un.dataset, un.filename)], dtype=int),
                       np.array([CLS.index(c) for c in un.cls], dtype=int), 1), 1)
        res[g] = c3
    return name, res


def fmt(x, lo, hi, sign=False):
    s = "+" if sign else ""
    return f"{x:{s}.3f} [{lo:{s}.3f}, {hi:{s}.3f}]"


def main():
    a = parse_args()
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()
    out = OUT / "tta_drift_checks_outputs"
    out.mkdir(parents=True, exist_ok=True)
    from aivis.recordings import list_recordings
    recs = sorted(list_recordings(split="validation", sites=a.sites), key=lambda r: (r.dataset, r.filename))
    gt = core.load_labels("validation", a.sites)
    if a.smoke:
        a.boot = 100
        labelled = set(gt.filename)
        kept, n = [], {}
        for r in recs:
            if r.filename in labelled and n.get(r.dataset, 0) < 2:
                kept.append(r)
                n[r.dataset] = n.get(r.dataset, 0) + 1
        recs = kept
    gt = gt[gt.filename.isin({r.filename for r in recs})].reset_index(drop=True)
    cp = a.chain_pre
    suf = "" if cp == "none" else f" [{LABEL[cp]}]"
    dc = r3(-a.dc_drift)
    grids = {f"{s:g}": sorted(set(round(float(t), 4) for t in np.arange(s, 0.981 if s < 0.05 else 0.951, s))) for s in a.thr_steps}
    thrs = sorted(set(t for g in grids.values() for t in g))
    k_b = next(i for i, c in enumerate(CLS) if c.lower().startswith("bmabz"))
    print(f"device {device} | seed {a.seed} | {len(recs)} dev files | drifts {a.drifts} Hz with TTA shifts {SH} applied on the drifted audio (preprocessing {LABEL[cp]}) | "
          f"DC test at {a.dc_drift} Hz with {[LABEL[p] for p in a.pre]} | threshold grids {list(grids)} | batch size {a.batch_size} | "
          f"inference threads {a.threads} | workers {a.workers}")
    print("thresholds are tuned LOSO on the unshifted dev sites and applied unchanged; shifts are chained on the audio in float64")

    need = {("none", (dc,))}
    for p in a.pre:
        need.add((p, (dc,)))
    for d in a.drifts:
        need.add((cp, (r3(-d),)))
        for s in SH:
            need.add((cp, (r3(-d), s)))
    items, total = [], 0
    for pre, chain in sorted(need):
        for r in recs:
            q, owned = vpath(a.seed, r, pre, chain)
            total += 1
            if not q.exists() or (a.fresh and owned):
                items.append((r, pre, chain, q))
    print(f"{total - len(items)} passes cached, {len(items)} to run")
    t0 = time.perf_counter()
    if items:
        infer(items, a, device)
    t_inf = time.perf_counter() - t0

    t0 = time.perf_counter()
    tag = hashlib.md5(str(([(r.dataset, r.filename) for r in recs], thrs)).encode()).hexdigest()[:8]
    G = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for cname, ctag in (("ref plain", "none"), ("ref TTA", tg([0.0] + SH))):
            ld = None if a.smoke else legacy_dir(a.seed, cname, a.sites, thrs)
            if ld is not None:
                fl = [ld / f"{s}_{CLS[c]}_500.csv" for s in a.sites for c in range(3)]
            else:
                od = out / f"grid_{tag}" / f"seed{a.seed}" / cname.replace(" ", "_")
                od.mkdir(parents=True, exist_ok=True)
                futs = [pool.submit(sweep_task, s, c, 500, [(r.filename, str(comb_path(a.seed, ctag, r))) for r in recs if r.dataset == s],
                                    thrs, [0.5], [0.5], str(od)) for s in a.sites for c in range(3)]
                fl = [f.result() for f in tqdm(as_completed(futs), total=len(futs), desc=f"threshold sweeps {cname}", unit="task")]
            G[cname] = pd.concat([pd.read_csv(f) for f in fl], ignore_index=True)
    print(f"threshold sweeps: {'reused from tta_bmabz_outputs' if ld is not None else 'computed'} (last reference)")

    thr = {"plain": {g: loso_thr(G["ref plain"], grid, a.sites) for g, grid in grids.items()},
           "tta": {g: loso_thr(G["ref TTA"], grid, a.sites) for g, grid in grids.items()}}

    def vp(pre, chain):
        return [str(vpath(a.seed, r, pre, chain)[0]) for r in recs]

    def cols(*vs):
        return [list(z) for z in zip(*vs)]

    specs = {"np": ("plain", cols([str(comb_path(a.seed, "none", r)) for r in recs])),
             "dp_raw": ("plain", cols(vp("none", (dc,))))}
    for p in a.pre:
        specs[f"dp_{p}"] = ("plain", cols(vp(p, (dc,))))
    for d in a.drifts:
        c1 = (r3(-d),)
        specs[f"dp_{d:g}"] = ("plain", cols(vp(cp, c1)))
        specs[f"dt_{d:g}"] = ("tta", cols(vp(cp, c1), vp(cp, (c1[0], 0.5)), vp(cp, (c1[0], 1.0))))
    clean_tag = tg([r3(t - 0.5) for t in [0.0] + SH])
    has_clean = cp == "none" and any(abs(d - 0.5) < 1e-9 for d in a.drifts) and all(comb_path(a.seed, clean_tag, r).exists() for r in recs)
    if has_clean:
        specs["clean_0.5"] = ("tta", cols([str(comb_path(a.seed, clean_tag, r)) for r in recs]))
    fe = core.epochs(pd.Series([r.filename for r in recs]))
    gnames = list(grids)
    cnt = {}
    jobs = [(n, pl, thr[w], recs, gt, fe, gnames) for n, (w, pl) in specs.items()]
    with ProcessPoolExecutor(max_workers=min(len(jobs), a.workers)) as pool:
        for f in tqdm(as_completed([pool.submit(count_task, j) for j in jobs]), total=len(jobs), desc="events and matching", unit="condition"):
            n, res = f.result()
            cnt[n] = res

    def hybrid(base, other):
        h = base.copy()
        h[:, k_b, :] = other[:, k_b, :]
        return h

    S, contrasts = {}, []
    for g in gnames:
        S[("no drift plain", g)] = cnt["np"][g]
        S[(f"drift {a.dc_drift:g} Hz plain, raw", g)] = cnt["dp_raw"][g]
        for p in a.pre:
            S[(f"drift {a.dc_drift:g} Hz plain, {LABEL[p]}", g)] = cnt[f"dp_{p}"][g]
        for d in a.drifts:
            S[(f"drift {d:g} Hz plain{suf}", g)] = cnt[f"dp_{d:g}"][g]
            S[(f"drift {d:g} Hz all-class TTA on drifted audio{suf}", g)] = cnt[f"dt_{d:g}"][g]
            S[(f"drift {d:g} Hz BMABZ-only TTA on drifted audio{suf}", g)] = hybrid(cnt[f"dp_{d:g}"][g], cnt[f"dt_{d:g}"][g])
            if abs(d - 0.5) < 1e-9 and has_clean:
                S[("drift 0.5 Hz BMABZ-only TTA, earlier test (clean copy in set)", g)] = hybrid(cnt["dp_0.5"][g], cnt["clean_0.5"][g])
    for p in a.pre:
        contrasts.append((f"{LABEL[p]} vs raw, drifted {a.dc_drift:g} Hz plain", f"drift {a.dc_drift:g} Hz plain, {LABEL[p]}", f"drift {a.dc_drift:g} Hz plain, raw"))
        contrasts.append((f"gap to no drift after {LABEL[p]}", f"drift {a.dc_drift:g} Hz plain, {LABEL[p]}", "no drift plain"))
    for d in a.drifts:
        contrasts.append((f"{d:g} Hz: cost of drift (plain)", f"drift {d:g} Hz plain{suf}", "no drift plain"))
        contrasts.append((f"{d:g} Hz: recovery (BMABZ-only TTA on drifted audio vs plain)", f"drift {d:g} Hz BMABZ-only TTA on drifted audio{suf}", f"drift {d:g} Hz plain{suf}"))
        contrasts.append((f"{d:g} Hz: remaining gap to no drift plain", f"drift {d:g} Hz BMABZ-only TTA on drifted audio{suf}", "no drift plain"))
        if abs(d - 0.5) < 1e-9 and has_clean:
            contrasts.append(("0.5 Hz: earlier test (clean copy in set) minus TTA on drifted audio", "drift 0.5 Hz BMABZ-only TTA, earlier test (clean copy in set)", f"drift 0.5 Hz BMABZ-only TTA on drifted audio{suf}"))

    site_of = np.array([r.dataset for r in recs])
    groups = [np.flatnonzero(site_of == s) for s in a.sites]
    rng = np.random.default_rng(a.boot_seed)
    idx = np.stack([np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(a.boot)])
    draws, point = {}, {}
    for k, c3 in tqdm(S.items(), desc="bootstrap", unit="system"):
        draws[k] = np.stack([vec(x) for x in c3[idx].sum(axis=1)])
        point[k] = vec(c3.sum(0))

    names = list(dict.fromkeys(k[0] for k in S))
    rows = [{"grid": g, "system": n, "quantity": q, "estimate": point[(n, g)][qi],
             "lo": np.nanpercentile(draws[(n, g)][:, qi], 2.5), "hi": np.nanpercentile(draws[(n, g)][:, qi], 97.5)}
            for g in gnames for n in names for qi, q in enumerate(QN)]
    R = pd.DataFrame(rows)
    R.to_csv(out / f"tta_drift_checks_scores_seed{a.seed}.csv", index=False)
    crow = []
    for g in gnames:
        for cn, na, nb in contrasts:
            dd = draws[(na, g)] - draws[(nb, g)]
            dp = point[(na, g)] - point[(nb, g)]
            for qi, q in enumerate(QN):
                crow.append({"grid": g, "contrast": cn, "quantity": q, "delta": dp[qi],
                             "lo": np.nanpercentile(dd[:, qi], 2.5), "hi": np.nanpercentile(dd[:, qi], 97.5)})
    C = pd.DataFrame(crow)
    C.to_csv(out / f"tta_drift_checks_contrasts_seed{a.seed}.csv", index=False)

    bm = CLS[k_b]
    qg = [["macro_B"] + [f"{m}_{bm}" for m in ("P", "R", "F1")]]
    for c in CLS:
        if c != bm:
            qg.append([f"{m}_{c}" for m in ("P", "R", "F1")])
    for g in gnames:
        for qs in qg:
            print(f"\nscores, dev sites joined, seed {a.seed}, 95% CI over files, threshold step {g}")
            m = R[(R.grid == g) & (R.quantity.isin(qs))]
            t = pd.DataFrame([{"name": r.system, "q": r.quantity, "v": fmt(r.estimate, r.lo, r.hi)} for r in m.itertuples()])
            print(t.pivot_table(index="name", columns="q", values="v", aggfunc="first").reindex(names)[qs].to_string())
        for qs in qg:
            print(f"\npaired differences, seed {a.seed}, threshold step {g}")
            c = C[(C.grid == g) & (C.quantity.isin(qs))]
            t = pd.DataFrame([{"name": r.contrast, "q": r.quantity, "v": fmt(r.delta, r.lo, r.hi, True)} for r in c.itertuples()])
            print(t.pivot_table(index="name", columns="q", values="v", aggfunc="first").reindex([x[0] for x in contrasts])[qs].to_string())
    print(f"\ntimes: inference {t_inf / 60:.1f} min, sweeps {(time.perf_counter() - t0) / 60:.1f} min incl. counting, total {(time.perf_counter() - t_start) / 60:.1f} min")
    print(f"wrote {out / f'tta_drift_checks_scores_seed{a.seed}.csv'} and {out / f'tta_drift_checks_contrasts_seed{a.seed}.csv'}")


if __name__ == "__main__":
    main()
