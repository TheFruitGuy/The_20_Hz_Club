import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from tqdm import tqdm

try:
    import tomllib
except ModuleNotFoundError:
    import tomli
    sys.modules["tomllib"] = tomli

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "aivis-whale-detectors"))

from aivis.phase1 import core
from decode_sweep import CLS, sweep_task
from seed_agreement import seed_path
from threshold_transfer import NB, RULES, run_rules


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", nargs="+", default=["casey2017", "kerguelen2014", "kerguelen2015"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 42, 666, 1337])
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def f1v(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0


def macro_b(cnt):
    p = np.mean([cnt[c][0] / max(cnt[c][0] + cnt[c][1], 1) for c in CLS])
    r = np.mean([cnt[c][0] / max(cnt[c][0] + cnt[c][2], 1) for c in CLS])
    return 2 * p * r / (p + r) if p + r else 0.0


def main():
    a = parse_args()
    out = HERE / "threshold_seed_outputs"
    out.mkdir(exist_ok=True)
    from aivis.recordings import list_recordings
    recs = sorted(list_recordings(split="validation", sites=a.sites), key=lambda r: (r.dataset, r.filename))
    if a.smoke:
        a.seeds = a.seeds[:2]
        labelled = set(core.load_labels("validation", a.sites).filename)
        kept, n = [], {}
        for r in recs:
            if r.filename in labelled and n.get(r.dataset, 0) < 3:
                kept.append(r)
                n[r.dataset] = n.get(r.dataset, 0) + 1
        recs = kept
    hours = {s: sum(r.duration_s for r in recs if r.dataset == s) / 3600 for s in a.sites}
    thrs = sorted(set(round(float(t), 4) for t in np.arange(a.thr_step, 0.981, a.thr_step)))
    k_b = next(i for i, c in enumerate(CLS) if c.lower().startswith("bmabz"))
    print(f"{len(recs)} dev files | seeds {a.seeds} | sites {a.sites} | {len(thrs)} thresholds | default decoder (500 ms median, 0.5 s merge, 0.5 s min) | workers {a.workers}")
    H, tasks = {}, []
    for seed in a.seeds:
        probs = {(r.dataset, r.filename): seed_path(seed, r) for r in recs}
        H[seed] = {(s, c): np.zeros(NB) for s in a.sites for c in CLS}
        for r in tqdm(recs, desc=f"seed {seed} probability histograms", unit="file"):
            with np.load(probs[(r.dataset, r.filename)]) as z:
                p = z["p"].astype(np.float32)
            for ci, c in enumerate(CLS):
                h, _ = np.histogram(median_filter(p[:, ci], size=25), bins=NB, range=(0, 1))
                H[seed][(r.dataset, c)] += h
        tag = hashlib.md5("|".join([str(sorted(map(str, probs.values()))), str(thrs)]).encode()).hexdigest()[:8]
        od = out / f"seed{seed}_{tag}"
        od.mkdir(exist_ok=True)
        tasks += [(seed, (s, c, 500, [(r.filename, str(probs[(r.dataset, r.filename)])) for r in recs if r.dataset == s],
                          thrs, [0.5], [0.5], str(od))) for s in a.sites for c in range(3)]
    parts = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(sweep_task, *t): seed for seed, t in tasks}
        for f in tqdm(as_completed(futs), total=len(futs), desc="threshold sweeps", unit="task"):
            parts.setdefault(futs[f], []).append(f.result())

    folds, macro_rows, f1_rows = [], [], []
    for seed in a.seeds:
        G = pd.concat([pd.read_csv(f) for f in parts[seed]], ignore_index=True)
        L = run_rules(G, H[seed], hours, [0.5, 0.5, 0.5], a.sites)
        L = L[L.rule != RULES[4]].copy()
        L["seed"] = seed
        folds.append(L)
        P = L.groupby(["cls", "rule"])[["tp", "fp", "fn"]].sum()

        def cnt(rule_of):
            return {c: tuple(P.loc[(c, rule_of[c])][["tp", "fp", "fn"]].astype(float)) for c in CLS}

        base = {c: RULES[1] for c in CLS}
        rate = {**base, CLS[k_b]: RULES[2]}
        frac = {**base, CLS[k_b]: RULES[3]}
        orac = {**base, CLS[k_b]: RULES[0]}
        macro_rows.append({"seed": seed, "labelled LOSO (baseline)": macro_b(cnt(base)),
                           "BMABZ detection-rate rule": macro_b(cnt(rate)),
                           "BMABZ frame-fraction rule": macro_b(cnt(frac)),
                           "BMABZ oracle (ceiling)": macro_b(cnt(orac))})
        f1_rows.append({"seed": seed, **{k: f1v(*P.loc[(CLS[k_b], k)][["tp", "fp", "fn"]].astype(float)) for k in RULES[:4]}})
    M = pd.DataFrame(macro_rows).set_index("seed")
    for k in ["BMABZ detection-rate rule", "BMABZ frame-fraction rule", "BMABZ oracle (ceiling)"]:
        M["d " + k] = M[k] - M["labelled LOSO (baseline)"]
    M.to_csv(out / "threshold_seed_macro.csv")
    S = pd.concat([M, pd.DataFrame({"mean": M.mean(), "sd": M.std()}).T])
    print("\nmacro B with D and BP on labelled leave-one-site-out thresholds and BMABZ on the rule in the column (held-out sites pooled)")
    print("the baseline column should equal the LOSO macro B of seed_agreement.py: 0.493 0.497 0.503 0.529 0.482 for seeds 0 1 42 666 1337")
    print(S.round(3).to_string())
    for k in ["BMABZ detection-rate rule", "BMABZ frame-fraction rule"]:
        print(f"seeds where '{k}' beats the baseline: {int((M['d ' + k] > 0).sum())} of {len(M)}")

    F = pd.DataFrame(f1_rows).set_index("seed")
    F.to_csv(out / "threshold_seed_bmabz_f1.csv")
    print("\nBMABZ pooled F1 over the held-out sites, by threshold rule")
    print(pd.concat([F, pd.DataFrame({"mean": F.mean(), "sd": F.std()}).T]).round(3).to_string())

    Lall = pd.concat(folds, ignore_index=True)
    Lall.to_csv(out / "threshold_seed_folds.csv", index=False)
    Lb = Lall[Lall.cls == CLS[k_b]]
    pv = Lb.pivot_table(index=["seed", "heldout"], columns="rule", values="f1")[RULES[:4]]
    print("\nBMABZ F1 per held-out site, mean over seeds")
    print(pv.groupby(level="heldout").mean().round(3).to_string())
    print("\nseeds (of %d) where the detection-rate rule beats the labelled rule, per held-out site" % len(a.seeds))
    print((pv[RULES[2]] > pv[RULES[1]]).groupby(level="heldout").sum().to_string())
    th = Lb.pivot_table(index="heldout", columns="rule", values="thr", aggfunc="mean")[RULES[:4]]
    print("\nBMABZ thresholds chosen, mean over seeds")
    print(th.round(3).to_string())
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
