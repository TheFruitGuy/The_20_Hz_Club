"""Training dynamics from the epoch checkpoints: when does NAVE learn which calls, and when does its pitch
window close? (W16 to W20, ai-interactions/preregistration.md)

    python -m aivis.phase2.epochs runs                                        # runs found, their seeds and best epochs
    python -m aivis.phase2.epochs labels --runs DIR [DIR ...] --device cuda:0  # dev sites, one pass per epoch
    python -m aivis.phase2.epochs probes --runs DIR [DIR ...] --device cuda:0  # probe clips, one pass per epoch
    python -m aivis.phase2.epochs report                                       # tables and the printed summary

Runs are NAVE training folders with nave_epoch_NN.pt: NAVE-SED's trainer keeps every epoch (EMA weights and
the thresholds it tuned at that epoch). Without --runs both steps take
    base   checkpoints/nave_epochs/nave_s<seed>_pcen1_fdy1_k153_*   the five seeds analysed in Phase I
    aug    outputs/phase1/aug_runs/nave_s<seed>_*fshift*           the frequency-shift augmentation of A1 to A4
labels uses the base runs only, probes both. --epochs picks the epochs (default: 1 to 6, 8, 10, 12, 15, 20,
25, 30, 35, 40, or "all"); the epoch of nave_best.pt is always added.

labels  each epoch through the published pipeline on the three dev sites (60 s tiles, 2 s overlap), thresholds
        tuned leave-one-site-out for that epoch and events matched with the official rules, exactly as the
        seed tests of Phase I (aivis.phase1.seeds, seed_agree). One row per label and epoch: hit or not. At the
        epoch of nave_best.pt this reproduces hit_s<seed> of seed_agree_labels; report checks it. The frame
        probabilities (about 0.6 GB per epoch) are deleted after scoring unless --keep-probs.
probes  each epoch on the Phase I probe clips of the base, frequency-shift and level probes (2464 clips, 41 h),
        detection per clip at the thresholds stored in that checkpoint (on the 0.05 grid), with the rules of
        seeds_probes in Phase I.
report  tables in outputs/phase2/tables:
        epochs_scores    run, seed, variant, epoch, dataset, macro_B, macro_A (LOSO thresholds of that epoch)
        epochs_labels    run, seed, epoch, label_id, hit
        epochs_learning  per label and run: learned_at (first sampled epoch from which the label stays hit),
                         hits (number of sampled epochs with a hit), flips, hit at the best epoch, plus class,
                         SNR and n_seeds_hit from Phase I
        epochs_probes    run, seed, variant, epoch, probe, value, cls, call_id, peak, detected
        epochs_window    per run and epoch: BMABZ detection at 0 Hz, and the shift range where detection stays at
                         or above half of it (relative window, linear interpolation), its width and edges
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from . import common
from .common import CLASSES

OUT = common.ROOT / "epochs"
BASE_DIR = paths.ROOT / "checkpoints" / "nave_epochs"
AUG_DIR = paths.OUTPUTS / "phase1" / "aug_runs"
DEFAULT_EPOCHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40]
PROBE_KINDS = ("base", "shift", "level")
VAL = ("casey2017", "kerguelen2014", "kerguelen2015")


def tag(msg):
    common.say("epochs", msg)


# ------------------------------------------------------------------------------ runs and epochs

def epoch_of(p: Path) -> int:
    m = re.search(r"epoch_(\d+)", p.stem)
    return int(m.group(1)) if m else -1


def epoch_files(run: Path) -> dict[int, Path]:
    return {epoch_of(p): p for p in sorted(Path(run).glob("nave_epoch_*.pt"))}


def info(run: Path) -> dict:
    run = Path(run)
    m = re.match(r"nave_s(\d+)_", run.name)
    best = None
    if (run / "nave_best.pt").exists():
        import torch
        best = int(torch.load(run / "nave_best.pt", map_location="cpu", weights_only=False).get("epoch", -1))
    return {"run": run.name, "path": run, "seed": int(m.group(1)) if m else -1,
            "variant": "aug" if "fshift" in run.name else "base", "best_epoch": best,
            "epochs": sorted(epoch_files(run))}


def find_runs(which: str = "both") -> list[Path]:
    """Complete runs (nave_epoch_40.pt present); where a seed was run twice, the newest complete run, as in
    aivis.phase1.ablate."""
    found = []
    if which in ("base", "both") and BASE_DIR.exists():
        found += sorted(BASE_DIR.glob("nave_s*_pcen1_fdy1_k153_*"))
    if which in ("aug", "both") and AUG_DIR.exists():
        found += sorted(AUG_DIR.glob("nave_s*_fshift*"))
    keep = {}
    for r in found:
        if (r / "nave_epoch_40.pt").exists():
            m = re.match(r"nave_s(\d+)_", r.name)
            keep[("aug" if "fshift" in r.name else "base", m.group(1) if m else r.name)] = r
    return sorted(keep.values())


def pick_epochs(run_info: dict, wanted) -> list[int]:
    have = run_info["epochs"]
    if wanted == ["all"]:
        ep = list(have)
    else:
        ep = [int(e) for e in (wanted or DEFAULT_EPOCHS) if int(e) in have]
    if run_info["best_epoch"] in have and run_info["best_epoch"] not in ep:
        ep.append(run_info["best_epoch"])
    return sorted(ep)


def epoch_dir(run_name: str, epoch: int) -> Path:
    return OUT / run_name / f"epoch_{epoch:02d}"


def predict_once(args: list[str], out: Path) -> None:
    from .. import predict
    if (out / "run.json").exists():
        return
    predict.main([*args, "--out", str(out), "--overwrite", "--tag", "epochs"])


# ------------------------------------------------------------------------------ labels

EVENT_COLUMNS = {"dataset": str, "filename": str, "cls": str, "cls_order": int, "thr": float, "start_s": float,
                 "end_s": float, "conf": float, "t0": float, "t1": float}


def site_events(d: Path, site: str) -> pd.DataFrame:
    """Events of one site at every grid threshold; empty (with the columns) when no frame of the site
    reaches the lowest threshold, as with the EMA weights after the first epoch."""
    from ..phase1 import seeds
    try:
        return seeds.grid_events(d / "val" / site / "frame_probs" / site, site)
    except ValueError:
        return pd.DataFrame({k: pd.Series(dtype=t) for k, t in EVENT_COLUMNS.items()})


def score_epoch(d: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """LOSO thresholds, per-label hits and macro scores of one epoch, as aivis.phase1.seeds / seed_agree."""
    from ..phase1 import core, seed_agree, seeds
    gt = core.load_labels("validation")
    evs = {s: site_events(d, s) for s in VAL}
    if not any(len(e) for e in evs.values()):           # nothing above 0.05 anywhere: every label missed
        hits = pd.DataFrame({"label_id": gt.label_id.to_numpy(), "hit": False})
        mac = pd.DataFrame({"dataset": [*VAL, "joined"], "macro_A": 0.0, "macro_B": 0.0})
        return hits, mac, {"loso": None, "insample": None}
    loso, ins = seeds.tune(seeds.sweep(evs, gt))
    ev = pd.concat([seeds.at(evs[s], loso[s]) for s in VAL], ignore_index=True)
    _, hit = seed_agree.match(ev, gt)
    _, mac = core.score(ev, gt)
    hits = hit.rename("hit").rename_axis("label_id").reset_index()
    return hits, mac, {"loso": loso, "insample": ins}


def labels(a) -> None:
    runs = [Path(r) for r in (a.runs or find_runs("base"))]
    for run in runs:
        ri = info(run)
        for ep in pick_epochs(ri, a.epochs):
            d = epoch_dir(ri["run"], ep)
            if (d / "labels.parquet").exists():
                continue
            w = str(epoch_files(run)[ep])
            for site in VAL:
                predict_once(["nave", "--weights", w, "--device", a.device, "--split", "validation", "--sites", site],
                             d / "val" / site)
            hits, mac, thr = score_epoch(d)
            mac.assign(run=ri["run"], seed=ri["seed"], variant=ri["variant"], epoch=ep).to_parquet(d / "scores.parquet")
            common.write_json(d / "thresholds.json", thr)
            hits.assign(run=ri["run"], seed=ri["seed"], epoch=ep).to_parquet(d / "labels.parquet")
            if not a.keep_probs:
                for site in VAL:
                    shutil.rmtree(d / "val" / site / "frame_probs", ignore_errors=True)
            j = mac[mac.dataset == "joined"]
            tag(f"{ri['run']} epoch {ep}: macro B {float(j.macro_B.iloc[0]):.3f}, {int(hits.hit.sum())} labels hit")


# ------------------------------------------------------------------------------ probes

def probe_manifest() -> pd.DataFrame:
    from ..phase1 import probes
    man = pd.read_parquet(probes.PROBE_ROOT / "manifest.parquet")
    return man[(man.dataset == "probe60") & man.probe.isin(PROBE_KINDS)].reset_index(drop=True)


def probe_subset() -> Path:
    """A folder of links to the probe clips the dynamics need, so each epoch runs on 41 h instead of 189 h."""
    from ..phase1 import probes
    sub = OUT / "probe_clips" / "probe60"
    sub.mkdir(parents=True, exist_ok=True)
    for f in probe_manifest().filename.unique():
        link = sub / f
        if not link.exists():
            link.symlink_to((probes.CLIPS / "probe60" / f).resolve())
    return sub


def probe_rows(fp: Path, thr: list[float]) -> list[dict]:
    """Detection of every probe call, as aivis.phase1.seeds.probe_rows (IoU above 0.3 with the call)."""
    from ..phase1 import core
    t = dict(zip(CLASSES, thr))
    rows = []
    for r in probe_manifest().itertuples():
        with np.load(fp / r.filename.replace(".wav", ".npz")) as z:
            sm = core.smooth(z["probs"].astype(np.float32))
        ci = CLASSES.index(r.cls)
        f0 = int(max(0, np.floor(r.call_t0 / core.HOP_S)))
        f1 = int(min(len(sm), np.ceil(r.call_t1 / core.HOP_S)))
        s, e, _ = core.runs_to_events(sm[:, ci], float(core.GRID[np.argmin(np.abs(core.GRID - t[r.cls]))]))
        inter = np.clip(np.minimum(r.call_t1, e) - np.maximum(r.call_t0, s), 0, None)
        iou = inter / ((r.call_t1 - r.call_t0) + (e - s) - inter) if len(s) else np.zeros(0)
        rows.append({"call_id": r.call_id, "cls": r.cls, "probe": r.probe, "value": float(r.value),
                     "peak": float(sm[f0:max(f1, f0 + 1), ci].max()), "detected": bool((iou > 0.3).any())})
    return rows


def probes(a) -> None:
    import torch
    runs = [Path(r) for r in (a.runs or find_runs("both"))]
    clips = probe_subset()
    for run in runs:
        ri = info(run)
        for ep in pick_epochs(ri, a.epochs or ["all"]):
            d = epoch_dir(ri["run"], ep)
            if (d / "probes.parquet").exists():
                continue
            ck = epoch_files(run)[ep]
            thr = torch.load(ck, map_location="cpu", weights_only=False).get("thresholds") or [0.3, 0.3, 0.3]
            predict_once(["nave", "--weights", str(ck), "--device", a.device, "--audio-dir", str(clips),
                          "--dataset", "probe60"], d / "probe")
            rows = probe_rows(d / "probe" / "frame_probs" / "probe60", [float(x) for x in thr])
            pd.DataFrame(rows).assign(run=ri["run"], seed=ri["seed"], variant=ri["variant"], epoch=ep,
                                      thr_bmabz=float(thr[0]), thr_d=float(thr[1]),
                                      thr_bp=float(thr[2])).to_parquet(d / "probes.parquet")
            if not a.keep_probs:
                shutil.rmtree(d / "probe" / "frame_probs", ignore_errors=True)
            tag(f"{ri['run']} epoch {ep}: probes done")


# ------------------------------------------------------------------------------ report

def learned(hit: np.ndarray, ep: np.ndarray) -> float:
    """First epoch from which every later sampled epoch is a hit (NaN if the last one is a miss)."""
    stays = np.logical_and.accumulate(hit[::-1])[::-1]
    first = np.flatnonzero(stays)
    return float(ep[first[0]]) if len(first) else np.nan


def learning(lab: pd.DataFrame, best: dict[str, int]) -> pd.DataFrame:
    """Per label and run. learned_at: up to the best epoch (the model Phase I analysed); learned_at_all: over all
    sampled epochs, so a label first kept after the best epoch shows up there. Also the number of sampled
    epochs with a hit, how often the outcome flips, and the hit at the best epoch."""
    rows = []
    for (run, lid), g in lab.sort_values("epoch").groupby(["run", "label_id"], sort=False):
        hit = g.hit.to_numpy(bool)
        ep = g.epoch.to_numpy()
        b = best.get(run)
        upto = ep <= b if b is not None else np.ones(len(ep), bool)
        rows.append({"run": run, "seed": int(g.seed.iloc[0]), "label_id": lid,
                     "learned_at": learned(hit[upto], ep[upto]) if upto.any() else np.nan,
                     "learned_at_all": learned(hit, ep),
                     "hits": int(hit.sum()), "hits_upto_best": int(hit[upto].sum()),
                     "flips": int(np.abs(np.diff(hit.astype(int))).sum()),
                     "hit_best": bool(hit[ep == b][0]) if b in set(ep) else np.nan})
    return pd.DataFrame(rows)


def window(det: pd.Series, frac: float = 0.5) -> dict:
    """Shift range (Hz) around 0 where detection stays at or above frac x detection at 0 Hz, interpolated."""
    det = det.sort_index()
    x, y = det.index.to_numpy(float), det.to_numpy(float)
    if 0.0 not in x or y[x == 0.0][0] <= 0:
        return {"det0": float(y[x == 0.0][0]) if 0.0 in x else np.nan, "lo": np.nan, "hi": np.nan, "width": np.nan}
    i0 = int(np.flatnonzero(x == 0.0)[0])
    level = frac * y[i0]

    def edge(step):
        i = i0
        while 0 <= i + step < len(x) and y[i + step] >= level:
            i += step
        j = i + step
        if not 0 <= j < len(x):
            return float(x[i])                     # still above at the end of the probed range
        return float(x[i] + (y[i] - level) * (x[j] - x[i]) / (y[i] - y[j]))

    lo, hi = edge(-1), edge(1)
    return {"det0": float(y[i0]), "lo": lo, "hi": hi, "width": hi - lo}


def collect(name: str) -> pd.DataFrame:
    parts = [pd.read_parquet(f) for f in sorted(OUT.glob(f"*/epoch_*/{name}.parquet"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def report(a) -> None:
    runs = {r.name: info(r) for r in find_runs("both")}
    best = {k: v["best_epoch"] for k, v in runs.items()}
    sc, lab, pr = collect("scores"), collect("labels"), collect("probes")

    if len(sc):
        common.save_table(sc, "epochs_scores")
        j = sc[sc.dataset == "joined"].pivot_table(index="epoch", columns="seed", values="macro_B")
        tag("LOSO macro B (dev joined) per epoch and seed:\n" + j.round(3).to_string())

    if len(lab):
        common.save_table(lab, "epochs_labels")
        L = learning(lab, best)
        p1 = common.P1_TABLES / "seed_agree_labels.parquet"
        if p1.exists():
            s = pd.read_parquet(p1)
            L = L.merge(s[["label_id", "n_seeds_hit", "dataset", "cls", "fine", "snr_db"]], on="label_id", how="left")
            # check: the best epoch through this pipeline must reproduce Phase I (same weights, same steps)
            ref_all = s.set_index("label_id")
            for run, g in L.groupby("run"):
                col = f"hit_s{int(g.seed.iloc[0])}"
                if col in ref_all and g.hit_best.notna().all():
                    mine = g.set_index("label_id").hit_best.astype(bool)
                    ref = ref_all[col].astype(bool).reindex(mine.index)
                    tag(f"check {run}: hit at the best epoch {best.get(run)} equals Phase I {col} "
                        f"for {(mine == ref).mean():.1%} of labels")
        common.save_table(L, "epochs_learning")
        if "n_seeds_hit" in L:
            L["group"] = np.select([L.n_seeds_hit == 5, L.n_seeds_hit == 0], ["found by all 5", "missed by all 5"],
                                   "found by 1 to 4")
            tag("median epoch from which a label stays hit, by Phase I group and class:\n"
                + L.pivot_table(index="group", columns="cls", values="learned_at", aggfunc="median").to_string())
            m = L[L.n_seeds_hit == 0]
            tag(f"labels missed by all 5 seeds, per (label, seed): hit in at least two sampled epochs up to the best "
                f"epoch {(m.hits_upto_best >= 2).mean():.1%}; kept from some epoch after the best epoch on "
                f"{m.learned_at_all.notna().mean():.1%}")
        piv = L.pivot_table(index="label_id", columns="seed", values="learned_at", dropna=False)
        if piv.shape[1] < 2:
            tag("one seed so far: no correlation between seeds yet")
            return report_probes(pr, best)
        last = float(lab.epoch.max()) + 5
        r_all = piv.fillna(last).corr(method="spearman")
        r_both = piv.dropna().corr(method="spearman")
        off = ~np.eye(len(r_all), dtype=bool)
        tag("Spearman correlation of the learning epoch between seeds\n"
            f"  all labels (never learned = last epoch + 5): median over pairs {np.median(r_all.to_numpy()[off]):.2f}\n"
            + r_all.round(2).to_string()
            + f"\n  labels every seed learns ({len(piv.dropna())}): median over pairs {np.median(r_both.to_numpy()[off]):.2f}\n"
            + r_both.round(2).to_string())
    report_probes(pr, best)


def report_probes(pr: pd.DataFrame, best: dict) -> None:
    if len(pr):
        common.save_table(pr, "epochs_probes")
        rows = []
        for (run, ep), g in pr.groupby(["run", "epoch"]):
            sh = pd.concat([g[(g.probe == "shift") & (g.cls == "bmabz")],
                            g[(g.probe == "base") & (g.cls == "bmabz")].assign(value=0.0)])
            w = window(sh.groupby("value").detected.mean())
            base = g[g.probe == "base"].detected.mean()
            loud = g[(g.probe == "level") & (g.value == 20.0)].detected.mean()
            rows.append({"run": run, "seed": int(g.seed.iloc[0]), "variant": g.variant.iloc[0], "epoch": int(ep),
                         **w, "base_all": base, "level20_all": loud, "best": best.get(run) == ep})
        W = pd.DataFrame(rows)
        common.save_table(W, "epochs_window")
        tag("BMABZ relative pitch window width (Hz) per epoch, mean over seeds:\n"
            + W.pivot_table(index="epoch", columns="variant", values="width", aggfunc="mean").round(2).to_string())
        tag("detection at +20 dB against 0 dB (all classes), mean over seeds:\n"
            + W.pivot_table(index="epoch", columns="variant", values=["base_all", "level20_all"], aggfunc="mean").round(2).to_string())


# ------------------------------------------------------------------------------ main

def list_runs(a) -> None:
    for r in (a.runs or find_runs("both")):
        ri = info(Path(r))
        tag(f"{ri['run']}: seed {ri['seed']}, {ri['variant']}, {len(ri['epochs'])} epochs, best epoch {ri['best_epoch']}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["runs", "labels", "probes", "report"])
    p.add_argument("--runs", nargs="+", help="run folders (default: all base runs, and the aug runs for probes)")
    p.add_argument("--epochs", nargs="+", help="epochs to use, or 'all'")
    p.add_argument("--device", default="auto")
    p.add_argument("--keep-probs", action="store_true", help="keep the frame probabilities of every epoch")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    {"runs": list_runs, "labels": labels, "probes": probes, "report": report}[a.step](a)


if __name__ == "__main__":
    main()
