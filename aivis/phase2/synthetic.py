"""A small synthetic data tree for checking the Phase II code without the real data (test mode).

    python -m aivis.phase2.synthetic --root /tmp/p2test

Writes data/ (one 240 s file per site of all 15 sites, noise with synthetic Z-calls, downsweeps and
20 Hz pulses, and label csv files for the train and validation sites) and outputs/phase1/tables/ with
the Phase I tables that Phase II reads, filled with random but consistent outcomes. Nothing in it
means anything; it only exercises the code paths. Use it through `python -m aivis.phase2.run_all --test`,
which points AIVIS_DATA and AIVIS_OUTPUTS at the tree before anything is imported.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SR = 250
FILE_S = 240
CLASS_OF = {"bmz": "bmabz", "bma": "bmabz", "bmd": "d", "bpd": "d", "bp20": "bp", "bp20plus": "bp"}
MODELS = ("yolo", "whalevad", "nave")


def sites() -> dict:
    import tomllib
    root = Path(__file__).resolve().parents[2]
    return tomllib.loads((root / "config" / "external.toml").read_text())["sites"]


def call(kind: str, rng) -> tuple[np.ndarray, float, float]:
    if kind in ("bmz", "bma"):
        d = rng.uniform(8, 14)
        t = np.arange(int(d * SR)) / SR
        f = 27.5 - 1.5 * (t / d) if kind == "bmz" else np.full_like(t, 27.0)
        x = np.sin(2 * np.pi * np.cumsum(f) / SR)
        return x * np.hanning(len(x)), 24.0, 30.0
    if kind in ("bmd", "bpd"):
        d = rng.uniform(1.5, 3)
        t = np.arange(int(d * SR)) / SR
        f = 80 - 40 * t / d
        x = np.sin(2 * np.pi * np.cumsum(f) / SR)
        return x * np.hanning(len(x)), 38.0, 82.0
    d = rng.uniform(0.8, 1.2)
    t = np.arange(int(d * SR)) / SR
    f = 22 - 6 * t / d
    x = np.sin(2 * np.pi * np.cumsum(f) / SR)
    return x * np.hanning(len(x)), 14.0, 24.0


def make(root: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    S = sites()
    data = root / "data"
    rows_lab = []
    stats = []
    t_base = datetime(2015, 1, 1, tzinfo=timezone.utc)
    for split, names in S.items():
        for si, site in enumerate(names):
            if split == "evaluation":
                folder = data / "eval" / "audio" / site
            else:
                folder = data / "dev" / split / "audio" / site
            folder.mkdir(parents=True, exist_ok=True)
            for k in range(2):
                start = t_base + timedelta(days=si * 10 + k, hours=3 * k)
                fn = start.strftime("%Y-%m-%dT%H-%M-%S") + "_000.wav"
                x = 0.02 * rng.standard_normal(FILE_S * SR)
                if site.startswith("ddu"):
                    x += 0.03 * rng.standard_normal(FILE_S * SR)
                t = 45.0
                while t < FILE_S - 25:
                    kind = rng.choice(list(CLASS_OF))
                    c, lo, hi = call(kind, rng)
                    s = int(t * SR)
                    x[s:s + len(c)] += rng.uniform(0.02, 0.1) * c
                    d = len(c) / SR
                    if split != "evaluation":
                        rows_lab.append({"dataset": site, "filename": fn, "annotation": kind, "annotator": "syn",
                                         "low_frequency": lo, "high_frequency": hi,
                                         "start_datetime": (start + timedelta(seconds=t)).isoformat(),
                                         "end_datetime": (start + timedelta(seconds=t + d)).isoformat(),
                                         "split": split})
                    t += d + rng.uniform(4, 20)
                if k == 0:     # a loud burst for the transient category
                    b = int(100 * SR)
                    x[b:b + SR // 2] += 0.5 * rng.standard_normal(SR // 2)
                sf.write(str(folder / fn), x.astype(np.float32), SR, subtype="FLOAT")
                stats.append({"dataset": site, "split": split, "filename": fn, "duration_s": float(FILE_S)})
    lab = pd.DataFrame(rows_lab)
    for split in ("train", "validation"):
        ann = data / "dev" / split / "annotations"
        ann.mkdir(parents=True, exist_ok=True)
        for site, g in lab[lab.split == split].groupby("dataset"):
            g.drop(columns="split").to_csv(ann / f"{site}.csv", index=False)
    (data / "eval" / "annotations").mkdir(parents=True, exist_ok=True)
    tables(root, pd.DataFrame(stats), rng)
    print(f"[synthetic] data and Phase I tables in {root}")


def tables(root: Path, stats: pd.DataFrame, rng) -> None:
    os.environ["AIVIS_DATA"] = str(root / "data")
    os.environ["AIVIS_OUTPUTS"] = str(root / "outputs")
    from ..phase1 import core
    T = root / "outputs" / "phase1" / "tables"
    T.mkdir(parents=True, exist_ok=True)
    stats.to_parquet(T / "site_stats.parquet")
    gt = core.load_labels("validation")
    gt["snr_db"] = rng.uniform(-3, 15, len(gt))
    gt["band_level_db"], gt["noise_db"] = rng.normal(-40, 3, len(gt)), rng.normal(-50, 3, len(gt))
    gt["peak_freq"] = (gt.low_frequency + gt.high_frequency) / 2
    gt.to_parquet(T / "labels_validation.parquet")
    outs = ["hit", "fragmented", "merged", "near_miss", "wrong_class", "missed_almost", "missed_silent"]
    w = gt.copy()
    for m in MODELS:
        p_hit = {"yolo": 0.5, "whalevad": 0.45, "nave": 0.65}[m]
        o = np.where(rng.random(len(w)) < p_hit, "hit", rng.choice(outs[1:], len(w)))
        w[f"out_{m}"] = o
        w[f"hit_{m}"] = o == "hit"
    w["hit_combo"] = w[[f"hit_{m}" for m in MODELS]].apply(lambda r: "+".join(m for m in MODELS if r[f"hit_{m}"]) or "none", axis=1)
    w.to_parquet(T / "labels_wide_loso.parquet")
    # events per model: hits around labels plus random false alarms, on dev and eval sites
    all_ev = []
    for m in MODELS:
        rows = []
        for r in w[w[f"hit_{m}"]].itertuples():
            rows.append({"dataset": r.dataset, "filename": r.filename, "cls": r.cls, "start_s": r.start_s + 0.2,
                         "end_s": r.end_s - 0.1, "conf": rng.uniform(0.3, 0.9), "gt_match": r.label_id})
            if m == "yolo" and rng.random() < 0.3:
                rows.append({"dataset": r.dataset, "filename": r.filename, "cls": r.cls, "start_s": r.start_s - 0.3,
                             "end_s": r.end_s + 0.2, "conf": rng.uniform(0.1, 0.4), "gt_match": -1, "dup": True})
        for s in stats.itertuples():
            if s.split == "train":
                continue
            for _ in range(6):
                t0 = rng.uniform(40, FILE_S - 30)
                rows.append({"dataset": s.dataset, "filename": s.filename, "cls": rng.choice(core.CLASSES),
                             "start_s": t0, "end_s": t0 + rng.uniform(1, 8), "conf": rng.uniform(0.1, 0.6), "gt_match": -1})
        ev = pd.DataFrame(rows)
        ev["dup"] = ev["dup"].eq(True) if "dup" in ev else False
        ev["model"] = m
        if m == "yolo":
            ev["low_frequency"], ev["high_frequency"], ev["window"] = 10.0, 90.0, 0.0
        ev = core.add_abs(ev)
        ev.insert(0, "event_id", np.arange(len(ev)))
        ev.drop(columns="dup").to_parquet(T / f"events_{m}_loso.parquet")
        all_ev.append(ev)
    eo = []
    for ev in all_ev:
        e = ev.copy()
        e["outcome"] = np.where(e.gt_match >= 0, "tp", np.where(e.dup, "duplicate", "background"))
        e["best_iou"] = np.where(e.gt_match >= 0, 0.8, 0.0)
        eo.append(e.drop(columns="dup"))
    pd.concat(eo, ignore_index=True).to_parquet(T / "event_outcomes_loso.parquet")
    from ..phase1 import anatomy
    evs = {e.model.iloc[0]: e.drop(columns="dup") for e in all_ev}
    import aivis.paths as ap
    reg = anatomy.regions(evs, set(ap.SITES["validation"]))
    reg.to_parquet(T / "regions_loso.parquet")
    tr = w[["label_id", "dataset", "cls"] + [f"hit_{m}" for m in MODELS]].copy()
    tr["burst_vs_call"] = rng.normal(3, 8, len(tr))
    tr["bin"] = pd.cut(tr.burst_vs_call, [-99, 0, 5, 10, 15, 99]).astype(str)
    tr.to_parquet(T / "transient_vs_recall.parquet")
    import aivis.paths as ap2
    val = ap2.SITES["validation"]
    (T / "thresholds.json").write_text(json.dumps({m: {"default": [0.5] * 3, "insample_iou0.3": [0.5] * 3,
                                                       "loso_iou0.3": {s: [0.5] * 3 for s in val}} for m in MODELS}))
    # NAVE seed agreement (W18 to W27 groups) and the Phase I snr probe (W24), random but consistent
    sa = w[["label_id", "dataset", "cls", "fine", "snr_db"] + [f"hit_{m}" for m in MODELS]].copy()
    for s_ in (0, 1, 42, 666, 1337):
        sa[f"hit_s{s_}"] = w.hit_nave.to_numpy() if s_ == 666 else rng.random(len(w)) < 0.6
    sa["n_seeds_hit"] = sa[[f"hit_s{s_}" for s_ in (0, 1, 42, 666, 1337)]].sum(axis=1)
    sa.to_parquet(T / "seed_agree_labels.parquet")
    pr = []
    for m in MODELS:
        for c in core.CLASSES:
            for bg in ("casey2017", "kerguelen2015", "ddu2021", "kerguelen2020"):
                for v in range(-12, 13, 3):
                    for k in range(4):
                        pr.append({"probe": "snr", "value": float(v), "bg_site": bg, "call_id": k, "cls": c,
                                   "model": m, "detected": bool(rng.random() < 1 / (1 + np.exp(-(v - 2) / 3)))})
    pd.DataFrame(pr).to_parquet(T / "probe_results.parquet")
    # Whale-VAD frame probabilities with the 7 raw outputs (idea 10 reads them)
    for s in stats[stats.split != "train"].itertuples():
        folder = root / "outputs" / "phase1" / "whalevad" / s.dataset / "frame_probs" / s.dataset
        folder.mkdir(parents=True, exist_ok=True)
        n = int(FILE_S / 0.02)
        p7 = rng.random((n, 7)).astype(np.float16) * 0.3
        p3 = np.stack([p7[:, :3].max(1), p7[:, 3:5].max(1), p7[:, 5:].max(1)], axis=1)
        np.savez_compressed(folder / (s.filename.replace(".wav", ".npz")), probs=p3, probs7=p7,
                            classes=np.array(core.CLASSES), hop_s=0.02, frame_len_s=1.024)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    make(Path(a.root), a.seed)


if __name__ == "__main__":
    main()
