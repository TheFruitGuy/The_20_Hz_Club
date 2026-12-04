"""Idea 12 (optional): when does each model learn what? (H10)

    python -m aivis.phase2.dynamics nave --runs RUN_DIR [RUN_DIR ...]        # NAVE epoch checkpoints
    python -m aivis.phase2.dynamics yolo-train --workdir DIR [--epochs 20]   # retrain YOLO, a checkpoint per epoch
    python -m aivis.phase2.dynamics yolo --weights-dir DIR/runs/.../weights  # evaluate those checkpoints
    python -m aivis.phase2.dynamics summary

Items: the label events and false alarms of the event set plus up to --n-labels labels of the idea 9
probe set (if it exists). Per checkpoint and item:
    NAVE  peak of the smoothed probability (500 ms median, as in the pipeline) of the item's class inside
          the item, against the thresholds stored in that checkpoint
    YOLO  the D-RISE event score, and whether a box of the class with time IoU > 0.3 and confidence of at
          least 0.1 (the baseline's cut) exists
The summary gives, per class, the epoch from which a label stays detected ("learned at"), and the share
of false alarms that fire per epoch (do false alarms on unlabelled calls appear late?).
The YOLO retrain uses the baseline's own preprocessing (in a work folder, the data folder stays
untouched) and the baseline's training settings, plus save_period=1. NAVE runs keep every epoch already
(nave_epoch_NN.pt in each run folder of the NAVE-SED training).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import paths
from ..phase1 import core
from . import adapters, common, events
from .adapters import Box, frame_span
from .common import CLASSES, CLIP_S, ROOT, say

OUT = ROOT / "dynamics"


def tag(msg):
    say("dynamics", msg)


def dyn_items(n_labels: int) -> list[dict]:
    ev = events.load()
    out = []
    for r in ev.itertuples():
        if r.source not in ("label", "region") or r.split == "evaluation":
            continue
        kind = "label" if r.source == "label" else "false_alarm"
        out.append({"key": r.event_id, "kind": kind, "category": r.category, "cls": r.cls, "split": r.split,
                    "dataset": r.dataset, "filename": r.filename, "clip_start_s": float(r.clip_start_s),
                    "box": events.event_box(r)})
    f = ROOT / "represent" / "items.parquet"
    if f.exists() and n_labels:
        it = pd.read_parquet(f)
        it = it[it.kind == "label"].sample(frac=1, random_state=0).head(n_labels)
        for r in it.itertuples():
            out.append({"key": f"I{r.item_id}", "kind": "label", "category": "probe_set", "cls": r.cls, "split": r.split,
                        "dataset": r.dataset, "filename": r.filename, "clip_start_s": float(r.clip_start_s),
                        "box": Box(float(r.start_s - r.clip_start_s), float(r.end_s - r.clip_start_s),
                                   float(r.low_frequency), float(r.high_frequency), r.cls)})
    return out


def epoch_of(p: Path) -> int:
    m = re.search(r"epoch_?(\d+)", p.stem)
    return int(m.group(1)) if m else -1


def nave(a) -> None:
    items = dyn_items(a.n_labels)
    audio = {it["key"]: common.read(it["split"], it["dataset"], it["filename"], it["clip_start_s"], CLIP_S) for it in items}
    rows = []
    for run in a.runs:
        cks = sorted(Path(run).glob("nave_epoch_*.pt"), key=epoch_of)
        if not cks:
            tag(f"{run}: no nave_epoch_*.pt")
            continue
        for ck in cks:
            ad = adapters.FrameAdapter("nave", a.device, weights=ck)
            raw = torch.load(ck, map_location="cpu", weights_only=False)
            thr = raw.get("thresholds") or [0.3, 0.3, 0.3]
            keys = list(audio)
            by_key = {x["key"]: x for x in items}
            for i in range(0, len(keys), a.batch):
                kb = keys[i:i + a.batch]
                X = torch.from_numpy(np.stack([audio[k] for k in kb]).astype(np.float32)).to(a.device)
                with torch.no_grad():
                    P = ad.probs(X).float().cpu().numpy()
                for k, p in zip(kb, P):
                    it = by_key[k]
                    box = it["box"]
                    sm = core.smooth(p)
                    f0, f1 = frame_span(box, len(sm))
                    ci = CLASSES.index(box.cls)
                    peak = float(sm[f0:f1, ci].max())
                    rows.append({"model": "nave", "run": Path(run).name, "epoch": epoch_of(ck), "key": k, "kind": it["kind"],
                                 "category": it["category"], "cls": box.cls, "peak": peak, "thr": float(thr[ci]),
                                 "detected": peak > float(thr[ci])})
            tag(f"{Path(run).name} epoch {epoch_of(ck)}")
    _save(rows, "dyn_nave")


def _save(rows, name):
    t = pd.DataFrame(rows)
    if len(t):
        common.save_table(t, name)
        tag(f"{name}: {len(t)} rows")


def yolo_train(a) -> None:
    """Retrain the baseline YOLO with a checkpoint per epoch (baseline preprocessing and settings)."""
    work = Path(a.workdir).resolve()
    folder = paths.use_repo("task2", "baselines/yolo")
    import preprocess_data   # noqa: E402
    cfg = json.loads((folder / "dataset_config.json").read_text(encoding="utf-8"))
    for split in ("train", "validation"):
        d = work / split
        d.mkdir(parents=True, exist_ok=True)
        for sub in ("audio", "annotations"):
            link = d / sub
            if not link.exists():
                link.symlink_to(paths.split_dir(split) / sub, target_is_directory=True)
        if not (d / "images").exists() or not any((d / "images").iterdir()):
            tag(f"preprocessing {split} (baseline YOLODataset, train mode)")
            ds = preprocess_data.YOLODataset(cfg, str(d))
            ds.create_train_dataset(class_encoding=cfg["class_encoding"])
    data_yaml = work / "data.yaml"
    data_yaml.write_text(f"path: {work}\ntrain: train/images\nval: validation/images\nnc: 3\nnames:\n  0: bmabz\n  1: d\n  2: bp\n")
    from ultralytics import YOLO
    model = YOLO(a.init)
    best = {"iou": 0.3, "imgsz": 640, "hsv_s": 0, "hsv_v": 0, "degrees": 0, "translate": 0, "scale": 0, "shear": 0,
            "perspective": 0, "flipud": 0, "fliplr": 0, "bgr": 0, "mosaic": 0, "mixup": 0, "copy_paste": 0,
            "erasing": 0, "crop_fraction": 0}
    model.train(epochs=a.epochs, batch=32, data=str(data_yaml), seed=a.seed, project=str(work / "runs"),
                name=f"baseline_epochs_seed{a.seed}", resume=False, save_period=1, device=a.train_device, **best)
    tag(f"done: checkpoints in {work / 'runs'}/baseline_epochs_seed{a.seed}/weights/epoch*.pt")


def yolo(a) -> None:
    items = dyn_items(a.n_labels)
    cks = sorted(Path(a.weights_dir).glob("epoch*.pt"), key=epoch_of)
    if not cks:
        raise SystemExit(f"no epoch*.pt in {a.weights_dir}")
    audio = {it["key"]: common.read(it["split"], it["dataset"], it["filename"], it["clip_start_s"], CLIP_S) for it in items}
    rows = []
    for ck in cks:
        ad = adapters.YoloAdapter(a.device, weights=ck)
        for it in items:
            x, box = audio[it["key"]], it["box"]
            s = float(ad.score(x[None], box)[0])
            det = False
            for d in ad.detections(x, conf=0.1):
                if d["cls"] != box.cls:
                    continue
                inter = max(0.0, min(d["t1"], box.t1) - max(d["t0"], box.t0))
                if inter / max((d["t1"] - d["t0"]) + (box.t1 - box.t0) - inter, 1e-9) > 0.3:
                    det = True
                    break
            rows.append({"model": "yolo", "run": Path(a.weights_dir).parent.name, "epoch": epoch_of(ck), "key": it["key"],
                         "kind": it["kind"], "category": it["category"], "cls": box.cls, "peak": s, "thr": 0.1, "detected": det})
        tag(f"yolo epoch {epoch_of(ck)}")
    _save(rows, "dyn_yolo")


def summary(a) -> None:
    parts = [common.load_table(n) for n in ("dyn_nave", "dyn_yolo") if (common.TABLES / f"{n}.parquet").exists()]
    if not parts:
        raise SystemExit("no dynamics tables yet")
    t = pd.concat(parts, ignore_index=True)
    rows = []
    for (m, run, key), g in t.sort_values("epoch").groupby(["model", "run", "key"]):
        det = g.detected.to_numpy()
        ep = g.epoch.to_numpy()
        stable = np.flatnonzero(np.logical_and.accumulate(det[::-1])[::-1])
        rows.append({"model": m, "run": run, "key": key, "kind": g.kind.iloc[0], "category": g.category.iloc[0],
                     "cls": g.cls.iloc[0], "learned_at": int(ep[stable[0]]) if len(stable) else np.nan,
                     "final": bool(det[-1]), "flips": int(np.abs(np.diff(det.astype(int))).sum())})
    S = pd.DataFrame(rows)
    common.save_table(S, "dyn_summary")
    lab = S[S.kind == "label"]
    tag("median epoch from which a label stays detected:\n"
        + lab.pivot_table(index=["model", "run"], columns="cls", values="learned_at", aggfunc="median").to_string())
    fa = t[t.kind == "false_alarm"].groupby(["model", "run", "epoch"]).detected.mean().unstack(0)
    tag("share of false alarms that fire, per epoch:\n" + fa.round(2).to_string())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["nave", "yolo-train", "yolo", "summary"])
    p.add_argument("--runs", nargs="+", default=[])
    p.add_argument("--weights-dir")
    p.add_argument("--workdir")
    p.add_argument("--init", default="yolo11s.pt", help="start weights for the YOLO retrain (the baseline used COCO yolo11s.pt)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=24)
    p.add_argument("--train-device", default="0")
    p.add_argument("--n-labels", type=int, default=600)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    {"nave": nave, "yolo-train": yolo_train, "yolo": yolo, "summary": summary}[a.step](a)


if __name__ == "__main__":
    main()
