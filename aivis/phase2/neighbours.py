"""Idea 11: explaining with training examples (C3, C11, H2, H3).

    python -m aivis.phase2.neighbours items     # training labels and training negatives
    python -m aivis.phase2.neighbours extract   # embeddings of training items and of the event set (GPU)
    python -m aivis.phase2.neighbours knn       # 10 nearest training items per event and model

Embedding of an item: the features of one depth averaged over the item, the same way as idea 9
(defaults: YOLO n4, Whale-VAD lstm2, NAVE block4, the last depth before each head). Training items:
labels of the 8 training site-years (up to --per-cell per site and class) and --negatives windows with
no label within 5 s (durations drawn from the label durations). Each event of the event set gets its
10 nearest training items per model (cosine similarity after standardising with the training items),
so we can ask: are a shared false alarm's neighbours labelled calls of its class (a missed label,
C11), or negatives? Do YOLO's neighbours come from the Elephant Island boxes more than the others' (C3)?
Tables: nbr_items, nbr_neighbours, nbr_summary.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .. import paths
from . import adapters, common, events, represent
from .adapters import Box
from .common import CENTRE_S, CLASSES, CLIP_S, MODELS, ROOT, say

OUT = ROOT / "neighbours"
DEPTH = {"yolo": "n4", "whalevad": "lstm2", "nave": "block4"}


def tag(msg):
    say("neighbours", msg)


def items(a) -> pd.DataFrame:
    from ..phase1.core import load_labels
    if (OUT / "items.parquet").exists() and not a.force:
        tag("items: done")
        return pd.read_parquet(OUT / "items.parquet")
    rng = np.random.default_rng(a.seed)
    lab = load_labels("train")
    durs = {}

    def dur_of(site, fn):
        if (site, fn) not in durs:
            durs[(site, fn)] = common.file_duration("train", site, fn)
        return durs[(site, fn)]

    lab = lab[lab.duration <= 25].copy()
    lab["centre"] = (lab.start_s + lab.end_s) / 2
    parts = []
    for (_, _), g in lab.groupby(["dataset", "cls"]):
        g = g.sample(min(a.per_cell, len(g)), random_state=int(rng.integers(1 << 31)))
        ok = [r.centre >= CENTRE_S and r.centre + (CLIP_S - CENTRE_S) <= dur_of(r.dataset, r.filename) for r in g.itertuples()]
        parts.append(g[np.array(ok, bool)])
    L = pd.concat(parts, ignore_index=True)
    L["kind"] = "label"
    by_file = {k: g for k, g in lab.groupby(["dataset", "filename"])}
    files = {s: sorted(p.name for p in (paths.audio_dir("train") / s).glob("*.wav")) for s in paths.SITES["train"]}
    files = {s: f for s, f in files.items() if f}
    neg = []
    per_site = int(np.ceil(a.negatives / max(len(files), 1)))
    for site, fl in files.items():
        got, tries = 0, 0
        while got < per_site and tries < 30 * per_site:
            tries += 1
            fn = fl[int(rng.integers(len(fl)))]
            d = float(lab.duration.sample(1, random_state=int(rng.integers(1 << 31))).iloc[0]) if len(lab) else 3.0
            fd = dur_of(site, fn)
            if fd < CLIP_S + 10:
                continue
            c = float(rng.uniform(CENTRE_S, fd - (CLIP_S - CENTRE_S)))
            s0, s1 = c - d / 2, c + d / 2
            g = by_file.get((site, fn))
            if g is not None and ((g.start_s < s1 + 5) & (g.end_s > s0 - 5)).any():
                continue
            neg.append({"dataset": site, "filename": fn, "start_s": s0, "end_s": s1, "duration": d, "cls": "",
                        "fine": "", "annotator": "", "low_frequency": 5.0, "high_frequency": 120.0, "kind": "negative"})
            got += 1
    cols = ["kind", "dataset", "filename", "cls", "fine", "annotator", "start_s", "end_s", "duration", "low_frequency", "high_frequency"]
    it = pd.concat([L[cols], pd.DataFrame(neg)[cols]], ignore_index=True)
    it.insert(0, "item_id", np.arange(len(it)))
    it["split"] = "train"
    it["clip_start_s"] = (it.start_s + it.end_s) / 2 - CENTRE_S
    common.ensure(OUT)
    it.to_parquet(OUT / "items.parquet")
    common.save_table(it, "nbr_items")
    tag(f"items: {int((it.kind == 'label').sum())} training labels, {int((it.kind == 'negative').sum())} negatives")
    return it


def item_box(r) -> Box:
    s = r.clip_start_s
    cls = r.cls if r.cls in CLASSES else "bmabz"
    return Box(float(r.start_s - s), float(r.end_s - s), float(r.low_frequency), float(r.high_frequency), cls)


def embed(ad, m: str, rows: list, audio_fn, box_fn, batch: int, depth: str) -> np.ndarray:
    out = []
    timer = common.Timer(f"embed {m}", 120)
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        audio = np.stack([audio_fn(r) for r in chunk])
        boxes = [box_fn(r) for r in chunk]
        if m == "yolo":
            pooled = represent.yolo_pooled(ad, audio, boxes)
        else:
            pooled = represent.frame_pooled(ad, audio, boxes)
        out.append(pooled[depth])
        timer.tick(min(i + batch, len(rows)), len(rows))
    return np.concatenate(out).astype(np.float32)


def extract(a) -> None:
    it = pd.read_parquet(OUT / "items.parquet")
    ev = events.load()
    for m in a.models:
        out = OUT / f"emb_{m}.npz"
        if out.exists() and not a.force:
            tag(f"extract {m}: done")
            continue
        lock = OUT / f"emb_{m}.lock"
        if lock_held(lock):
            tag(f"extract {m}: another process is extracting it ({lock.name}), skipped")
            continue
        lock.write_text(str(os.getpid()))
        try:
            ad = adapters.load(m, a.device, a.test)
            d = a.depth.get(m, DEPTH[m])
            tr = embed(ad, m, list(it.itertuples()), lambda r: common.read("train", r.dataset, r.filename, float(r.clip_start_s), CLIP_S),
                       item_box, a.batch, d)
            q = embed(ad, m, list(ev.itertuples()), lambda r: events.clip(r)["audio"], lambda r: events.event_box(r), a.batch, d)
            tmp = out.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, train=tr, query=q, item_id=it.item_id.to_numpy(), event_id=ev.event_id.to_numpy(), depth=d)
            os.replace(tmp, out)
        finally:
            lock.unlink(missing_ok=True)
        tag(f"extract {m}: {len(tr)} training items, {len(q)} events at {d}")


def lock_held(lock) -> bool:
    """True if the lock file names a process that is still running (the readout job and the main job may both
    reach this step)."""
    if not lock.exists():
        return False
    try:
        os.kill(int(lock.read_text().strip()), 0)
        return True
    except (ValueError, ProcessLookupError):
        lock.unlink(missing_ok=True)
        return False
    except PermissionError:
        return True


def knn(a) -> None:
    it = pd.read_parquet(OUT / "items.parquet").set_index("item_id")
    ev = events.load().set_index("event_id")
    rows = []
    for m in MODELS:
        f = OUT / f"emb_{m}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        tr, q = z["train"].astype(np.float64), z["query"].astype(np.float64)
        mu, sd = tr.mean(0), tr.std(0) + 1e-6
        T = (tr - mu) / sd
        Q = (q - mu) / sd
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12
        S = Q @ T.T
        top = np.argsort(-S, axis=1)[:, :a.k]
        ids = z["item_id"]
        for qi, eid in enumerate(z["event_id"]):
            for rank, j in enumerate(top[qi]):
                r = it.loc[ids[j]]
                rows.append({"event_id": eid, "model": m, "rank": rank + 1, "item_id": int(ids[j]), "sim": float(S[qi, j]),
                             "kind": r.kind, "dataset": r.dataset, "cls": r.cls, "fine": r.fine, "annotator": r.annotator,
                             "duration": float(r.duration)})
    N = pd.DataFrame(rows)
    if N.empty:
        raise SystemExit("no embeddings (run extract first)")
    N = N.merge(ev[["category", "cls"]].rename(columns={"cls": "event_cls"}), left_on="event_id", right_index=True)
    N["same_class_label"] = (N.kind == "label") & (N.cls == N.event_cls)
    N["other_class_label"] = (N.kind == "label") & (N.cls != N.event_cls)
    N["negative"] = N.kind == "negative"
    common.save_table(N, "nbr_neighbours")
    S_ = N.groupby(["category", "model"]).agg(same_class_label=("same_class_label", "mean"),
                                             other_class_label=("other_class_label", "mean"),
                                             negative=("negative", "mean"), sim=("sim", "mean"),
                                             elephant_island=("dataset", lambda s: s.str.startswith("elephantisland").mean()),
                                             events=("event_id", "nunique")).reset_index()
    common.save_table(S_, "nbr_summary")
    pd.set_option("display.width", 200)
    tag("share of the 10 nearest training items that are labels of the event's class:\n"
        + S_.pivot_table(index="category", columns="model", values="same_class_label").round(2).to_string())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["items", "extract", "knn", "all"])
    p.add_argument("--per-cell", type=int, default=400)
    p.add_argument("--negatives", type=int, default=20000)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--depth", nargs="*", default=[], help="model=depth overrides, e.g. yolo=n5")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    a.depth = dict(kv.split("=") for kv in a.depth)
    for step in (["items", "extract", "knn"] if a.step == "all" else [a.step]):
        {"items": items, "extract": extract, "knn": knn}[step](a)


if __name__ == "__main__":
    main()
