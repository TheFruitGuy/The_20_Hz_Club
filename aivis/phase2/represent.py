"""Idea 9: what the layers encode (C9, C10, H7, H9).

    python -m aivis.phase2.represent items       # the probe set (labels and background windows)
    python -m aivis.phase2.represent extract     # pooled features at every depth of every model (GPU)
    python -m aivis.phase2.represent probes      # linear probes, kNN, CKA, projections (CPU)

Probe set (larger than the event set, probes need many examples):
    labels       dev labels (validation sites), up to --per-cell per site and class, any outcome
    background   60 s stretches with no label and no model event, --bg-per-site from each of the 15
                 site-years (train sites: no label only, Phase I has no model outputs there)
Every item is a 60 s clip with the item centred at 37.5 s; features are averaged over the item (frame
models: its frames; YOLO: its box in the windows that contain it; background: the 10 s around the
centre, all frequencies).

Probes (logistic regression on standardised features, 5-fold cross-validation grouped by recording,
balanced accuracy; the same with shuffled labels as a control; kNN accuracy with k = 10 as a second,
non-linear check):
    site_bg       site-year from background only (the key test of C9: does a model encode the site?)
    split_bg      train / validation / evaluation site from background only
    site_call     site-year from calls, per class
    fine          fine label inside a class (bma/bmb/bmz, bmd/bpd, bp20/bp20plus)       C10
    snr           SNR tertile inside a class
    class         the three classes (sanity check)
    outcome_<m>   Phase I hit or miss of model m, from every model's features
Call against background (table represent_callbg, W22): per class, call (any outcome) against the background
windows of the dev sites, 5-fold grouped by recording; on the held-out folds the share of calls the probe calls
a call, per Phase I group: found by all five NAVE seeds, by one to four, by none, and hit or missed by the model
itself. If the calls every seed misses are still separable from background at the stem but not at the last
block, the evidence gets lost inside the network; if they are not separable anywhere, it is not in the input.
Seeds: extract --nave-seeds 0 1 42 1337 adds the other four NAVE seeds (nave_s<seed>; "nave" is the released
seed 666). They enter the call-against-background probe and CKA at the same depth across seeds (W23).
CKA: linear CKA (debiased, Kornblith et al. 2019) between every pair of depths of all three models on
the same items. Projections: UMAP (or t-SNE without umap-learn) of each depth, for looking only;
anything we report also has to show up in a probe or kNN.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from .. import paths
from . import adapters, common, events
from .adapters import Box, frame_span
from .common import CENTRE_S, CLASSES, CLIP_S, MODELS, P1_TABLES, ROOT, say

OUT = ROOT / "represent"
FINE = {"bmabz": ["bma", "bmb", "bmz"], "d": ["bmd", "bpd"], "bp": ["bp20", "bp20plus"]}


def tag(msg):
    say("represent", msg)


# ------------------------------------------------------------------------------- items

def items(a) -> pd.DataFrame:
    rng = np.random.default_rng(a.seed)
    durs = events.file_durations()
    lab = pd.read_parquet(P1_TABLES / "labels_wide_loso.parquet") if (P1_TABLES / "labels_wide_loso.parquet").exists() \
        else pd.read_parquet(P1_TABLES / "labels_validation.parquet")
    lab = lab.copy()
    lab["centre"] = (lab.start_s + lab.end_s) / 2
    dur = np.array([durs.get((d, f), 3600.0) for d, f in zip(lab.dataset, lab.filename)])
    lab = lab[events.fits(lab.centre.to_numpy(), dur) & (lab.duration <= 25)]
    parts = []
    for (_, _), g in lab.groupby(["dataset", "cls"]):
        parts.append(g.sample(min(a.per_cell, len(g)), random_state=int(rng.integers(1 << 31))))
    L = pd.concat(parts, ignore_index=True)
    sa = P1_TABLES / "seed_agree_labels.parquet"
    if sa.exists():
        s = pd.read_parquet(sa)
        L = L.merge(s[["label_id", "n_seeds_hit"] + [c for c in s.columns if c.startswith("hit_s")]], on="label_id", how="left")
    L["kind"] = "label"
    L["split"] = "validation"
    # background windows from all 15 site-years
    busy = events.busy_intervals()
    try:
        from ..phase1.core import load_labels
        busy = pd.concat([busy, load_labels("train")[["dataset", "filename", "start_s", "end_s"]]], ignore_index=True)
    except (FileNotFoundError, ValueError):
        tag("no train labels found; train backgrounds are not checked against labels")
    by_file = {k: g for k, g in busy.groupby(["dataset", "filename"])}
    bg_rows = []
    for split, sites in paths.SITES.items():
        for site in sites:
            folder = paths.audio_dir(split) / site
            files = sorted(p.name for p in folder.glob("*.wav")) if folder.exists() else []
            if not files:
                continue
            got, tries = 0, 0
            while got < a.bg_per_site and tries < 50 * a.bg_per_site:
                tries += 1
                fn = files[int(rng.integers(len(files)))]
                d = durs.get((site, fn)) or common.file_duration(split, site, fn)
                durs[(site, fn)] = d
                if d < CLIP_S + 20:
                    continue
                t0 = float(rng.uniform(0, d - CLIP_S))
                b = by_file.get((site, fn))
                c0, c1 = t0 + CENTRE_S - 5, t0 + CENTRE_S + 5
                if b is not None and ((b.start_s < c1 + 5) & (b.end_s > c0 - 5)).any():
                    continue
                bg_rows.append({"kind": "background", "dataset": site, "split": split, "filename": fn,
                                "start_s": c0, "end_s": c1, "cls": "", "fine": "", "snr_db": np.nan,
                                "low_frequency": 5.0, "high_frequency": 120.0})
                got += 1
    Bg = pd.DataFrame(bg_rows)
    keep = ["kind", "dataset", "split", "filename", "start_s", "end_s", "cls", "fine", "snr_db",
            "low_frequency", "high_frequency", "label_id", "n_seeds_hit"] + [c for c in L.columns if c.startswith(("out_", "hit_"))]
    it = pd.concat([L.reindex(columns=keep), Bg.reindex(columns=keep)], ignore_index=True)
    it.insert(0, "item_id", np.arange(len(it)))
    it["clip_start_s"] = (it.start_s + it.end_s) / 2 - CENTRE_S
    it["group"] = it.dataset + "/" + it.filename
    common.ensure(OUT)
    it.to_parquet(OUT / "items.parquet")
    tag(f"items: {int((it.kind == 'label').sum())} labels, {int((it.kind == 'background').sum())} background windows "
        f"from {it[it.kind == 'background'].dataset.nunique()} site-years -> {OUT / 'items.parquet'}")
    return it


def item_box(r) -> Box:
    s = r.clip_start_s
    return Box(float(r.start_s - s), float(r.end_s - s), float(r.low_frequency), float(r.high_frequency),
               str(r.cls) if r.cls in CLASSES else "bmabz")


def item_audio(r) -> np.ndarray:
    return common.read(r.split, r.dataset, r.filename, float(r.clip_start_s), CLIP_S)


# ----------------------------------------------------------------------------- extract

def extract(a) -> None:
    it = pd.read_parquet(OUT / "items.parquet")
    if a.limit:
        it = it.head(a.limit)
    jobs = list(a.models) + [f"nave_s{s}" for s in (a.nave_seeds or [])]
    for m in jobs:
        out = OUT / f"feats_{m}{a.suffix}.npz"
        if out.exists() and not a.force:
            tag(f"extract {m}: done")
            continue
        weights = a.coco_weights if (m == "yolo" and a.coco_weights) else None
        if m.startswith("nave_s"):
            from ..phase1 import seeds
            ad = adapters.FrameAdapter("nave", a.device, weights=seeds.ckpt(int(m[6:])))
        elif m == "yolo":
            ad = adapters.YoloAdapter(a.device, weights=weights, test=a.test, features_only=bool(weights))
        else:
            ad = adapters.load(m, a.device, a.test)
        feats: dict[str, list] = {}
        timer = common.Timer(f"extract {m}", 120)
        rows = list(it.itertuples())
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            audio = np.stack([item_audio(r) for r in chunk])
            boxes = [item_box(r) for r in chunk]
            if m == "yolo":
                pooled = yolo_pooled(ad, audio, boxes)
            else:
                pooled = frame_pooled(ad, audio, boxes)
            for d, v in pooled.items():
                feats.setdefault(d, []).append(v)
            timer.tick(min(i + a.batch, len(rows)), len(rows))
        np.savez_compressed(out, item_id=it.item_id.to_numpy(), **{d: np.concatenate(v).astype(np.float32) for d, v in feats.items()})
        tag(f"extract {m}: {len(it)} items, depths {', '.join(feats)} -> {out}")


def frame_pooled(ad: adapters.FrameAdapter, audio: np.ndarray, boxes: list[Box]) -> dict[str, np.ndarray]:
    X = torch.from_numpy(audio.astype(np.float32)).to(ad.device)
    D = ad.depth_features(X)
    out = {}
    for d, v in D.items():
        rows = []
        for j, box in enumerate(boxes):
            f0, f1 = frame_span(box, v.shape[1])
            rows.append(v[j, f0:f1].mean(0))
        out[d] = torch.stack(rows).float().cpu().numpy()
    return out


def yolo_pooled(ad: adapters.YoloAdapter, audio: np.ndarray, boxes: list[Box]) -> dict[str, np.ndarray]:
    per_item: list[dict[str, np.ndarray]] = []
    for x, box in zip(audio, boxes):
        acc: dict[str, list] = {}
        full_band = box.f0 <= 5 and box.f1 >= 120
        for w0 in ad.windows_for(box, len(x)):
            with torch.no_grad():
                L = ad.layer_outputs(ad.to_input([ad.image(x, w0)]))
            for d, fmap in L.items():
                v = ad.pool_box(fmap, None if full_band else box, w0, (box.t0, box.t1) if full_band else None)
                acc.setdefault(d, []).append(v[0].float().cpu().numpy())
        per_item.append({d: np.mean(v, axis=0) for d, v in acc.items()})
    return {d: np.stack([p[d] for p in per_item]) for d in per_item[0]}


# ------------------------------------------------------------------------------ probes

def load_feats(suffix: str = "") -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    it = pd.read_parquet(OUT / "items.parquet")
    feats = {}
    seed_files = sorted(OUT.glob(f"feats_nave_s*{suffix}.npz"))
    names = list(MODELS) + [f.name[len("feats_"):-len(f"{suffix}.npz")] for f in seed_files]
    for m in names:
        f = OUT / f"feats_{m}{suffix}.npz"
        if f.exists():
            z = np.load(f)
            ids = z["item_id"]
            feats[m] = {k: z[k] for k in z.files if k != "item_id"}
            it_m = ids
    if feats:
        it = it.set_index("item_id").loc[it_m].reset_index()
    return it, feats


def tasks(it: pd.DataFrame) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(task, subset, row index, labels)."""
    out = []
    bg = it.kind == "background"
    out.append(("site_bg", "all", np.flatnonzero(bg), it.dataset[bg].to_numpy()))
    out.append(("split_bg", "all", np.flatnonzero(bg), it.split[bg].to_numpy()))
    lab = it.kind == "label"
    out.append(("class", "all", np.flatnonzero(lab), it.cls[lab].to_numpy()))
    for c in CLASSES:
        sel = lab & (it.cls == c)
        out.append(("site_call", c, np.flatnonzero(sel), it.dataset[sel].to_numpy()))
        fsel = sel & it.fine.isin(FINE[c])
        out.append(("fine", c, np.flatnonzero(fsel), it.fine[fsel].to_numpy()))
        s = it.snr_db[sel]
        if s.notna().sum() > 30:
            q = pd.qcut(s, 3, labels=["low", "mid", "high"], duplicates="drop")
            ok = q.notna().to_numpy()
            out.append(("snr", c, np.flatnonzero(sel)[ok], q.astype(str).to_numpy()[ok]))
        for m in MODELS:
            col = f"hit_{m}"
            if col in it:
                out.append((f"outcome_{m}", c, np.flatnonzero(sel), np.where(it[col][sel].astype(bool), "hit", "miss")))
    return out


def cv_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int, seed: int, knn: bool = True) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    classes, counts = np.unique(y, return_counts=True)
    keep = np.isin(y, classes[counts >= max(3, folds)])      # classes too rare to test are left out
    X, y, groups = X[keep], y[keep], groups[keep]
    classes = np.unique(y)
    if len(classes) < 2 or len(np.unique(groups)) < folds:
        return {}
    gkf = GroupKFold(n_splits=folds)
    rng = np.random.default_rng(seed)
    y_shuf = y.copy()
    rng.shuffle(y_shuf)
    res = {"lin": [], "shuffled": [], "knn": []}
    n_comp = min(64, X.shape[1], max(2, len(y) // 4))
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        for key, yy in (("lin", y), ("shuffled", y_shuf)):
            clf = make_pipeline(StandardScaler(), PCA(n_comp, random_state=seed),
                                LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))
            clf.fit(X[tr], yy[tr])
            res[key].append(balanced_accuracy_score(yy[te], clf.predict(X[te])))
        if knn:
            sc = StandardScaler().fit(X[tr])
            k = KNeighborsClassifier(n_neighbors=min(10, len(tr) - 1), metric="cosine", weights="distance")
            k.fit(sc.transform(X[tr]), y[tr])
            res["knn"].append(balanced_accuracy_score(y[te], k.predict(sc.transform(X[te]))))
    out = {f"{k}_mean": float(np.mean(v)) for k, v in res.items() if v}
    out.update({f"{k}_sd": float(np.std(v)) for k, v in res.items() if v})
    out["chance"] = 1.0 / len(classes)
    out["n"] = int(len(y))
    out["n_classes"] = int(len(classes))
    return out


GROUP_ORDER = ["found by all 5", "found by 1 to 4", "missed by all 5"]


def call_bg(F: np.ndarray, it: pd.DataFrame, model: str, a) -> list[dict]:
    """Per class: call (any outcome) against dev background, held-out share called a call per Phase I group."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    own = f"hit_s{model[6:]}" if model.startswith("nave_s") else f"hit_{model}"
    bg = ((it.kind == "background") & (it.split == "validation")).to_numpy()
    groups_all = it.group.to_numpy()
    out = []
    for c in CLASSES:
        lab = ((it.kind == "label") & (it.cls == c)).to_numpy()
        idx = np.flatnonzero(lab | bg)
        if lab.sum() < 30 or bg.sum() < 30 or len(np.unique(groups_all[idx])) < a.folds:
            continue
        X, y, g = F[idx], lab[idx], groups_all[idx]
        pred = np.zeros(len(idx), bool)
        seen = np.zeros(len(idx), bool)
        n_comp = min(64, X.shape[1], max(2, len(y) // 4))
        for tr, te in GroupKFold(n_splits=a.folds).split(X, y, g):
            if len(np.unique(y[tr])) < 2:
                continue
            clf = make_pipeline(StandardScaler(), PCA(n_comp, random_state=a.seed),
                                LogisticRegression(max_iter=2000, class_weight="balanced"))
            clf.fit(X[tr], y[tr])
            pred[te] = clf.predict(X[te]).astype(bool)
            seen[te] = True
        sub = it.iloc[idx]
        sel_sets = {"background": seen & ~y}
        if "n_seeds_hit" in sub:
            n = sub.n_seeds_hit.to_numpy(float)
            sel_sets.update({"found by all 5": seen & y & (n == 5), "found by 1 to 4": seen & y & (n >= 1) & (n <= 4),
                             "missed by all 5": seen & y & (n == 0)})
        if own in sub:
            h = sub[own].to_numpy()
            ok = pd.notna(h)
            sel_sets.update({"hit by the model": seen & y & ok & (h == True),        # noqa: E712
                             "missed by the model": seen & y & ok & (h == False)})   # noqa: E712
        sel_sets["all calls"] = seen & y
        for name, sel in sel_sets.items():
            if sel.sum():
                out.append({"cls": c, "group": name, "share_call": float(pred[sel].mean()), "n": int(sel.sum())})
    return out


def cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Debiased linear CKA (Kornblith et al. 2019; unbiased HSIC of Song et al. 2012)."""
    n = X.shape[0]
    if n < 5:
        return np.nan
    X = X - X.mean(0)
    Y = Y - Y.mean(0)

    def hsic(K, L):
        K, L = K.copy(), L.copy()
        np.fill_diagonal(K, 0)
        np.fill_diagonal(L, 0)
        one = np.ones(n)
        t1 = np.trace(K @ L)
        t2 = (one @ K @ one) * (one @ L @ one) / ((n - 1) * (n - 2))
        t3 = 2 / (n - 2) * (one @ K @ L @ one)
        return (t1 + t2 - t3) / (n * (n - 3))

    K, L = X @ X.T, Y @ Y.T
    a, b, c = hsic(K, L), hsic(K, K), hsic(L, L)
    return float(a / np.sqrt(b * c)) if b > 0 and c > 0 else np.nan


def probes(a) -> None:
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    it, feats = load_feats(a.suffix)
    if not feats:
        raise SystemExit("no features (run extract first)")
    rows = []
    groups = it.group.to_numpy()
    T = tasks(it)
    for m, depths in feats.items():
        if m.startswith("nave_s"):
            continue
        for d, F in depths.items():
            for task, subset, idx, y in T:
                if len(idx) < 20:
                    continue
                r = cv_scores(F[idx], y, groups[idx], a.folds, a.seed, knn=not a.no_knn)
                if r:
                    rows.append({"model": m, "depth": d, "depth_index": list(depths).index(d), "task": task,
                                 "subset": subset, **r})
            tag(f"probes: {m} {d}")
    P = pd.DataFrame(rows)
    common.save_table(P, f"represent_probes{a.suffix}")
    cb = []
    for m, depths in feats.items():
        for k, (d, F) in enumerate(depths.items()):
            cb += [{"model": m, "depth": d, "depth_index": k, **r} for r in call_bg(F, it, m, a)]
    CB = pd.DataFrame(cb)
    common.save_table(CB, f"represent_callbg{a.suffix}")
    if len(CB):
        tag("call against background, share of held-out calls the probe calls a call (NAVE seeds' Phase I groups):\n"
            + CB[CB.group.isin(GROUP_ORDER)].pivot_table(index=["model", "depth_index", "depth"], columns=["cls", "group"],
                                                         values="share_call").round(2).to_string())
    if len(P):
        piv = P[P.task == "site_bg"].pivot_table(index=["model", "depth_index", "depth"], values=["lin_mean", "knn_mean", "shuffled_mean", "chance"])
        tag("site from background only (balanced accuracy):\n" + piv.round(3).to_string())
    # CKA on a common subsample
    rng = np.random.default_rng(a.seed)
    n = len(it)
    sub = np.sort(rng.choice(n, size=min(a.cka_n, n), replace=False))
    reps = [(m, d, F[sub]) for m, depths in feats.items() for d, F in depths.items()]
    crow = []
    for i, (ma, da, A) in enumerate(reps):
        for mb, db, B in reps[i:]:
            seedy = ma.startswith("nave_s") or mb.startswith("nave_s")
            if seedy and not (da == db and ma.startswith("nave") and mb.startswith("nave")):
                continue                                 # seeds: only against the other NAVE seeds at the same depth
            v = cka(A.astype(np.float64), B.astype(np.float64))
            crow += [{"model_a": ma, "depth_a": da, "model_b": mb, "depth_b": db, "cka": v},
                     {"model_a": mb, "depth_a": db, "model_b": ma, "depth_b": da, "cka": v}]
    C = pd.DataFrame(crow).drop_duplicates(["model_a", "depth_a", "model_b", "depth_b"])
    common.save_table(C, f"represent_cka{a.suffix}")
    tag(f"CKA: {len(reps)} representations on {len(sub)} items")
    if a.coco:
        coco_cka(a, it, feats, sub)
    project(a, it, feats)


def coco_cka(a, it, feats, sub) -> None:
    """CKA per depth between the fine-tuned YOLO and the original COCO weights (needs extract with
    --coco-weights --suffix _coco)."""
    f = OUT / "feats_yolo_coco.npz"
    if not f.exists() or "yolo" not in feats:
        tag("coco: feats_yolo_coco.npz missing, skipped")
        return
    z = np.load(f)
    rows = [{"depth": d, "cka": cka(feats["yolo"][d][sub].astype(np.float64), z[d][sub].astype(np.float64))}
            for d in feats["yolo"] if d in z.files]
    common.save_table(pd.DataFrame(rows), "represent_cka_coco")
    tag("CKA fine-tuned vs COCO:\n" + pd.DataFrame(rows).round(3).to_string(index=False))


def project(a, it, feats) -> None:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    try:
        import umap
        def emb(X):
            return umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=a.seed).fit_transform(X)
        method = "umap"
    except ImportError:
        from sklearn.manifold import TSNE
        def emb(X):
            return TSNE(perplexity=30, random_state=a.seed, init="pca").fit_transform(X)
        method = "tsne"
    rows = []
    for m, depths in feats.items():
        if m.startswith("nave_s"):
            continue
        for d, F in depths.items():
            Z = StandardScaler().fit_transform(F)
            Z = PCA(min(50, Z.shape[1], len(Z) - 1), random_state=a.seed).fit_transform(Z)
            xy = emb(Z)
            rows.append(pd.DataFrame({"item_id": it.item_id.to_numpy(), "model": m, "depth": d,
                                      "x": xy[:, 0], "y": xy[:, 1], "method": method}))
    common.save_table(pd.concat(rows, ignore_index=True), f"represent_proj{a.suffix}")
    tag(f"projections ({method}) done")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["items", "extract", "probes", "all"])
    p.add_argument("--per-cell", type=int, default=300, help="labels per site and class")
    p.add_argument("--bg-per-site", type=int, default=120)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--nave-seeds", nargs="*", type=int, default=[0, 1, 42, 1337],
                   help="extract: also these NAVE seeds (checkpoints/nave_seeds); none with an empty list")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--cka-n", type=int, default=2000)
    p.add_argument("--coco", action="store_true", help="also CKA against the COCO YOLO (feats_yolo_coco.npz)")
    p.add_argument("--coco-weights", help="extract YOLO features with these weights (e.g. yolo11s.pt), use with --suffix _coco")
    p.add_argument("--suffix", default="")
    p.add_argument("--no-knn", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    for step in (["items", "extract", "probes"] if a.step == "all" else [a.step]):
        {"items": items, "extract": extract, "probes": probes}[step](a)


if __name__ == "__main__":
    main()
