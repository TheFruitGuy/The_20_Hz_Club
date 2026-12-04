"""Exploratory views in the style of the course examples (W40 to W43). ai-interactions/preregistration.md, 23.11.2026.

    python -m aivis.phase2.atlas paths    # W43 (CPU, seconds): table atlas_paths
    python -m aivis.phase2.atlas heat     # W42 (CPU, readout features): tables atlas_typesim, atlas_heat
    python -m aivis.phase2.atlas units    # W41 (CPU, readout features, dev audio for thumbnails): table atlas_units
    python -m aivis.phase2.atlas fa       # W40 (GPU, dev audio): tables atlas_fa, atlas_fa_clusters
    python -m aivis.phase2.atlas avg      # W44 (CPU, dev audio, needs atlas_fa): table atlas_avg, outputs/phase2/atlas/avg.npz
    python -m aivis.phase2.atlas all

W43 paths. aivis.phase2.epochs probes (table epochs_probes): per run (5 seeds, base and AUG) and epoch the vector of
probe peaks over every probe call, probe and value; columns missing for a run are filled with the column mean.
PCA over all runs and epochs; the first two components are the map. Best epoch: epochs_window.best. Distances for
the registered checks in the first two components (full PCA space reported too).

W42 heat. Readout items (aivis.phase2.readout items, dev labels with fine types and negatives) and their features
(outputs/phase2/readout/feats_<model>.npz, pooled over the item box). Per model and depth: features standardised
over all items, mean per type (bma, bmb, bmz, bmd, bpd, bp20, bp20plus, noise = negatives), Pearson correlation
between the type means. Within-class pairs: bma-bmb, bma-bmz, bmb-bmz, bmd-bpd, bp20-bp20plus; between: label types
of different classes. atlas_heat keeps the type means of every unit (for the heatmaps), units ordered by
hierarchical clustering of their type profiles.

W41 units. Whale-VAD's last layer (lstm2, 256 columns: forward 0 to 127, backward 128 to 255): the 10 forward units
and the backward BP-selective units of W31 (aivis.phase2.lstm.unit_sets), activation times the sign of the unit's
mean BP output weight; NAVE block 1: the 6 channels with the largest F statistic between the three classes over the
label items. Per unit the 8 items with the highest value. Thumbnails: power on the shared grid (0.1 s), the item
centre +-10 s, saved to outputs/phase2/atlas/units.npz.

W40 fa. Phase I event outcomes (event_outcomes_loso): NAVE's events on the dev sites with outcome background or
near_call, up to --fa-per-cell per class and outcome; 150 NAVE hits per class from the readout items for context.
Per item: NAVE features pooled over the event (block4, and the stem) and the band SNR (class band: median label band
of the class; mean band power in the box over the median of the other frames of the 60 s clip outside the box
+-1 s). K-means (k = 8) on PCA 50 of the standardised block4 features of the false alarms; 2-D map by UMAP (t-SNE
if umap-learn is missing) of false alarms and hits together. Per cluster the 6 false alarms nearest its centre as
thumbnails (outputs/phase2/atlas/fa.npz).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .. import paths
from ..phase1 import build as p1build
from . import common
from .common import CENTRE_S, CLASSES, MODELS, say

OUT = common.ROOT / "atlas"
READOUT = common.ROOT / "readout"
VAL = tuple(paths.SITES["validation"])
TYPES = ["bma", "bmb", "bmz", "bmd", "bpd", "bp20", "bp20plus", "noise"]
TYPE_CLASS = {"bma": "bmabz", "bmb": "bmabz", "bmz": "bmabz", "bmd": "d", "bpd": "d", "bp20": "bp", "bp20plus": "bp",
              "noise": "noise"}
WITHIN = [("bma", "bmb"), ("bma", "bmz"), ("bmb", "bmz"), ("bmd", "bpd"), ("bp20", "bp20plus")]
THUMB_S = 10.0


def tag(msg):
    say("atlas", msg)


def seeded(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def embed2d(X: np.ndarray, seed: int = 0) -> np.ndarray:
    try:
        import umap
        return umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=seed).fit_transform(X)
    except ImportError:
        from sklearn.manifold import TSNE
        return TSNE(n_components=2, perplexity=min(30, max(5, len(X) // 4)), random_state=seed,
                    init="pca").fit_transform(X)


def thumb(split: str, site: str, filename: str, centre: float) -> np.ndarray:
    """Power (dB) on the shared grid, centre +-THUMB_S, float16 (129, 2 * THUMB_S / 0.1 + 1)."""
    x = common.read(split, site, filename, centre - THUMB_S, 2 * THUMB_S)
    return common.power_db(x).astype(np.float16)


# =============================================================================== W43 paths

def paths_(a) -> None:
    P = common.load_table("epochs_probes")
    Wn = common.load_table("epochs_window")
    P = P.assign(key=P.call_id.astype(str) + "|" + P.probe + "|" + P.value.astype(str))
    M = P.pivot_table(index=["variant", "seed", "epoch"], columns="key", values="peak", aggfunc="mean")
    M = M.fillna(M.mean())
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(10, len(M) - 1), random_state=0)
    Z = pca.fit_transform(M.to_numpy())
    T = M.index.to_frame(index=False)
    for k in range(Z.shape[1]):
        T[f"pc{k + 1}"] = Z[:, k]
    T = T.merge(Wn[["variant", "seed", "epoch", "det0", "width", "base_all", "best"]], on=["variant", "seed", "epoch"],
                how="left")
    T["explained1"], T["explained2"] = pca.explained_variance_ratio_[:2]
    common.save_table(T, "atlas_paths")
    report_paths(T)


def report_paths(T: pd.DataFrame) -> None:
    pcs = [c for c in T.columns if c.startswith("pc")]
    for space, cols in (("first two components", ["pc1", "pc2"]), ("all components", pcs)):
        best = T[T.best == True]                                                      # noqa: E712
        first = T[T.epoch == T.groupby(["variant", "seed"]).epoch.transform("min")]
        b = best[best.variant == "base"].set_index("seed")[cols]
        f = first[first.variant == "base"].set_index("seed")[cols]
        travel = np.linalg.norm((b - f.reindex(b.index)).to_numpy(), axis=1).mean()
        def spread(g):
            v = g.to_numpy()
            d = np.linalg.norm(v[:, None] - v[None], axis=-1)
            return d[np.triu_indices(len(v), 1)]
        sb = spread(b)
        ag = best[best.variant == "aug"].set_index("seed")[cols]
        sa = spread(ag) if len(ag) > 1 else np.array([np.nan])
        cdist = float(np.linalg.norm(b.mean().to_numpy() - ag.mean().to_numpy())) if len(ag) else np.nan
        tag(f"W43 ({space}): base seeds at their best epoch {sb.mean():.2f} apart (mean), a base run travels "
            f"{travel:.2f}, ratio {sb.mean() / travel:.2f} (a: below 0.25); base to AUG centroid {cdist:.2f}, largest "
            f"within-group distance {max(sb.max(), np.nanmax(sa)):.2f} (b: centroid distance larger)")
    for c in ("pc1", "pc2"):
        r = T[[c, "base_all", "width"]].corr().loc[c]
        tag(f"W43: {c} explains {T['explained1' if c == 'pc1' else 'explained2'].iloc[0]:.0%}, correlation with "
            f"probe calls found {r.base_all:+.2f}, with the pitch window width {r.width:+.2f}")


# =============================================================================== W42 heat

def readout_items() -> pd.DataFrame:
    it = pd.read_parquet(READOUT / "items.parquet")
    it["type"] = np.where(it.kind == "negative", "noise", it.fine)
    return it


def readout_feats(model: str) -> dict | None:
    f = READOUT / f"feats_{model}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    return {"item_id": z["item_id"], "depths": [str(d) for d in z["depths"]], **{str(d): z[str(d)] for d in z["depths"]}}


def type_means(X: np.ndarray, types: np.ndarray) -> pd.DataFrame:
    sd = X.std(0)
    keep = sd > 1e-8
    Zs = (X[:, keep] - X[:, keep].mean(0)) / sd[keep]
    rows = {t: Zs[types == t].mean(0) for t in TYPES if (types == t).sum() >= 3}
    return pd.DataFrame(rows).T          # types x units


def heat(a) -> None:
    it = readout_items().set_index("item_id")
    sims, heats = [], []
    for m in a.models:
        F = readout_feats(m)
        if F is None:
            tag(f"heat: no readout features for {m}")
            continue
        types = it.reindex(F["item_id"])["type"].to_numpy()
        for di, d in enumerate(F["depths"]):
            Mn = type_means(F[d].astype(np.float64), types)
            C = np.corrcoef(Mn.to_numpy())
            ts = list(Mn.index)
            for i, t1 in enumerate(ts):
                for j, t2 in enumerate(ts):
                    sims.append({"model": m, "depth": d, "depth_index": di, "t1": t1, "t2": t2, "corr": C[i, j]})
            from scipy.cluster.hierarchy import leaves_list, linkage
            U = Mn.to_numpy().T                                   # units x types
            order = leaves_list(linkage(U, "average", metric="correlation")) if len(U) > 2 else np.arange(len(U))
            for rank, u in enumerate(order):
                for t, v in zip(ts, U[u]):
                    heats.append({"model": m, "depth": d, "depth_index": di, "unit": int(u), "order": rank,
                                  "type": t, "z": float(v)})
    S, Hh = pd.DataFrame(sims), pd.DataFrame(heats)
    common.save_table(S, "atlas_typesim")
    common.save_table(Hh, "atlas_heat")
    report_heat(S)


def contrast(S: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels = [t for t in TYPES if t != "noise"]
    for (m, d, di), g in S.groupby(["model", "depth", "depth_index"]):
        c = g.set_index(["t1", "t2"])["corr"]
        within = [c.get(p, np.nan) for p in WITHIN]
        between = [c.get((x, y), np.nan) for i, x in enumerate(labels) for y in labels[i + 1:]
                   if TYPE_CLASS[x] != TYPE_CLASS[y]]
        rows.append({"model": m, "depth": d, "depth_index": di, "within": np.nanmean(within),
                     "between": np.nanmean(between), "bpd_bmd": c.get(("bpd", "bmd"), np.nan),
                     "bpd_bp": np.nanmean([c.get(("bpd", "bp20"), np.nan), c.get(("bpd", "bp20plus"), np.nan)])})
    R = pd.DataFrame(rows).sort_values(["model", "depth_index"])
    R["contrast"] = R.within - R.between
    return R


def report_heat(S: pd.DataFrame) -> None:
    R = contrast(S)
    pd.set_option("display.width", 200)
    tag("W42, correlation of the type means, within and between classes:\n" + R.round(3).to_string(index=False))
    for m in ("nave", "whalevad"):
        g = R[R.model == m]
        if len(g):
            last, first = g.iloc[-1], g.iloc[0]
            tag(f"W42 {m}: (a) contrast at {last.depth} {last.contrast:+.2f} (0.2 or more); (b) {first.depth} "
                f"{first.contrast:+.2f} -> {last.depth} {last.contrast:+.2f}; (c) bpd with bmd {last.bpd_bmd:+.2f}, "
                f"with the fin whale pulses {last.bpd_bp:+.2f}")


# =============================================================================== W41 units

def units(a) -> None:
    it = readout_items().set_index("item_id")
    rows, thumbs = [], {}
    W = readout_feats("whalevad")
    if W is not None and "lstm2" in W["depths"]:
        import torch
        from .lstm import GROUPS, unit_sets
        sets = unit_sets()
        sd = torch.load(paths.weights("whalevad"), map_location="cpu", weights_only=True)
        w_bp = sd["classifier.weight"][GROUPS["bp"]].mean(0).numpy()
        X = W["lstm2"]
        for group, cols in (("whalevad forward top", sets["forward top contributors"]),
                            ("whalevad backward selective", sets["backward BP-selective"])):
            for col in cols:
                v = X[:, int(col)] * np.sign(w_bp[int(col)])
                top = np.argsort(-v)[:8]
                rows += unit_rows("whalevad", group, int(col), W["item_id"][top], v[top], it)
    N = readout_feats("nave")
    if N is not None and "block1" in N["depths"]:
        X = N["block1"]
        ids = N["item_id"]
        lab = it.reindex(ids)
        isl = (lab.kind == "label").to_numpy()
        cls = lab.cls.to_numpy()
        fstat = []
        for u in range(X.shape[1]):
            g = [X[isl & (cls == c), u] for c in CLASSES]
            grand = np.concatenate(g)
            bw = sum(len(x) * (x.mean() - grand.mean()) ** 2 for x in g) / 2
            wi = sum(((x - x.mean()) ** 2).sum() for x in g) / max(len(grand) - 3, 1)
            fstat.append(bw / max(wi, 1e-12))
        for u in np.argsort(fstat)[::-1][:6]:
            top = np.argsort(-X[:, u])[:8]
            rows += unit_rows("nave", "nave block1 channel", int(u), ids[top], X[top, u], it)
    U = pd.DataFrame(rows)
    if U.empty:
        raise SystemExit("units: no readout features")
    common.ensure(OUT)
    for iid in U.item_id.unique():
        r = it.loc[iid]
        thumbs[str(int(iid))] = thumb(r.split, r.dataset, r.filename, (r.start_s + r.end_s) / 2)
    np.savez_compressed(OUT / "units.npz", **thumbs)
    common.save_table(U, "atlas_units")
    g = U[U.group == "whalevad forward top"].assign(bp=lambda d: d.cls == "bp").groupby("unit").bp.sum()
    tag(f"W41: BP labels among the top 8 of the 10 forward units: {sorted(g.tolist(), reverse=True)}; units with 5 or "
        f"more: {(g >= 5).sum()} of {len(g)} (7 or more registered)")
    for grp, d in U.groupby("group"):
        tag(f"{grp}: " + "; ".join(f"unit {u}: " + ", ".join(f"{t}" for t in dd.label) for u, dd in d.groupby("unit")))


def unit_rows(model, group, unit, item_ids, values, it) -> list[dict]:
    out = []
    for rank, (iid, v) in enumerate(zip(item_ids, values)):
        r = it.loc[iid]
        lab = r.fine if r.kind == "label" else "noise"
        out.append({"model": model, "group": group, "unit": unit, "rank": rank, "item_id": int(iid), "kind": r.kind,
                    "cls": r.cls if r.kind == "label" else "noise", "fine": r.fine, "label": lab,
                    "dataset": r.dataset, "activation": float(v)})
    return out


# =============================================================================== W40 false alarms

def class_bands() -> dict[str, tuple[float, float]]:
    L = pd.read_parquet(common.P1_TABLES / "labels_validation.parquet")
    return {c: (float(g.low_frequency.median()), float(g.high_frequency.median())) for c, g in L.groupby("cls")}


def fa_items(a) -> pd.DataFrame:
    E = pd.read_parquet(common.P1_TABLES / "event_outcomes_loso.parquet")
    E = E[(E.model == "nave") & E.dataset.isin(VAL) & E.outcome.isin(["background", "near_call"])]
    rng = seeded(a.seed)
    parts = []
    for (c, o), g in E.groupby(["cls", "outcome"]):
        parts.append(g.sample(min(len(g), a.fa_per_cell), random_state=int(rng.integers(1 << 31))))
    F = pd.concat(parts, ignore_index=True)
    bands = class_bands()
    fa = pd.DataFrame({"kind": "fa_" + F.outcome, "dataset": F.dataset, "split": "validation",
                       "filename": F.filename, "start_s": F.start_s, "end_s": F.end_s, "cls": F.cls,
                       "conf": F.conf, "event_id": F.event_id, "label_id": -1})
    it = readout_items()
    h = it[(it.kind == "label") & (it.hit_nave == 1)]
    h = h.groupby("cls", group_keys=False).apply(lambda g: g.sample(min(len(g), 150), random_state=a.seed))
    hits = pd.DataFrame({"kind": "hit", "dataset": h.dataset, "split": h.split, "filename": h.filename,
                         "start_s": h.start_s, "end_s": h.end_s, "cls": h.cls, "conf": np.nan, "event_id": -1,
                         "label_id": h.label_id})
    X = pd.concat([fa, hits], ignore_index=True)
    X["low_frequency"] = X.cls.map(lambda c: bands.get(c, (10, 120))[0])
    X["high_frequency"] = X.cls.map(lambda c: bands.get(c, (10, 120))[1])
    X["clip_start_s"] = (X.start_s + X.end_s) / 2 - CENTRE_S
    X.insert(0, "item_id", np.arange(len(X)))
    return X


def band_snr(x: np.ndarray, box, lo: float, hi: float) -> float:
    P = common.power_db(x)
    P = 10 ** (P / 10)
    f = p1build.FREQS
    band = (f >= max(lo, 1)) & (f <= min(hi, 124))
    bp = P[band].mean(0)
    t = np.arange(P.shape[1]) * common.GRID_HOP_S
    inside = (t >= box.t0) & (t <= box.t1)
    outside = (t < box.t0 - 1) | (t > box.t1 + 1)
    if not inside.any() or outside.sum() < 20:
        return np.nan
    return float(10 * np.log10(bp[inside].mean() / max(np.median(bp[outside]), 1e-20)))


def fa(a) -> None:
    from . import adapters, represent
    X = fa_items(a)
    ad = adapters.load("nave", a.device, a.test)
    feats, stems, snrs = [], [], []
    timer = common.Timer("fa", 120)
    rows = list(X.itertuples())
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]
        audio = np.stack([represent.item_audio(r) for r in chunk])
        boxes = [represent.item_box(r) for r in chunk]
        pooled = represent.frame_pooled(ad, audio, boxes)
        feats.append(pooled["block4"])
        stems.append(pooled["stem"])
        snrs += [band_snr(x, b, r.low_frequency, r.high_frequency) for x, b, r in zip(audio, boxes, chunk)]
        timer.tick(min(i + a.batch, len(rows)), len(rows))
    Fb = np.concatenate(feats).astype(np.float64)
    X["snr_db"] = snrs
    isfa = X.kind.str.startswith("fa_").to_numpy()
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    Zs = (Fb - Fb[isfa].mean(0)) / np.maximum(Fb[isfa].std(0), 1e-8)
    pca = PCA(n_components=min(50, isfa.sum() - 1), random_state=a.seed).fit(Zs[isfa])
    Zp = pca.transform(Zs)
    km = KMeans(n_clusters=a.k, n_init=10, random_state=a.seed).fit(Zp[isfa])
    X["cluster"] = -1
    X.loc[isfa, "cluster"] = km.labels_
    xy = embed2d(Zp, a.seed)
    X["x"], X["y"] = xy[:, 0], xy[:, 1]
    reps = []
    for k in range(a.k):
        idx = np.nonzero(isfa)[0][km.labels_ == k]
        d = np.linalg.norm(Zp[idx] - km.cluster_centers_[k], axis=1)
        reps += [(k, int(X.item_id.iloc[j])) for j in idx[np.argsort(d)[:6]]]
    X["representative"] = X.item_id.isin([r for _, r in reps])
    common.ensure(OUT)
    thumbs = {}
    for _, iid in reps:
        r = X.set_index("item_id").loc[iid]
        thumbs[str(iid)] = thumb(r.split, r.dataset, r.filename, (r.start_s + r.end_s) / 2)
    np.savez_compressed(OUT / "fa.npz", **thumbs)
    common.save_table(X, "atlas_fa")
    C = cluster_summary(X)
    common.save_table(C, "atlas_fa_clusters")
    report_fa(X, C)


def cluster_summary(X: pd.DataFrame) -> pd.DataFrame:
    f = X[X.cluster >= 0]
    rows = []
    for k, g in f.groupby("cluster"):
        rows.append({"cluster": int(k), "n": len(g), **{f"share_{c}": float((g.cls == c).mean()) for c in CLASSES},
                     "share_background": float((g.kind == "fa_background").mean()),
                     "snr_median": float(g.snr_db.median()), "share_snr3": float((g.snr_db > 3).mean()),
                     "conf_median": float(g.conf.median()),
                     "sites": ", ".join(f"{s} {n}" for s, n in g.dataset.value_counts().items()),
                     "x": float(g.x.median()), "y": float(g.y.median())})
    return pd.DataFrame(rows)


def report_fa(X: pd.DataFrame, C: pd.DataFrame) -> None:
    pd.set_option("display.width", 220)
    bg = X[X.kind == "fa_background"]
    tag(f"W40: {len(bg)} background false alarms, band SNR above 3 dB for {(bg.snr_db > 3).mean():.0%} "
        f"(half or more registered); near_call {(X[X.kind == 'fa_near_call'].snr_db > 3).mean():.0%}; NAVE hits "
        f"{(X[X.kind == 'hit'].snr_db > 3).mean():.0%}")
    tag("W40 clusters:\n" + C.round(2).to_string(index=False))


# =============================================================================== W44 average clips

AVG_WIN_S = 3.0
AVG_FMAX = 80.0


def centred(split: str, site: str, filename: str, centre: float) -> np.ndarray:
    """Thumbnail 0 to AVG_FMAX Hz, minus its median (float32)."""
    P = thumb(split, site, filename, centre).astype(np.float32)
    nb = int(round(AVG_FMAX / 125 * (P.shape[0] - 1))) + 1
    P = P[:nb]
    return P - np.median(P)


def avg(a) -> None:
    X = common.load_table("atlas_fa")
    X = X[X.kind != "fa_near_call"].copy() if a.background_only else X.copy()
    X["group"] = np.where(X.kind == "hit", "hit", "false alarm")
    it = readout_items()
    neg = it[it.kind == "negative"]
    N = pd.DataFrame({"group": "random stretch", "kind": "negative", "dataset": neg.dataset, "split": neg.split,
                      "filename": neg.filename, "start_s": neg.start_s, "end_s": neg.end_s, "cls": neg.cls})
    A = pd.concat([X[["group", "kind", "dataset", "split", "filename", "start_s", "end_s", "cls"]], N],
                  ignore_index=True)
    if a.limit:
        A = A.groupby(["group", "cls"], group_keys=False).head(a.limit)
    maps = []
    timer = common.Timer("avg", 60)
    for i, r in enumerate(A.itertuples(), 1):
        maps.append(centred(r.split, r.dataset, r.filename, (r.start_s + r.end_s) / 2).astype(np.float16))
        timer.tick(i, len(A))
    M = np.stack(maps).astype(np.float32)
    n_t = M.shape[2]
    t = (np.arange(n_t) - (n_t - 1) / 2) * common.GRID_HOP_S
    win = np.abs(t) <= AVG_WIN_S
    scores = np.full(len(A), np.nan)
    out = {}
    for c in CLASSES:
        hit = np.nonzero(((A.group == "hit") & (A.cls == c)).to_numpy())[0]
        if len(hit) < 3:
            continue
        S = M[hit].sum(0)
        for j in np.nonzero((A.cls == c).to_numpy())[0]:
            T = (S - M[j]) / (len(hit) - 1) if j in set(hit) else S / len(hit)
            x, y = M[j][:, win].ravel(), T[:, win].ravel()
            scores[j] = float(np.corrcoef(x, y)[0, 1])
        for g in ("hit", "false alarm", "random stretch"):
            idx = np.nonzero(((A.group == g) & (A.cls == c)).to_numpy())[0]
            if len(idx):
                out[f"{g}|{c}"] = M[idx].mean(0)
                out[f"n|{g}|{c}"] = np.array(len(idx))
    A["template_score"] = scores
    common.ensure(OUT)
    np.savez_compressed(OUT / "avg.npz", **out)
    common.save_table(A, "atlas_avg")
    pd.set_option("display.width", 200)
    med = A.pivot_table(index="cls", columns="group", values="template_score", aggfunc="median")
    tag("W44, median template score:\n" + med.round(3).to_string())
    ok_a = (med["false alarm"] > med["random stretch"]).sum()
    nearer = (np.abs(med["false alarm"] - med["hit"]) < np.abs(med["false alarm"] - med["random stretch"])).sum()
    tag(f"W44: (a) false alarms above random stretches in {ok_a} of {len(med)} classes (all registered); "
        f"(b) nearer the hits in {nearer} of {len(med)} (two or more registered)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["paths", "heat", "units", "fa", "avg", "all"])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--fa-per-cell", type=int, default=400)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--limit", type=int, help="test: at most this many items per group and class (avg)")
    p.add_argument("--background-only", action="store_true", help="avg: leave out the near_call false alarms")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    fns = {"paths": paths_, "heat": heat, "units": units, "fa": fa, "avg": avg}
    for s in (["paths", "heat", "units", "fa", "avg"] if a.step == "all" else [a.step]):
        fns[s](a)


if __name__ == "__main__":
    main()
