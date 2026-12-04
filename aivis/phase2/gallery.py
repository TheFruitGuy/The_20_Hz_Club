"""Lab-style views of what the models learned (ai-interactions/preregistration.md W56 and W57, 28.11.2026).

    python -m aivis.phase2.gallery spray --device cuda   # W56: prediction strategies on D-calls, SpRAy (GPU)
    python -m aivis.phase2.gallery mosaic units          # W57: snippet mosaic and unit examples (reads audio)
    python -m aivis.phase2.gallery figures               # slides g1_mosaic, g2_strategies, g2t_*, g3_units
    python -m aivis.phase2.gallery video                 # the mosaic re-sorting itself from the stem to block 4

W56 (lecture 5 and lab 04, spectral relevance analysis, Lapuschkin et al. 2019). Up to 300 dev D-calls NAVE found,
spread over the sites; the W48 input gradient of each model's D score on a 20 s x 3 to 100 Hz window centred on the
call, smoothed (sigma 1 bin, 2 frames), cut to 24 x 40 cells and divided by its sum; spectral clustering on a
10-neighbour graph with k from the largest eigengap among 2 to 6. A chorus strategy is a cluster holding 15 % or more
of the calls whose mean map has its maximum between 22 and 30 Hz.

W57 (illustration). (1) 900 represent items (225 per call type, 225 call-free) put on a 30 x 30 grid where the W52
projection of a layer puts them (linear assignment on the distances), each cell an 8 s x 0 to 100 Hz spectrogram
tinted by its class; (2) the rank-0 unit per class of W47 next to the 9 readout items with the highest pooled
activation, taken in the direction the dream used (activation times the sign of the unit's output weight).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .. import paths
from . import common, lecture
from .common import CENTRE_S, CLASSES, GRID_FREQS, say

OUT = common.ROOT / "gallery"
MODELS3 = lecture.MODELS3
N_SPRAY, SIGMA, CELLS, NN, KS = 300, (1.0, 2.0), (24, 40), 10, (2, 3, 4, 5, 6)
F_LO, F_HI = 3.0, 100.0
CHORUS, MIN_SHARE = (22.0, 30.0), 0.15
N_MOSAIC, GRID_N, TILE_HALF_S, TILE_FMAX = 225, 30, 4.0, 100.0
N_TOP = 9
UNIT_DEPTH = {"nave": "block1", "whalevad": "lstm2"}
LETTERS = "ABCDEF"
SPRAY_COL = ["#1B9E77", "#7570B3", "#E7298A", "#1F78B4", "#66A61E", "#A6761D"]   # no orange: orange is saliency

FSEL = (GRID_FREQS >= F_LO) & (GRID_FREQS <= F_HI)
FREQS = GRID_FREQS[FSEL]
_H = int(round(lecture.WIN_S / common.GRID_HOP_S))
WIN_T = (np.arange(2 * _H + 1) - _H) * common.GRID_HOP_S
F_START = np.array([a[0] for a in np.array_split(np.arange(len(FREQS)), CELLS[0])])
T_START = np.array([a[0] for a in np.array_split(np.arange(len(WIN_T)), CELLS[1])])
CELL_HZ = np.add.reduceat(FREQS, F_START) / np.diff(np.r_[F_START, len(FREQS)])
CELL_S = np.add.reduceat(WIN_T, T_START) / np.diff(np.r_[T_START, len(WIN_T)])
TILE_F = GRID_FREQS <= TILE_FMAX


def tag(msg):
    say("gallery", msg)


# =============================================================================== W56 SpRAy

def spray_calls(n: int, seed: int) -> pd.DataFrame:
    """Up to n dev D-calls NAVE found, spread over the sites, that fit a 60 s clip with the call at 37.5 s."""
    from . import events
    W = common.load_table("labels_wide_loso", phase=1)
    W = W[W.cls == "d"].copy()
    durs = events.file_durations()
    W["centre"] = 0.5 * (W.start_s + W.end_s)
    fd = np.array([durs.get((d, f), 0.0) for d, f in zip(W.dataset, W.filename)])
    W = W[(W.centre - CENTRE_S >= 0) & (W.centre + CENTRE_S <= fd)].copy()
    for m in MODELS3:
        W[f"hit_{m}"] = W[f"hit_{m}"].fillna(False).astype(bool) if f"hit_{m}" in W else False
    found = W.hit_nave.to_numpy().copy()
    if found.sum() < 10:
        tag(f"only {found.sum()} D-calls found by NAVE, using all D-calls (test data)")
        found[:] = True
    W = W[found].sample(frac=1.0, random_state=seed)
    W = W.assign(k=W.groupby("dataset").cumcount()).sort_values("k", kind="stable").head(n)
    W["split"] = [paths.split_of_site(d) for d in W.dataset]
    return W.drop(columns="k").reset_index(drop=True)


def window_map(M: np.ndarray, box) -> np.ndarray | None:
    """The centred 20 s window of a map on the shared grid, smoothed, 3 to 100 Hz, divided by its sum."""
    from scipy.ndimage import gaussian_filter
    w = gaussian_filter(lecture.centred_window(np.nan_to_num(np.asarray(M, np.float64)), box), SIGMA)[FSEL]
    w = np.clip(w, 0, None)
    s = float(w.sum())
    return w / s if s > 0 else None


def to_cells(w: np.ndarray) -> np.ndarray:
    a = np.add.reduceat(np.add.reduceat(w, F_START, axis=0), T_START, axis=1)
    n = np.outer(np.diff(np.r_[F_START, w.shape[0]]), np.diff(np.r_[T_START, w.shape[1]]))
    c = a / n
    return c / c.sum()


def box_mask(box) -> np.ndarray:
    t0, t1 = box.t0 - box.centre, box.t1 - box.centre
    return np.outer((FREQS >= box.f0) & (FREQS <= box.f1), (WIN_T >= t0) & (WIN_T <= t1))


def chorus_level(S: np.ndarray, box) -> float:
    """Input level at 24 to 28 Hz over 18 to 22 and 30 to 34 Hz (dB), outside the call's time span."""
    out = (WIN_T < box.t0 - box.centre) | (WIN_T > box.t1 - box.centre)
    zb = (FREQS >= lecture.Z_BAND[0]) & (FREQS <= lecture.Z_BAND[1])
    side = ((FREQS >= 18) & (FREQS < 22)) | ((FREQS > 30) & (FREQS <= 34))
    return float(S[np.ix_(zb, out)].mean() - S[np.ix_(side, out)].mean())


def strategies(X: np.ndarray, seed: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Spectral clustering on the 10-neighbour graph, k from the largest eigengap; clusters ordered by size."""
    from scipy.sparse.csgraph import laplacian
    from sklearn.cluster import SpectralClustering
    from sklearn.neighbors import kneighbors_graph
    A = kneighbors_graph(X, min(NN, len(X) - 1), include_self=True)
    A = 0.5 * (A + A.T)
    ev = np.sort(np.linalg.eigvalsh(laplacian(A, normed=True).toarray()))
    ks = [k for k in KS if k < len(X)]
    k = ks[int(np.argmax([ev[k] - ev[k - 1] for k in ks]))]
    lab = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=seed).fit_predict(A)
    order = np.argsort(-np.bincount(lab, minlength=k), kind="stable")
    return k, np.argsort(order)[lab], ev[:8]


def spray(a) -> None:
    from . import adapters
    from .atlas import embed2d
    calls = spray_calls(N_SPRAY, a.seed)
    tag(f"W56: {len(calls)} D-calls NAVE found, {calls.dataset.nunique()} sites")
    ads = {m: adapters.load(m, a.device, test=(a.test and m == "yolo")) for m in MODELS3}
    n, nf, nt = len(calls), len(FREQS), len(WIN_T)
    spec = np.zeros((n, nf, nt), np.float32)
    full = {m: np.zeros((n, nf, nt), np.float32) for m in MODELS3}
    cells = {m: np.full((n, *CELLS), np.nan, np.float32) for m in MODELS3}
    boxes = np.zeros((n, 4), np.float32)
    rows = []
    timer = common.Timer("W56", 120)
    for i, r in enumerate(calls.itertuples()):
        x, box = lecture.label_clip(r)
        spec[i] = lecture.centred_window(common.power_db(x), box)[FSEL]
        bm = box_mask(box)
        zm = ((FREQS >= lecture.Z_BAND[0]) & (FREQS <= lecture.Z_BAND[1]))[:, None] & ~bm
        boxes[i] = [box.t0 - box.centre, box.t1 - box.centre, box.f0, box.f1]
        zin = chorus_level(spec[i], box)
        for m, ad in ads.items():
            M, _, s = (lecture.yolo_front_maps if m == "yolo" else lecture.frame_maps)(ad, x, box)
            w = window_map(M, box)
            row = {"i": i, "label_id": int(r.label_id), "model": m, "dataset": r.dataset, "snr_db": float(r.snr_db),
                   "duration": float(r.end_s - r.start_s), "score": float(s), "z_input_db": zin,
                   "hit_nave": bool(r.hit_nave), "hit_whalevad": bool(r.hit_whalevad), "hit_yolo": bool(r.hit_yolo),
                   "share_box": np.nan, "share_z": np.nan}
            if w is not None:
                full[m][i] = w * w.size
                cells[m][i] = to_cells(w)
                row.update(share_box=float(w[bm].sum()), share_z=float(w[zm].sum()))
            rows.append(row)
        timer.tick(i + 1, n)
    T = pd.DataFrame(rows)
    T["cluster"], T["x"], T["y"] = -1, np.nan, np.nan
    store = {"label_id": calls.label_id.to_numpy(), "dataset": calls.dataset.to_numpy().astype(str),
             "boxes": boxes, "spec": spec.astype(np.float16), "freqs": FREQS, "times": WIN_T,
             "cell_hz": CELL_HZ, "cell_s": CELL_S}
    crow = []
    for m in MODELS3:
        ok = ~np.isnan(cells[m]).any(axis=(1, 2))
        lab, xy = np.full(n, -1), np.full((n, 2), np.nan)
        store[f"{m}|full"] = full[m].astype(np.float16)
        store[f"{m}|cells"] = cells[m]
        if ok.sum() < 8:
            tag(f"W56 {m}: only {ok.sum()} usable maps, not clustered")
            store[f"{m}|cluster"], store[f"{m}|xy"] = lab, xy
            continue
        X = cells[m][ok].reshape(int(ok.sum()), -1)
        k, lb, ev = strategies(X, a.seed)
        lab[ok] = lb
        xy[ok] = embed2d(X, a.seed)
        idx = T.index[T.model == m]
        T.loc[idx, "cluster"], T.loc[idx, "x"], T.loc[idx, "y"] = lab, xy[:, 0], xy[:, 1]
        store[f"{m}|cluster"], store[f"{m}|xy"], store[f"{m}|eig"] = lab, xy, ev
        Tm = T.loc[idx].reset_index(drop=True)
        for c in range(k):
            sel = lab == c
            mc = cells[m][sel].mean(0)
            fi, ti = np.unravel_index(int(np.argmax(mc)), mc.shape)
            mf = full[m][sel].mean(0)
            ff, tf = np.unravel_index(int(np.argmax(mf)), mf.shape)
            g = Tm[sel]
            inbox = [(b[0] <= CELL_S[ti] <= b[1]) and (b[2] <= CELL_HZ[fi] <= b[3]) for b in boxes[sel]]
            site = g.dataset.value_counts()
            d = ((cells[m][sel] - mc) ** 2).sum(axis=(1, 2))
            store[f"{m}|mean|{c}"] = mf.astype(np.float32)
            store[f"{m}|spec|{c}"] = spec[sel].mean(0).astype(np.float32)
            store[f"{m}|ex|{c}"] = np.nonzero(sel)[0][np.argsort(d)[:4]]
            crow.append({"model": m, "k": k, "cluster": LETTERS[c], "n": int(sel.sum()), "share": float(sel.sum() / ok.sum()),
                         "peak_hz": float(CELL_HZ[fi]), "peak_s": float(CELL_S[ti]),
                         "chorus": bool(CHORUS[0] <= CELL_HZ[fi] <= CHORUS[1]),
                         "peak_hz_full": float(FREQS[ff]), "peak_s_full": float(WIN_T[tf]),
                         "peak_in_box": float(np.mean(inbox)), "share_box": float(g.share_box.median()),
                         "share_z": float(g.share_z.median()), "z_input_db": float(g.z_input_db.median()),
                         "snr_db": float(g.snr_db.median()), "duration": float(g.duration.median()),
                         "top_site": site.index[0], "top_site_share": float(site.iloc[0] / len(g)),
                         "n_sites": int(len(site)), "hit_whalevad": float(g.hit_whalevad.mean()),
                         "hit_yolo": float(g.hit_yolo.mean()), "eigengap": float(ev[k] - ev[k - 1])})
    common.ensure(OUT)
    np.savez_compressed(OUT / "spray.npz", **store)
    C = pd.DataFrame(crow)
    common.save_table(T, "gallery_spray")
    common.save_table(C, "gallery_spray_clusters")
    report_spray(T, C)


def report_spray(T: pd.DataFrame, C: pd.DataFrame) -> None:
    from sklearn.metrics import adjusted_rand_score
    pd.set_option("display.width", 220)
    if C.empty:
        tag("W56: no clusters")
        return
    cols = ["model", "k", "cluster", "n", "share", "peak_hz", "peak_s", "chorus", "peak_hz_full", "peak_in_box",
            "share_box", "share_z", "z_input_db", "snr_db", "duration", "top_site", "top_site_share", "hit_whalevad",
            "hit_yolo"]
    tag("W56 clusters:\n" + C[cols].round(2).to_string(index=False))

    def big_chorus(m):
        g = C[C.model == m]
        return g[(g.share >= MIN_SHARE) & g.chorus]
    for m in MODELS3:
        g = C[C.model == m]
        if g.empty:
            continue
        b = big_chorus(m)
        tag(f"W56 {m}: k {int(g.k.iloc[0])}; clusters of 15 % or more peaking at 22 to 30 Hz: "
            f"{', '.join(f'{r.cluster} ({r.share:.0%}, {r.peak_hz:.0f} Hz)' for r in b.itertuples()) or 'none'}")
    if "nave" in set(C.model):
        ok = int(C[C.model == "nave"].k.iloc[0]) >= 2 and len(big_chorus("nave")) > 0
        tag(f"W56 (a) NAVE k >= 2 and a chorus cluster of 15 % or more: {'supported' if ok else 'refuted'}")
    if "yolo" in set(C.model):
        tag(f"W56 (b) YOLO without such a cluster: {'supported' if big_chorus('yolo').empty else 'not supported'}")
    P = T[T.cluster >= 0].pivot(index="i", columns="model", values="cluster").dropna()
    for u in range(3):
        for v in range(u + 1, 3):
            mu, mv = MODELS3[u], MODELS3[v]
            if {mu, mv} <= set(P.columns):
                tag(f"W56 exploratory: adjusted Rand index {mu} vs {mv} clusters {adjusted_rand_score(P[mu], P[mv]):.2f}")


# =============================================================================== W57 mosaic and units

def to_grid(xy: np.ndarray, n: int) -> np.ndarray:
    """Cell index (row * n + col, row 0 at the bottom) of each point; linear assignment on squared distances."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    lo, hi = np.percentile(xy, [1, 99], axis=0)
    u = np.clip((xy - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
    k = np.arange(n * n)
    g = (np.stack([k % n, k // n], 1) + 0.5) / n
    r, c = linear_sum_assignment(cdist(u, g, "sqeuclidean"))
    cell = np.empty(len(xy), int)
    cell[r] = c
    return cell


def tile(split: str, site: str, filename: str, centre: float) -> np.ndarray:
    from .atlas import thumb
    P = thumb(split, site, filename, centre)
    c, h = P.shape[1] // 2, int(round(TILE_HALF_S / common.GRID_HOP_S))
    return P[TILE_F, c - h:c + h + 1]


def spread_pick(D: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    D = D.sample(frac=1.0, random_state=seed)
    return D.assign(k=D.groupby("dataset").cumcount()).sort_values("k", kind="stable").head(n)


def mosaic(a) -> None:
    f, d = common.ROOT / "represent" / "items.parquet", lecture.OUT / "depth.npz"
    if not f.exists() or not d.exists():
        tag(f"W57 mosaic skipped: {f} or {d} missing")
        return
    it = pd.read_parquet(f)
    it = it.set_index("item_id") if "item_id" in it.columns else it
    z = np.load(d, allow_pickle=True)
    P = common.load_table("represent_proj")
    ids = np.sort(P[P.model == "nave"].item_id.unique())
    meta = it.reindex(ids)
    grp = np.where(meta.kind.to_numpy() == "label", meta.cls.fillna("").astype(str).to_numpy(), "background")
    parts = []
    for g in (*CLASSES, "background"):
        D = meta[grp == g].assign(pos=np.nonzero(grp == g)[0])
        parts.append(spread_pick(D, N_MOSAIC, a.seed))
    S = pd.concat(parts)
    pos = S.pos.to_numpy()
    n = GRID_N if len(S) >= GRID_N ** 2 else int(np.ceil(np.sqrt(len(S))))
    hit = S["hit_nave"].fillna(False).astype(bool).to_numpy() if "hit_nave" in S else np.ones(len(S), bool)
    store = {"item_id": ids[pos], "group": grp[pos].astype(str), "fine": S.fine.fillna("").astype(str).to_numpy(),
             "dataset": S.dataset.astype(str).to_numpy(), "hit_nave": hit | (grp[pos] == "background"),
             "snr_db": S.snr_db.to_numpy(np.float32), "grid": np.array(n)}
    for m in ("nave", "whalevad", "yolo"):
        if f"{m}|xy" not in z.files:
            continue
        mids = np.sort(P[P.model == m].item_id.unique())
        j = np.searchsorted(mids, ids[pos])
        if np.any(j >= len(mids)) or np.any(mids[np.minimum(j, len(mids) - 1)] != ids[pos]):
            tag(f"W57 mosaic: {m} lacks some items, skipped")
            continue
        ds = [str(x) for x in z[f"{m}|depths"]]
        store[f"{m}|depths"] = np.array(ds)
        for k, dname in enumerate(ds):
            store[f"{m}|{dname}"] = to_grid(z[f"{m}|xy"][k][j], n)
    thumbs = []
    timer = common.Timer("W57 mosaic", 120)
    for k, r in enumerate(S.itertuples()):
        thumbs.append(tile(r.split, r.dataset, r.filename, 0.5 * (r.start_s + r.end_s)))
        timer.tick(k + 1, len(S))
    store["thumbs"] = np.stack(thumbs).astype(np.float16)
    common.ensure(OUT)
    np.savez_compressed(OUT / "mosaic.npz", **store)
    tag(f"W57 mosaic: {len(S)} items ({pd.Series(store['group']).value_counts().to_dict()}), grid {n} x {n}, "
        f"{int((~store['hit_nave']).sum())} calls NAVE missed -> {OUT / 'mosaic.npz'}")


def units(a) -> None:
    from .atlas import readout_feats, readout_items
    uf = common.ROOT / "neurons" / "units.parquet"
    if not uf.exists():
        tag(f"W57 units skipped: {uf} missing")
        return
    U = pd.read_parquet(uf)
    U = U[U["rank"] == 0]
    it = readout_items().set_index("item_id")
    store, rows = {}, []
    for m, depth in UNIT_DEPTH.items():
        F = readout_feats(m)
        if F is None or depth not in F["depths"]:
            tag(f"W57 units: no {depth} features of {m}")
            continue
        X, ids = F[depth], F["item_id"]
        for r in U[U.model == m].itertuples():
            v = X[:, int(r.unit)] * float(r.sign)
            top = np.argsort(-v)[:N_TOP]
            th, types = [], []
            for rank, k in enumerate(top):
                q = it.loc[ids[k]]
                th.append(tile(q.split, q.dataset, q.filename, 0.5 * (q.start_s + q.end_s)))
                types.append(str(q.type))
                rows.append({"model": m, "cls": r.cls, "unit": int(r.unit), "name": r.name, "sign": float(r.sign),
                             "rank": rank, "item_id": int(ids[k]), "type": str(q.type), "dataset": q.dataset,
                             "activation": float(v[k])})
            key = f"{m}|{r.cls}"
            store[f"{key}|thumbs"] = np.stack(th).astype(np.float16)
            store[f"{key}|type"] = np.array(types)
            store[f"{key}|name"] = np.array(r.name)
    if not rows:
        tag("W57 units: nothing to show")
        return
    common.ensure(OUT)
    np.savez_compressed(OUT / "units.npz", **store)
    R = pd.DataFrame(rows)
    common.save_table(R, "gallery_units")
    from .atlas import TYPE_CLASS
    for (m, c), g in R.groupby(["model", "cls"]):
        own = sum(TYPE_CLASS.get(t) == c for t in g.type)
        tag(f"W57 {m} {c} unit {g.name.iloc[0]}: top {len(g)} are {', '.join(g.type)} ({own} of own class)")


# =============================================================================== figures

def _style():
    from . import slides
    return slides


def tile_rgb(P: np.ndarray, ink: str, px: int, missed: bool = False, gamma: float = 0.85) -> np.ndarray:
    """A spectrogram tile as RGB on white, louder = more of the class ink; missed calls get a dark corner."""
    from matplotlib.colors import to_rgb
    from PIL import Image
    P = np.asarray(P, np.float32)
    lo, hi = np.percentile(P, [40, 99.7])
    v = np.clip((P - lo) / max(hi - lo, 1e-6), 0, 1) ** gamma
    v = np.asarray(Image.fromarray((v[::-1] * 255).astype(np.uint8)).resize((px, px), Image.BILINEAR), np.float32) / 255
    rgb = 1 - v[..., None] * (1 - np.array(to_rgb(ink)))[None, None]
    if missed:
        m = max(px // 3, 4)
        i, j = np.mgrid[:m, :m]
        tri = j >= i
        rgb[:m, px - m:][tri] = np.array(to_rgb("#1F2327"))
    return rgb


INKS = {"bmabz": "#2E7D32", "d": "#C62828", "bp": "#3F51B5", "background": "#9AA3AA"}


def mosaic_canvas(tiles: list, cells: np.ndarray, n: int, px: int, gap: int, order=None) -> np.ndarray:
    S = n * px
    img = np.full((S, S, 3), 0.93, np.float32)
    s = px - gap
    for k in (order if order is not None else range(len(tiles))):
        c = int(cells[k])
        x0, y0 = (c % n) * px + gap // 2, (n - 1 - c // n) * px + gap // 2
        img[y0:y0 + s, x0:x0 + s] = tiles[k]
    return img


def mosaic_stats(z, cells: np.ndarray, n: int) -> dict:
    """Descriptive: for calls NAVE missed and found, the share of their 8 grid neighbours that are no-call snippets."""
    grp, hit = z["group"].astype(str), z["hit_nave"].astype(bool)
    at = np.full((n, n), "", object)
    for g, c in zip(grp, cells):
        at[c // n, c % n] = g
    out = {}
    for name, sel in (("missed", (grp != "background") & ~hit), ("found", (grp != "background") & hit)):
        sh = []
        for c in cells[sel]:
            r0, c0 = c // n, c % n
            nb = [at[r, q] for r in range(r0 - 1, r0 + 2) for q in range(c0 - 1, c0 + 2)
                  if (r, q) != (r0, c0) and 0 <= r < n and 0 <= q < n and at[r, q] != ""]
            if nb:
                sh.append(np.mean([b == "background" for b in nb]))
        out[name] = (float(np.mean(sh)) if sh else np.nan, int(sel.sum()))
    return out


def best_window(mask: np.ndarray, cells: np.ndarray, n: int, w: int, avoid=None) -> tuple[int, int]:
    G = np.zeros((n, n))
    for c in cells[mask]:
        G[c // n, c % n] += 1
    best, arg = -1, (0, 0)
    for r in range(n - w + 1):
        for q in range(n - w + 1):
            if avoid is not None and abs(r - avoid[0]) < w and abs(q - avoid[1]) < w:
                continue
            v = G[r:r + w, q:q + w].sum()
            if v > best:
                best, arg = v, (r, q)
    return arg


def fig_mosaic(model: str = "nave") -> None:
    f = OUT / "mosaic.npz"
    if not f.exists():
        return
    sl = _style()
    plt = sl.plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    z = np.load(f, allow_pickle=True)
    if f"{model}|depths" not in z.files:
        return
    ds = [str(d) for d in z[f"{model}|depths"]]
    first, last = ds[0], ds[-1]
    n = int(z["grid"])
    grp, hit = z["group"].astype(str), z["hit_nave"].astype(bool)
    missed = (grp != "background") & ~hit & (model == "nave")
    px, gap = 40, 3
    tiles = [tile_rgb(t, INKS.get(g, INKS["background"]), px - gap, bool(mi)) for t, g, mi in zip(z["thumbs"], grp, missed)]
    T = sl.table("lecture_depth")
    sil = T[T.model == model].set_index("depth").silhouette if T is not None else None
    fig = plt.figure(figsize=(18, 8.8))
    axA = fig.add_axes([0.01, 0.13, 0.37, 0.74])
    axB = fig.add_axes([0.405, 0.13, 0.37, 0.74])
    za = fig.add_axes([0.80, 0.55, 0.19, 0.33])
    zb = fig.add_axes([0.80, 0.16, 0.19, 0.33])
    names = {first: "first layer" if model == "nave" else "early layer", last: "last layer"}
    for ax, dname in ((axA, first), (axB, last)):
        img = mosaic_canvas(tiles, z[f"{model}|{dname}"], n, px, gap)
        ax.imshow(img, extent=[0, n, 0, n], interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{sl.MODEL_NAMES[model]} {names[dname]} ({sl.DEPTH_NAMES.get(dname, dname)})", fontsize=17,
                     loc="left", color=sl.INK, pad=30)
        if sil is not None and dname in sil.index:
            ax.text(0, 1.012, f"call types apart (W52 silhouette): {float(sil.loc[dname]):.2f}", fontsize=13,
                    color=sl.GREY, va="bottom", transform=ax.transAxes)
    cells = z[f"{model}|{last}"]
    for g, word in (("bmabz", "Z-calls"), ("d", "D-calls"), ("bp", "fin pulses"), ("background", "no call")):
        k = cells[grp == g]
        if len(k) == 0:
            continue
        cx, cy = np.median(k % n) + 0.5, np.median(k // n) + 0.5
        axB.text(cx, cy, word, ha="center", va="center", fontsize=15, fontweight="bold",
                 color=INKS[g] if g != "background" else sl.GREY,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.88))
    w = 5 if n >= 10 else max(2, n // 3)
    ra = best_window((grp == "d") & hit, cells, n, w)
    if model == "nave":
        rb, tb = best_window(missed, cells, n, w, avoid=ra), "where most missed calls sit"
    else:
        rb, tb = best_window(grp == "bmabz", cells, n, w, avoid=ra), "inside the Z-call area"
    for zx, (r0, q0), lab, txt in ((za, ra, "a", "inside the D-call area"), (zb, rb, "b", tb)):
        axB.add_patch(Rectangle((q0, r0), w, w, fill=False, ec=sl.INK, lw=2.2))
        axB.text(q0 + w + 0.2, r0 + w - 0.2, lab, fontsize=16, fontweight="bold", color=sl.INK, va="top")
        sel = [k for k, c in enumerate(cells) if r0 <= c // n < r0 + w and q0 <= c % n < q0 + w]
        big = 96
        tz = {k: tile_rgb(z["thumbs"][k], INKS.get(grp[k], INKS["background"]), big - 6, bool(missed[k])) for k in sel}
        canvas = np.full((w * big, w * big, 3), 0.93, np.float32)
        for k in sel:
            c = int(cells[k])
            q, r = c % n - q0, c // n - r0
            y0, x0 = (w - 1 - r) * big + 3, q * big + 3
            canvas[y0:y0 + big - 6, x0:x0 + big - 6] = tz[k]
        zx.imshow(canvas, interpolation="bilinear")
        zx.set_xticks([])
        zx.set_yticks([])
        zx.grid(False)
        zx.set_title(f"{lab}  {txt}", fontsize=13, loc="left", color=sl.INK)
    st = mosaic_stats(z, cells, n)
    (mm, nm), (mf, _) = st["missed"], st["found"]
    if model == "nave" and nm and np.isfinite(mm):
        zb.text(0, -0.04, f"calls NAVE missed: {mm:.0%} of their\ngrid neighbours are no-call snippets\n"
                f"(calls it found: {mf:.0%})", fontsize=12, color=sl.INK, va="top", transform=zb.transAxes,
                linespacing=1.35)
    handles = [Line2D([], [], ls="", marker="s", ms=13, color=INKS[g], label=w_)
               for g, w_ in (("bmabz", "Z-call"), ("d", "D-call"), ("bp", "fin pulse"), ("background", "no call"))]
    if model == "nave":
        handles.append(Line2D([], [], ls="", marker=(3, 0, -90), ms=11, color=sl.INK, label="call NAVE missed"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.005, 0.015), ncol=5, fontsize=13,
               handletextpad=0.3, columnspacing=1.4)
    fig.text(0.44, 0.03, f"{len(grp)} real 8 s snippets (0 to 100 Hz), each placed where the layer puts it\n"
             "(UMAP, snapped to a grid). The same snippets in both maps.", fontsize=12, color=sl.GREY,
             linespacing=1.4)
    sl.save(fig, f"g1_mosaic{'' if model == 'nave' else '_' + model}")


def strategy_name(r) -> str:
    if r.chorus:
        return "the Z chorus band"
    if r.peak_in_box >= 0.5:
        return "the call itself"
    if abs(r.peak_s) > 2:
        return f"{abs(r.peak_s):.0f} s {'after' if r.peak_s > 0 else 'before'} the call"
    return f"near the call, {r.peak_hz:.0f} Hz"


def mean_panel(sl, ax, Sp, Mp, box, colour, title=None, sub=None, ring=11):
    from matplotlib.patches import Rectangle
    from scipy.ndimage import gaussian_filter
    ext = [WIN_T[0], WIN_T[-1], FREQS[0], FREQS[-1]]
    lo, hi = np.percentile(Sp, [35, 99.7])
    ax.imshow(Sp, origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi, extent=ext)
    Ms = gaussian_filter(np.asarray(Mp, np.float64), (0.8, 1.5))
    ax.imshow(Ms, origin="lower", aspect="auto", cmap=sl.SAL_CMAP, vmin=np.percentile(Ms, 80),
              vmax=np.percentile(Ms, 99.8), extent=ext)
    if box is not None:
        ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fill=False, ec=sl.INK, lw=1.1,
                               ls=(0, (3, 2))))
    fi, ti = np.unravel_index(int(np.argmax(Ms)), Ms.shape)
    ax.plot(WIN_T[ti], FREQS[fi], marker="o", ms=ring, mfc="none", mec=colour, mew=2.2 if ring > 8 else 1.4)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(colour)
        sp.set_linewidth(2.2)
    sl.z_marks(ax, ext[0], ext[1])
    if title:
        ax.set_title(title, fontsize=13, color=colour, fontweight="bold", loc="left", pad=3)
    if sub:
        ax.text(0.5, 0.97, sub, transform=ax.transAxes, ha="center", va="top", fontsize=11, color=sl.INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


def spray_scatter(sl, ax, xy, lab, k, s=18):
    ok = lab >= 0
    ax.scatter(xy[~ok, 0], xy[~ok, 1], s=s * 0.5, color=sl.PALE, lw=0)
    for c in range(k):
        q = lab == c
        ax.scatter(xy[q, 0], xy[q, 1], s=s, color=SPRAY_COL[c], alpha=0.75, lw=0)
        ax.text(*np.median(xy[q], 0), LETTERS[c], fontsize=15, fontweight="bold", color=SPRAY_COL[c],
                ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=SPRAY_COL[c], lw=1.5))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(sl.PALE)


def fig_strategies() -> None:
    f = OUT / "spray.npz"
    sl = _style()
    C = sl.table("gallery_spray_clusters")
    if not f.exists() or C is None or C.empty:
        return
    plt = sl.plt
    z = np.load(f, allow_pickle=True)
    models = [m for m in MODELS3 if m in set(C.model)]
    kmax = int(C.k.max())
    box = np.median(z["boxes"], 0)
    fig, axs = plt.subplots(len(models), 1 + kmax, figsize=(4 + 3.0 * kmax, 3.1 * len(models) + 0.9), squeeze=False,
                            gridspec_kw={"wspace": 0.08, "hspace": 0.42, "width_ratios": [1.15] + [1] * kmax})
    for i, m in enumerate(models):
        Cm = C[C.model == m].sort_values("cluster").reset_index(drop=True)
        k = int(Cm.k.iloc[0])
        spray_scatter(sl, axs[i, 0], z[f"{m}|xy"], z[f"{m}|cluster"], k, s=10)
        axs[i, 0].set_ylabel(sl.MODEL_NAMES[m], fontsize=16, color=sl.COLOURS[m], fontweight="bold")
        if i == 0:
            axs[i, 0].set_title("D-calls by explanation", fontsize=13, loc="left")
        for j in range(kmax):
            ax = axs[i, 1 + j]
            if j >= k:
                ax.axis("off")
                continue
            r = Cm.iloc[j]
            col = SPRAY_COL[j]
            mean_panel(sl, ax, z[f"{m}|spec|{j}"], z[f"{m}|mean|{j}"], box, col,
                       f"{r.cluster}  {r.share:.0%} of calls", strategy_name(r))
            if r.chorus and r.share >= MIN_SHARE:
                ax.text(0.98, 0.04, "chorus strategy", transform=ax.transAxes, ha="right", va="bottom", fontsize=11,
                        color="white", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc=sl.ORANGE, ec="none"))
    fig.text(0.01, 0.005, "Each panel: the calls of one cluster, average spectrogram (grey, 20 s x 3 to 100 Hz) with "
             "their average saliency (orange) and its maximum (ring).\nDashed box: median call; orange ticks: 26 Hz. "
             "Clusters from spectral clustering of the saliency maps (SpRAy).", fontsize=11, color=sl.GREY,
             linespacing=1.4)
    sl.save(fig, "g2_strategies")


def fig_strategies_talk(m: str = "nave") -> None:
    f = OUT / "spray.npz"
    sl = _style()
    C = sl.table("gallery_spray_clusters")
    if not f.exists() or C is None or m not in set(C.model):
        return
    plt = sl.plt
    from matplotlib.patches import ConnectionPatch
    z = np.load(f, allow_pickle=True)
    Cm = C[C.model == m].sort_values("cluster").reset_index(drop=True)
    k = int(Cm.k.iloc[0])
    xy, lab = z[f"{m}|xy"], z[f"{m}|cluster"]
    box = np.median(z["boxes"], 0)
    fig = plt.figure(figsize=(18, 8.6))
    ax = fig.add_axes([0.345, 0.1, 0.31, 0.8])
    spray_scatter(sl, ax, xy, lab, k, s=30)
    ax.set_title(f"{sl.MODEL_NAMES[m]}: {int((lab >= 0).sum())} D-calls it found, placed by their explanation",
                 fontsize=14, loc="center", color=sl.INK)
    nl = int(np.ceil(k / 2))
    slots = [("l", r) for r in range(nl)] + [("r", r) for r in range(k - nl)]
    gap = 0.07
    hs = min(0.62, (0.80 - (nl - 1) * gap) / nl)
    for j, (side, rr) in enumerate(slots):
        r = Cm.iloc[j]
        col = SPRAY_COL[j]
        n_side = nl if side == "l" else k - nl
        y1 = 0.51 + 0.5 * (n_side * hs + (n_side - 1) * gap) - rr * (hs + gap)
        h1, h2 = 0.6 * hs, 0.32 * hs
        x0 = 0.03 if side == "l" else 0.69
        pa = fig.add_axes([x0, y1 - h1, 0.28, h1])
        ex = [int(e) for e in z[f"{m}|ex|{j}"][:3]] if f"{m}|ex|{j}" in z.files else []
        for e_i, e in enumerate(ex):
            eb = fig.add_axes([x0 + e_i * 0.28 / 3 + 0.003, y1 - hs, 0.28 / 3 - 0.006, h2])
            mean_panel(sl, eb, z["spec"][e].astype(np.float32), z[f"{m}|full"][e].astype(np.float32),
                       z["boxes"][e], col, ring=6)
            for sp in eb.spines.values():
                sp.set_linewidth(1.2)
        if ex:
            fig.text(x0, y1 - hs - 0.004, "three typical calls of the cluster", fontsize=10, color=sl.GREY, va="top")
        mean_panel(sl, pa, z[f"{m}|spec|{j}"], z[f"{m}|mean|{j}"], box, col,
                   f"{r.cluster}  {r.share:.0%}: looks at {strategy_name(r)}")
        pa.text(0.01, 0.03, f"{r.n} calls, SNR {r.snr_db:.0f} dB, 26 Hz band {r.z_input_db:+.1f} dB; top site "
                f"{r.top_site} ({r.top_site_share:.0%})", transform=pa.transAxes, fontsize=10, color=sl.INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        if r.chorus and r.share >= MIN_SHARE:
            pa.text(0.99, 0.97, "chorus strategy", transform=pa.transAxes, ha="right", va="top", fontsize=11,
                    color="white", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc=sl.ORANGE, ec="none"))
        q = lab == j
        cx, cy = np.median(xy[q], 0)
        con = ConnectionPatch(xyA=(1.0 if side == "l" else 0.0, 0.5), coordsA=pa.transAxes, xyB=(cx, cy),
                              coordsB=ax.transData, color=col, lw=1.6, alpha=0.8)
        fig.add_artist(con)
    fig.text(0.5, 0.03, "SpRAy (lab 04): saliency maps of each D-call clustered; panels show each cluster's average "
             "spectrogram (grey) and average saliency (orange). Orange ticks: 26 Hz, the Z-call pitch.",
             fontsize=11, color=sl.GREY, ha="center")
    sl.save(fig, f"g2t_strategies_{m}")


def fig_units() -> None:
    f, fd = OUT / "units.npz", common.ROOT / "neurons" / "dream.npz"
    if not f.exists() or not fd.exists():
        return
    sl = _style()
    plt = sl.plt
    from .atlas import TYPE_CLASS
    zu, zd = np.load(f, allow_pickle=True), np.load(fd)
    models = [m for m in ("nave", "whalevad") if any(k.startswith(f"{m}|") for k in zu.files)]
    layer = {"nave": "block 1 channel", "whalevad": "memory unit"}
    fig = plt.figure(figsize=(19, 4.6 * len(models) + 0.7))
    outer = fig.add_gridspec(len(models), 3, wspace=0.10, hspace=0.42, left=0.07, right=0.995, top=0.9, bottom=0.07)

    def spec(ax, P, frame, lw, pct=(40, 99.7)):
        P = np.asarray(P, np.float32)
        lo, hi = np.percentile(P, pct)
        ax.imshow(P, origin="lower", aspect="auto", cmap="Greys", vmin=lo, vmax=hi,
                  extent=[-TILE_HALF_S, TILE_HALF_S, 0, TILE_FMAX])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(frame)
            sp.set_linewidth(lw)
    for i, m in enumerate(models):
        for j, c in enumerate(CLASSES):
            key = f"{m}|{c}"
            if f"{key}|thumbs" not in zu.files:
                continue
            name = str(zu[f"{key}|name"])
            inner = outer[i, j].subgridspec(3, 5, wspace=0.06, hspace=0.08)
            axd = fig.add_subplot(inner[:, :2])
            wk = f"wave|{m}|unit {c} {name}"
            if wk in zd.files:
                P = common.power_db(np.asarray(zd[wk], np.float64))
                t = (np.arange(P.shape[1]) - (P.shape[1] - 1) / 2) * common.GRID_HOP_S
                spec(axd, P[np.ix_(TILE_F, np.abs(t) <= TILE_HALF_S + 1e-9)], sl.COLOURS[m], 3, (45, 99.7))
                sl.z_marks(axd, -TILE_HALF_S, TILE_HALF_S)
            else:
                axd.axis("off")
            axd.set_title("its dream", fontsize=12, color=sl.COLOURS[m], fontweight="bold", loc="left", pad=3)
            if j == 0:
                axd.set_yticks([0, 25, 50, 75, 100])
                axd.set_ylabel("Hz", fontsize=11)
            types = [str(t) for t in zu[f"{key}|type"]]
            for k, (th, ty) in enumerate(zip(zu[f"{key}|thumbs"], types)):
                ax = fig.add_subplot(inner[k // 3, 2 + k % 3])
                cc = TYPE_CLASS.get(ty, "noise")
                spec(ax, th, sl.CLASS_COL.get(cc, sl.GREY), 2.2)
                ax.text(0.03, 0.95, sl.FINE_NAME.get(ty, ty), transform=ax.transAxes, fontsize=9, va="top",
                        color=sl.CLASS_COL.get(cc, sl.GREY), fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
                if k == 1:
                    own = sum(TYPE_CLASS.get(t) == c for t in types)
                    ax.set_title(f"top {len(types)} real snippets: {own} {sl.CLASS_SHORT[c]}", fontsize=12,
                                 color=sl.INK, loc="center", pad=3)
            box = outer[i, j].get_position(fig)
            fig.text(box.x0, box.y1 + 0.035, f"{sl.CLASS_SHORT[c]} neuron ({layer[m]} {name.split()[-1]})",
                     fontsize=15, fontweight="bold", color=sl.CLASS_COL[c])
        box = outer[i, 0].get_position(fig)
        fig.text(0.012, 0.5 * (box.y0 + box.y1), sl.MODEL_NAMES[m], rotation=90, fontsize=18, fontweight="bold",
                 color=sl.COLOURS[m], va="center")
    fig.text(0.07, 0.01, "Left of each pair: the sound the neuron was optimised to fire on (W47). Right: the 9 dev "
             "snippets it fires on most (8 s, 0 to 100 Hz). Orange ticks: 26 Hz.", fontsize=12, color=sl.GREY)
    sl.save(fig, "g3_units")


def figures(a=None) -> None:
    fig_mosaic("nave")
    fig_mosaic("yolo")
    fig_strategies()
    for m in MODELS3:
        fig_strategies_talk(m)
    fig_units()


# =============================================================================== video

def video(a=None, model: str = "nave") -> None:
    import shutil
    f = OUT / "mosaic.npz"
    if not f.exists():
        return
    sl = _style()
    plt = sl.plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D
    z = np.load(f, allow_pickle=True)
    if f"{model}|depths" not in z.files:
        return
    ds = [str(d) for d in z[f"{model}|depths"]]
    n = int(z["grid"])
    grp, hit = z["group"].astype(str), z["hit_nave"].astype(bool)
    missed = (grp != "background") & ~hit
    px, gap = 24, 2
    tiles = [tile_rgb(t, INKS.get(g, INKS["background"]), px - gap, bool(mi)) for t, g, mi in zip(z["thumbs"], grp, missed)]
    order = np.r_[np.nonzero(grp == "background")[0], np.nonzero(grp != "background")[0]]
    pos = [np.stack([z[f"{model}|{d}"] % n, n - 1 - z[f"{model}|{d}"] // n], 1).astype(float) for d in ds]
    T = sl.table("lecture_depth")
    sil = T[T.model == model].set_index("depth").silhouette if T is not None else None
    hold, steps = 22, 40
    plan = []
    for j in range(len(ds)):
        plan += [(j, 0.0)] * hold
        if j < len(ds) - 1:
            plan += [(j, (s + 1) / steps) for s in range(steps)]
    plan += [(len(ds) - 1, 0.0)] * hold
    S = n * px
    fig = plt.figure(figsize=(12.8, 7.2))
    ax = fig.add_axes([0.45, 0.04, 0.92 * 7.2 / 12.8, 0.92])
    im = ax.imshow(np.ones((S, S, 3)), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    title = fig.text(0.03, 0.88, "", fontsize=24, fontweight="bold", color=sl.COLOURS[model])
    sub = fig.text(0.03, 0.80, "", fontsize=17, color=sl.INK)
    fig.text(0.03, 0.66, f"{len(grp)} real 8 s snippets,\nplaced where each layer\nputs them", fontsize=14,
             color=sl.GREY, linespacing=1.4)
    handles = [Line2D([], [], ls="", marker="s", ms=14, color=INKS[g], label=w_)
               for g, w_ in (("bmabz", "Z-call"), ("d", "D-call"), ("bp", "fin pulse"), ("background", "no call"))]
    handles.append(Line2D([], [], ls="", marker=(3, 0, -90), ms=12, color=sl.INK, label="call NAVE missed"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.06), fontsize=14, labelspacing=0.8)

    def frame(i):
        j, a_ = plan[min(i, len(plan) - 1)]
        e = a_ * a_ * (3 - 2 * a_)
        P = pos[j] if a_ == 0 else (1 - e) * pos[j] + e * pos[j + 1]
        img = np.full((S, S, 3), 0.93, np.float32)
        s = px - gap
        for k in order:
            x0 = int(round(P[k, 0] * px)) + gap // 2
            y0 = int(round(P[k, 1] * px)) + gap // 2
            img[y0:y0 + s, x0:x0 + s] = tiles[k]
        im.set_data(img)
        kk = j if a_ < 0.5 else j + 1
        title.set_text(f"{sl.MODEL_NAMES[model]}: {sl.DEPTH_NAMES.get(ds[kk], ds[kk])}")
        if sil is not None:
            s0 = float(sil.get(ds[j], np.nan))
            s1 = float(sil.get(ds[min(j + 1, len(ds) - 1)], np.nan))
            sub.set_text(f"call types apart: {(1 - e) * s0 + e * s1:.2f}")
        return [im, title, sub]
    anim = FuncAnimation(fig, frame, frames=len(plan), blit=False)
    out = common.RESULTS / "animations"
    common.ensure(out)
    name = f"mosaic_morph{'' if model == 'nave' else '_' + model}"
    if shutil.which("ffmpeg"):
        anim.save(out / f"{name}.mp4", writer=FFMpegWriter(fps=24, bitrate=3000), dpi=100)
    else:
        anim.save(out / f"{name}.gif", writer=PillowWriter(fps=12), dpi=60)
    plt.close(fig)
    tag(f"video: {name} ({len(plan)} frames)")


STEPS = {"spray": spray, "mosaic": mosaic, "units": units, "figures": figures, "video": video}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+", choices=list(STEPS) + ["all"], metavar="step")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--quick", action="store_true", help="tiny sizes, for the synthetic test data")
    p.add_argument("--test", action="store_true", help="YOLO with random weights (no checkpoint, test data)")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    if a.quick:
        global N_SPRAY, N_MOSAIC
        N_SPRAY, N_MOSAIC = 24, 12
    for s in (list(STEPS) if "all" in a.what else a.what):
        STEPS[s](a)


if __name__ == "__main__":
    main()
