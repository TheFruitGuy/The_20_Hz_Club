"""Does the network know more than its output says? The calls the models miss against realistic negatives
(W25), and the training items next to them (W27). ai-interactions/preregistration.md, 14.11.2026.

    python -m aivis.phase2.readout items      # W22 probe-set labels plus negatives (model events allowed)
    python -m aivis.phase2.readout extract    # features at every depth and the output score of every item (GPU)
    python -m aivis.phase2.readout report     # probes at the output's false-alarm rate (CPU)
    python -m aivis.phase2.readout knn        # W27: nearest training items of the dev labels (needs neighbours extract)
    python -m aivis.phase2.readout sheet      # W27 (b): blind sheet of unlabelled training windows to look at
    python -m aivis.phase2.readout all        # items, extract, report, then knn and sheet if the embeddings exist

Items. Labels: the dev labels of the W22 probe set (aivis.phase2.represent items, up to 300 per site and class,
with their Phase I groups). Negatives: per dev site and class --neg-per-cell label boxes of that site and class
(duration and band) moved to a random time in a random file of the site, with no dev label of any class within
5 s of the box and the 60 s clip inside the file. Model events are not excluded (the W22 background excluded
them), so the negatives hold the models' own false alarms at their natural rate.

Output score of an item, the model's own decision: frame models, the highest median-filtered probability of the
item's class inside it (Phase I smoothing, the model's own tiling of the 60 s clip); YOLO, the highest raw class
score of an anchor with time IoU above 0.1 with the item, over the windows that contain the item centre. The
output fires where this is above the model's LOSO threshold of the site and class (frame models: on the 0.05
grid and strictly above, as the event extraction; YOLO: at or above). Thresholds: Phase I for the three models;
the other NAVE seeds use the LOSO thresholds of their best epoch (aivis.phase2.epochs labels).

Probe (as W22: standardise, PCA 64, balanced logistic regression), per model, class and depth, trained on the
calls (any outcome) and negatives of two dev sites and tested on the third. On the held-out site its threshold
lets as many of that site's negatives through as the output does, so both work at the same false-alarm rate.
Tables:
    readout_items      the items
    readout_pred       per model, depth and held-out item: probe score, probe fires, output score, output fires
    readout_gap        per model, class, depth and group: share of held-out calls the probe calls a call and the
                       share the output fires on (pooled over the three held-out sites), false-alarm rate, AUCs
knn (W27). The training items of aivis.phase2.neighbours (emb_<model>.npz: training labels and windows with no
training label within 5 s) against the W22 probe-set labels at the same depth (represent features, same
pooling), standardised with the training items, cosine, --k nearest. Tables readout_nbr (per label and model),
readout_nbr_long (the neighbours), readout_nbr_summary (per model, class and group).
sheet (W27 b). 40 unlabelled training windows: 20 among the nearest of BMABZ and D labels all five NAVE seeds miss
(10 per class), 20 among those of labels all five find, shuffled. Writes results/phase2/w27_sheet/ (sheet.png,
one image per window, sheet.csv to fill in) and outputs/phase2/readout/sheet_key.csv (the groups: do not open
before both of you have marked the whole sheet).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from .. import paths
from . import adapters, common, events, represent
from .adapters import YOLO_LAYERS, frame_span
from .common import CENTRE_S, CLASSES, CLIP_S, MODELS, ROOT, say

OUT = ROOT / "readout"
VAL = tuple(paths.SITES["validation"])
P1_GROUPS = ["found by all 5", "found by 1 to 4", "missed by all 5"]
SHEET_DIR = common.RESULTS / "w27_sheet"
CLASS_LONG = {"bmabz": "BMABZ (blue whale A, B or Z-call)", "d": "D (blue whale D-call or fin whale 40 Hz downsweep)",
              "bp": "BP (fin whale 20 Hz pulse)"}


def tag(msg):
    say("readout", msg)


# ------------------------------------------------------------------------------- items

def items(a) -> pd.DataFrame:
    f = represent.OUT / "items.parquet"
    if not f.exists():
        raise SystemExit(f"{f} is missing (python -m aivis.phase2.represent items)")
    rep = pd.read_parquet(f)
    L = rep[rep.kind == "label"].rename(columns={"item_id": "rep_item_id"}).copy()
    lab = common.load_table("labels_validation", phase=1)
    durs = events.file_durations()
    by_file = {k: g for k, g in lab.groupby(["dataset", "filename"])}
    rng = np.random.default_rng(a.seed)
    neg = []
    for site in VAL:
        files = sorted(fn for (d, fn) in durs if d == site)
        if not files:
            folder = paths.audio_dir("validation") / site
            files = sorted(p.name for p in folder.glob("*.wav")) if folder.exists() else []
        if not files:
            tag(f"{site}: no audio files, no negatives")
            continue
        for c in CLASSES:
            src = lab[(lab.dataset == site) & (lab.cls == c) & (lab.duration <= 25)]
            if src.empty:
                continue
            got, tries = 0, 0
            while got < a.neg_per_cell and tries < 200 * a.neg_per_cell:
                tries += 1
                r = src.iloc[int(rng.integers(len(src)))]
                fn = files[int(rng.integers(len(files)))]
                fd = durs.get((site, fn)) or common.file_duration("validation", site, fn)
                durs[(site, fn)] = fd
                if fd < CLIP_S + 10:
                    continue
                centre = float(rng.uniform(CENTRE_S, fd - (CLIP_S - CENTRE_S)))
                s0, s1 = centre - r.duration / 2, centre + r.duration / 2
                g = by_file.get((site, fn))
                if g is not None and ((g.start_s < s1 + 5) & (g.end_s > s0 - 5)).any():
                    continue
                neg.append({"kind": "negative", "dataset": site, "split": "validation", "filename": fn,
                            "start_s": s0, "end_s": s1, "cls": c, "fine": "", "snr_db": np.nan,
                            "low_frequency": float(r.low_frequency), "high_frequency": float(r.high_frequency),
                            "label_id": -1, "src_label_id": int(r.label_id)})
                got += 1
            if got < a.neg_per_cell:
                tag(f"{site} {c}: only {got} negatives after {tries} tries")
    N = pd.DataFrame(neg)
    it = pd.concat([L, N], ignore_index=True)
    it.insert(0, "item_id", np.arange(len(it)))
    it["clip_start_s"] = (it.start_s + it.end_s) / 2 - CENTRE_S
    it["group"] = it.dataset + "/" + it.filename
    common.ensure(OUT)
    it.to_parquet(OUT / "items.parquet")
    common.save_table(it, "readout_items")
    tag(f"items: {int((it.kind == 'label').sum())} labels, {int((it.kind == 'negative').sum())} negatives")
    return it


# ----------------------------------------------------------------------------- extract

def frame_both(ad: adapters.FrameAdapter, audio: np.ndarray, boxes: list) -> tuple[dict, np.ndarray]:
    from ..phase1 import core
    pooled = represent.frame_pooled(ad, audio, boxes)
    with torch.no_grad():
        P = ad.probs(torch.from_numpy(audio.astype(np.float32)).to(ad.device)).float().cpu().numpy()
    sc = []
    for j, box in enumerate(boxes):
        sm = core.smooth(P[j])
        f0, f1 = frame_span(box, sm.shape[0])
        sc.append(sm[f0:f1].max(0))
    return pooled, np.stack(sc)


def yolo_peak(ad: adapters.YoloAdapter, raw: torch.Tensor, box, w0: float) -> np.ndarray:
    """Highest raw class score of an anchor with time IoU above 0.1 with the box, per class (one image)."""
    r = raw[0].float()
    a0, a1 = r[0] - r[2] / 2, r[0] + r[2] / 2
    b0, b1 = ad.x_pixels(box.t0, w0), ad.x_pixels(box.t1, w0)
    inter = (torch.clamp(a1, max=b1) - torch.clamp(a0, min=b0)).clamp_min(0)
    iou = inter / ((a1 - a0) + (b1 - b0) - inter).clamp_min(1e-6)
    ok = iou > 0.1
    out = np.zeros(3)
    if ok.any():
        for k in range(3):
            out[k] = float(r[4 + ad.cls_index[k]][ok].max())
    return out


def yolo_both(ad: adapters.YoloAdapter, audio: np.ndarray, boxes: list) -> tuple[dict, np.ndarray]:
    per_item, scores = [], []
    for x, box in zip(audio, boxes):
        acc: dict[str, list] = {}
        best = np.zeros(3)
        full_band = box.f0 <= 5 and box.f1 >= 120
        for w0 in ad.windows_for(box, len(x)):
            got, hooks = {}, []
            for name, idx in YOLO_LAYERS.items():
                def h(_m, _i, out, name=name):
                    got[name] = out
                hooks.append(ad.net.model[idx].register_forward_hook(h))
            try:
                with torch.no_grad():
                    raw = ad.raw(ad.to_input([ad.image(x, w0)]))
            finally:
                for hk in hooks:
                    hk.remove()
            for d, fmap in got.items():
                v = ad.pool_box(fmap, None if full_band else box, w0, (box.t0, box.t1) if full_band else None)
                acc.setdefault(d, []).append(v[0].float().cpu().numpy())
            best = np.maximum(best, yolo_peak(ad, raw, box, w0))
        per_item.append({d: np.mean(v, axis=0) for d, v in acc.items()})
        scores.append(best)
    return {d: np.stack([p[d] for p in per_item]) for d in per_item[0]}, np.stack(scores)


def load_adapter(m: str, a):
    if m.startswith("nave_s"):
        from ..phase1 import seeds
        return adapters.FrameAdapter("nave", a.device, weights=seeds.ckpt(int(m[6:])))
    if m == "yolo":
        return adapters.YoloAdapter(a.device, test=a.test)
    return adapters.load(m, a.device, a.test)


def extract(a) -> None:
    it = pd.read_parquet(OUT / "items.parquet")
    if a.limit:
        it = it.groupby(["kind", "cls"], group_keys=False).head(a.limit)
    jobs = list(a.models) + [f"nave_s{s}" for s in (a.nave_seeds or [])]
    for m in jobs:
        out = OUT / f"feats_{m}.npz"
        if out.exists() and not a.force:
            tag(f"extract {m}: done")
            continue
        try:
            ad = load_adapter(m, a)
        except (FileNotFoundError, SystemExit) as e:
            tag(f"extract {m}: skipped ({e})")
            continue
        feats: dict[str, list] = {}
        scores = []
        rows = list(it.itertuples())
        timer = common.Timer(f"extract {m}", 120)
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            audio = np.stack([represent.item_audio(r) for r in chunk])
            boxes = [represent.item_box(r) for r in chunk]
            pooled, sc = (yolo_both if m == "yolo" else frame_both)(ad, audio, boxes)
            for d, v in pooled.items():
                feats.setdefault(d, []).append(v)
            scores.append(sc)
            timer.tick(min(i + a.batch, len(rows)), len(rows))
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, item_id=it.item_id.to_numpy(), score=np.concatenate(scores).astype(np.float32),
                            depths=np.array(list(feats)), **{d: np.concatenate(v).astype(np.float32) for d, v in feats.items()})
        os.replace(tmp, out)
        tag(f"extract {m}: {len(it)} items, depths {', '.join(feats)} -> {out}")


# ------------------------------------------------------------------------------ report

def thresholds(m: str) -> dict[str, list[float]] | None:
    """LOSO thresholds per dev site [bmabz, d, bp]."""
    if not m.startswith("nave_s"):
        f = common.P1_TABLES / "thresholds.json"
        if not f.exists():
            return None
        t = json.loads(f.read_text()).get(m, {})
        lo = t.get("loso_iou0.3")
        if lo:
            return {s: [float(x) for x in v] for s, v in lo.items()}
        return {s: [float(x) for x in t["default"]] for s in VAL} if "default" in t else None
    from . import epochs
    seed = int(m[6:])
    for run in epochs.find_runs("base"):
        ri = epochs.info(run)
        if ri["seed"] == seed and ri["best_epoch"] is not None:
            f = epochs.epoch_dir(ri["run"], ri["best_epoch"]) / "thresholds.json"
            if f.exists():
                lo = json.loads(f.read_text()).get("loso")
                if lo:
                    return {s: [float(x) for x in v] for s, v in lo.items()}
    return None


def fires(score: np.ndarray, thr: float, frame_model: bool) -> np.ndarray:
    if frame_model:
        from ..phase1 import core
        t = float(core.GRID[np.argmin(np.abs(core.GRID - thr))])
        return score > t
    return score >= thr


def matched_threshold(p_neg: np.ndarray, fa: float) -> float:
    """Probe threshold (fires where the score is above it) that lets the same share of negatives through."""
    s = np.sort(p_neg)[::-1]
    k = int(round(fa * len(s)))
    if k <= 0:
        return float(s[0]) if len(s) else np.inf
    if k >= len(s):
        return -np.inf
    return float(s[k])


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def label_groups(it: pd.DataFrame, own: str) -> dict[str, np.ndarray]:
    """Boolean masks over the items (labels only) for every reported group."""
    lab = (it.kind == "label").to_numpy()
    out = {"all calls": lab}
    if "n_seeds_hit" in it:
        n = it.n_seeds_hit.to_numpy(float)
        out.update({"found by all 5": lab & (n == 5), "found by 1 to 4": lab & (n >= 1) & (n <= 4),
                    "missed by all 5": lab & (n == 0)})
    if own in it:
        h = it[own].to_numpy()
        ok = pd.notna(h)
        out.update({"hit by the model": lab & ok & (h == True),        # noqa: E712
                    "missed by the model": lab & ok & (h == False)})   # noqa: E712
    for fine in sorted(set(it.fine.dropna()) - {""}):
        out[f"fine {fine}"] = lab & (it.fine == fine).to_numpy()
    snr = it.snr_db.to_numpy(float)
    for c in CLASSES:
        sel = lab & (it.cls == c).to_numpy() & np.isfinite(snr)
        if sel.sum() >= 9:
            q = np.quantile(snr[sel], [1 / 3, 2 / 3])
            for name, m in (("SNR lowest third", snr < q[0]), ("SNR middle third", (snr >= q[0]) & (snr < q[1])),
                            ("SNR highest third", snr >= q[1])):
                out.setdefault(name, np.zeros(len(it), bool))
                out[name] = out[name] | (sel & m)
    return out


def report(a) -> None:
    import warnings
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    it0 = pd.read_parquet(OUT / "items.parquet").set_index("item_id")
    files = sorted(OUT.glob("feats_*.npz"))
    if not files:
        raise SystemExit("no features (run extract first)")
    pred, gap = [], []
    for f in files:
        m = f.stem[len("feats_"):]
        thr = thresholds(m)
        if thr is None:
            tag(f"{m}: no LOSO thresholds, skipped")
            continue
        z = np.load(f)
        it = it0.loc[z["item_id"]].reset_index()
        score = z["score"]
        depths = [str(d) for d in z["depths"]]
        frame_model = m != "yolo"
        own = f"hit_s{m[6:]}" if m.startswith("nave_s") else f"hit_{m}"
        groups = label_groups(it, own)
        site = it.dataset.to_numpy()
        is_lab = (it.kind == "label").to_numpy()
        is_neg = (it.kind == "negative").to_numpy()
        for c in CLASSES:
            ci = CLASSES.index(c)
            in_c = (it.cls == c).to_numpy()
            s_out = score[:, ci]
            out_fire = np.zeros(len(it), bool)
            for s in VAL:
                if s in thr:
                    sel = in_c & (site == s)
                    out_fire[sel] = fires(s_out[sel], thr[s][ci], frame_model)
            for k, d in enumerate(depths):
                X = z[d]
                p = np.full(len(it), np.nan)
                p_fire = np.zeros(len(it), bool)
                tested = np.zeros(len(it), bool)
                for s in VAL:
                    tr = in_c & (site != s) & (is_lab | is_neg)
                    te = in_c & (site == s) & (is_lab | is_neg)
                    if is_lab[tr].sum() < 5 or is_neg[tr].sum() < 5 or is_neg[te].sum() < 2 or s not in thr:
                        continue
                    n_comp = min(64, X.shape[1], max(2, int(tr.sum()) // 4))
                    clf = make_pipeline(StandardScaler(), PCA(n_comp, random_state=a.seed),
                                        LogisticRegression(max_iter=2000, class_weight="balanced"))
                    clf.fit(X[tr], is_lab[tr])
                    p[te] = clf.decision_function(X[te])
                    fa = float(out_fire[te & is_neg].mean())
                    t = matched_threshold(p[te & is_neg], fa)
                    p_fire[te] = p[te] > t
                    tested[te] = True
                if not tested.any():
                    continue
                neg_t = tested & is_neg
                fa_out = float(out_fire[neg_t].mean())
                fa_probe = float(p_fire[neg_t].mean())
                for name, g in groups.items():
                    sel = g & tested & in_c
                    if not sel.any():
                        continue
                    a_probe = np.nanmean([auc(p[sel & (site == s)], p[neg_t & (site == s)]) for s in VAL
                                          if (sel & (site == s)).any()])
                    a_out = auc(s_out[sel], s_out[neg_t])
                    gap.append({"model": m, "cls": c, "depth": d, "depth_index": k, "group": name, "n": int(sel.sum()),
                                "probe": float(p_fire[sel].mean()), "output": float(out_fire[sel].mean()),
                                "fa_output": fa_out, "fa_probe": fa_probe, "n_negatives": int(neg_t.sum()),
                                "auc_probe": float(a_probe), "auc_output": a_out})
                sel = tested
                pred.append(pd.DataFrame({"model": m, "cls": c, "depth": d, "item_id": it.item_id.to_numpy()[sel],
                                          "kind": it.kind.to_numpy()[sel], "dataset": site[sel],
                                          "probe_score": p[sel], "probe_fires": p_fire[sel],
                                          "output_score": s_out[sel], "output_fires": out_fire[sel]}))
            tag(f"{m} {c}: done")
    G = pd.DataFrame(gap)
    common.save_table(G, "readout_gap")
    if pred:
        common.save_table(pd.concat(pred, ignore_index=True), "readout_pred")
    pd.set_option("display.width", 220)
    if len(G):
        t = G[G.group.isin(["missed by all 5", "found by 1 to 4", "found by all 5", "fine bpd", "all calls"])]
        tag("share of held-out calls called a call at the output's false-alarm rate (probe at each depth; output = the "
            "model's own decision):\n" + t.pivot_table(index=["model", "cls", "group"], columns="depth_index", values="probe")
            .round(2).to_string())
        o = t.drop_duplicates(["model", "cls", "group"]).pivot_table(index=["model", "cls"], columns="group", values="output")
        tag("output at its LOSO threshold, same calls:\n" + o.round(2).to_string())
        fa = G.drop_duplicates(["model", "cls"])[["model", "cls", "fa_output", "n_negatives"]]
        tag("false-alarm rate of the output on the negatives:\n" + fa.round(3).to_string(index=False))
        w = G[(G.model == "nave") & (G.depth == "block4")]
        if len(w):
            a_ = w[(w.cls == "bmabz") & (w.group == "missed by all 5")]
            b_ = w[(w.cls == "d") & (w.group == "fine bpd")]
            msg = []
            if len(a_):
                msg.append(f"(a) BMABZ, labels all five seeds miss: probe {a_.probe.iloc[0]:.2f} (n = {a_.n.iloc[0]})")
            if len(b_):
                msg.append(f"(b) bpd: probe {b_.probe.iloc[0]:.2f}, output {b_.output.iloc[0]:.2f}, "
                           f"{100 * (b_.probe.iloc[0] - b_.output.iloc[0]):+.0f} points (n = {b_.n.iloc[0]})")
            tag("W25, NAVE block 4: " + "; ".join(msg))


# --------------------------------------------------------------------------------- knn

def knn(a) -> None:
    from . import neighbours
    nf = neighbours.OUT / "items.parquet"
    if not nf.exists():
        tag("knn: no training items (python -m aivis.phase2.neighbours items, then extract)")
        return
    nit = pd.read_parquet(nf).set_index("item_id")
    rit, feats = represent.load_feats()
    if not feats:
        tag("knn: no represent features (python -m aivis.phase2.represent extract)")
        return
    lab = rit[rit.kind == "label"]
    rows, long = [], []
    for m in MODELS:
        f = neighbours.OUT / f"emb_{m}.npz"
        if not f.exists():
            tag(f"knn {m}: {f.name} missing, skipped")
            continue
        z = np.load(f, allow_pickle=True)
        d = str(z["depth"])
        if m not in feats or d not in feats[m]:
            tag(f"knn {m}: no represent features at {d}, skipped")
            continue
        tr = z["train"].astype(np.float64)
        ids = z["item_id"]
        mu, sd = tr.mean(0), tr.std(0) + 1e-6
        T = (tr - mu) / sd
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        T = T.astype(np.float32)
        Q = (feats[m][d][lab.index.to_numpy()].astype(np.float64) - mu) / sd
        Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12
        Q = Q.astype(np.float32)
        kind = nit.loc[ids, "kind"].to_numpy()
        cls = nit.loc[ids, "cls"].to_numpy()
        ds = nit.loc[ids, "dataset"].to_numpy()
        lab_cls = lab.cls.to_numpy()
        k = min(a.k, len(T) - 1)
        for i0 in range(0, len(Q), 512):
            S = Q[i0:i0 + 512] @ T.T
            top = np.argpartition(-S, k, axis=1)[:, :k]
            for qi in range(len(top)):
                j = top[qi][np.argsort(-S[qi, top[qi]])]
                r = lab.iloc[i0 + qi]
                same = (kind[j] == "label") & (cls[j] == lab_cls[i0 + qi])
                other = (kind[j] == "label") & (cls[j] != lab_cls[i0 + qi])
                rows.append({"model": m, "depth": d, "label_id": int(r.label_id), "dataset": r.dataset, "cls": r.cls,
                             "fine": r.fine, "snr_db": r.snr_db, "n_seeds_hit": r.get("n_seeds_hit", np.nan),
                             "same_class_label": float(same.mean()), "other_class_label": float(other.mean()),
                             "negative": float((kind[j] == "negative").mean()), "sim": float(S[qi, j].mean())})
                for rank, jj in enumerate(j):
                    long.append((m, int(r.label_id), r.cls, rank + 1, int(ids[jj]), kind[jj], cls[jj], ds[jj],
                                 float(S[qi, jj])))
        tag(f"knn {m}: {len(Q)} dev labels against {len(T)} training items at {d}")
    if not rows:
        return
    R = pd.DataFrame(rows)
    R["p1group"] = np.select([R.n_seeds_hit == 5, R.n_seeds_hit == 0], ["found by all 5", "missed by all 5"],
                             np.where(R.n_seeds_hit.isna(), "unknown", "found by 1 to 4"))
    Lg = pd.DataFrame(long, columns=["model", "label_id", "cls", "rank", "train_item_id", "kind", "train_cls",
                                     "train_dataset", "sim"])
    S_ = R.groupby(["model", "cls", "p1group"]).agg(n=("label_id", "size"), same_class_label=("same_class_label", "mean"),
                                                   other_class_label=("other_class_label", "mean"),
                                                   negative=("negative", "mean"), sim=("sim", "mean")).reset_index()
    common.save_table(R, "readout_nbr")
    common.save_table(Lg, "readout_nbr_long")
    common.save_table(S_, "readout_nbr_summary")
    pd.set_option("display.width", 200)
    tag("share of the 10 nearest training items that are labels of the query's class:\n"
        + S_.pivot_table(index=["model", "cls"], columns="p1group", values="same_class_label").round(3).to_string())
    w = S_[S_.model == "nave"].pivot_table(index="cls", columns="p1group", values="same_class_label")
    if {"found by all 5", "missed by all 5"} <= set(w.columns):
        tag("W27 (a), NAVE: found by all 5 minus missed by all 5: "
            + ", ".join(f"{c} {w.loc[c, 'found by all 5'] - w.loc[c, 'missed by all 5']:+.3f}" for c in w.index))


# ------------------------------------------------------------------------------- sheet

def sheet(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import neighbours
    f = common.TABLES / "readout_nbr_long.parquet"
    if not f.exists():
        tag("sheet: run knn first")
        return
    Lg = pd.read_parquet(f)
    R = pd.read_parquet(common.TABLES / "readout_nbr.parquet")
    nit = pd.read_parquet(neighbours.OUT / "items.parquet").set_index("item_id")
    Lg = Lg[(Lg.model == "nave") & (Lg.kind == "negative")]
    grp = R[R.model == "nave"].set_index("label_id").n_seeds_hit
    Lg = Lg.assign(n_seeds_hit=Lg.label_id.map(grp))
    rng = np.random.default_rng(a.seed)
    picks = []
    for c in ("bmabz", "d"):
        used = set()
        for name, sel in (("near labels all five seeds miss", Lg.n_seeds_hit == 0), ("near labels all five find", Lg.n_seeds_hit == 5)):
            cand = Lg[sel & (Lg.cls == c)].drop_duplicates("train_item_id")
            cand = cand[~cand.train_item_id.isin(used)]
            take = cand.sample(min(a.sheet_per_cell, len(cand)), random_state=int(rng.integers(1 << 31)))
            used |= set(take.train_item_id)
            picks += [{"group": name, "look_for": c, "train_item_id": int(t.train_item_id), "query_label_id": int(t.label_id)}
                      for t in take.itertuples()]
    if not picks:
        tag("sheet: no candidates")
        return
    P = pd.DataFrame(picks).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    P.insert(0, "id", [f"w{i + 1:02d}" for i in range(len(P))])
    common.ensure(SHEET_DIR, OUT)
    n = len(P)
    cols = 5
    rows_ = int(np.ceil(n / cols))
    big, axs = plt.subplots(rows_, cols, figsize=(3.2 * cols, 2.3 * rows_), squeeze=False)
    meta = []
    for k, r in enumerate(P.itertuples()):
        t = nit.loc[r.train_item_id]
        centre = (t.start_s + t.end_s) / 2
        x = common.read("train", t.dataset, t.filename, centre - 15, 30.0)
        S = common.power_db(x)
        tt = np.arange(S.shape[1]) * common.GRID_HOP_S - 15
        lo, hi = np.percentile(S, [5, 99.5])
        for fig_ax, single in ((axs[k // cols, k % cols], False), (None, True)):
            if single:
                fig, ax = plt.subplots(figsize=(7, 3.2))
            else:
                ax = fig_ax
            ax.pcolormesh(tt, common.GRID_FREQS, S, shading="auto", cmap="Greys", vmin=lo, vmax=hi, rasterized=True)
            for v in (t.start_s - centre, t.end_s - centre):
                ax.axvline(v, color="#E8702A", lw=1.2)
            ax.set_ylim(0, 125)
            ax.set_title(f"{r.id}  look for: {r.look_for.upper()}", fontsize=9 if not single else 10, loc="left")
            ax.grid(False)
            if single:
                ax.set_xlabel("s (window between the orange lines)")
                ax.set_ylabel("Hz")
                fig.savefig(SHEET_DIR / f"{r.id}.png", dpi=150, bbox_inches="tight")
                plt.close(fig)
            else:
                ax.set_xticks([])
                ax.tick_params(labelsize=7)
        meta.append({"id": r.id, "look_for": CLASS_LONG[r.look_for], "rater_1": "", "rater_2": ""})
    for k in range(n, rows_ * cols):
        axs[k // cols, k % cols].axis("off")
    big.suptitle("W27 (b): is there a call of the named class between the orange lines? Mark yes / no / unsure in sheet.csv",
                 x=0.01, ha="left", fontweight="bold")
    big.savefig(SHEET_DIR / "sheet.png", dpi=130, bbox_inches="tight")
    plt.close(big)
    pd.DataFrame(meta).to_csv(SHEET_DIR / "sheet.csv", index=False)
    key = P.merge(nit[["dataset", "filename", "start_s", "end_s"]], left_on="train_item_id", right_index=True)
    key.to_csv(OUT / "sheet_key.csv", index=False)
    tag(f"sheet: {n} windows -> {SHEET_DIR} (key in {OUT / 'sheet_key.csv'}, do not open before marking)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["items", "extract", "report", "knn", "sheet", "all"])
    p.add_argument("--neg-per-cell", type=int, default=150, help="negatives per dev site and class")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--nave-seeds", nargs="*", type=int, default=[0, 1, 42, 1337])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--sheet-per-cell", type=int, default=10)
    p.add_argument("--limit", type=int, help="test: at most this many items per kind and class")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    steps = ["items", "extract", "report", "knn", "sheet"] if a.step == "all" else [a.step]
    for s in steps:
        if s == "items" and (OUT / "items.parquet").exists() and not a.force and a.step == "all":
            tag("items: done")
            continue
        {"items": items, "extract": extract, "report": report, "knn": knn, "sheet": sheet}[s](a)


if __name__ == "__main__":
    main()
