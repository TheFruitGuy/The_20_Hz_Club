"""Idea 7: where is the evidence? The same masking method for all three models, a gradient method per
model, and interventions that check both (C2, C4, C5, C6, C11).

    python -m aivis.phase2.evidence run [--masks 2000] [--device cuda] [--workers 8]
    python -m aivis.phase2.evidence collect

For every event of the event set and every variant (aivis.phase2.events):
  1. RISE / D-RISE. N smooth random masks on the shared STFT grid; covered cells get the STFT of the
     event's own background; inverse STFT; every model runs its own pipeline and gives its event score
     (aivis.phase2.adapters). The same masks for all three models. Two estimates per model: rise
     (Petsiuk et al.) and rise_diff (score when a cell is kept minus score when it is covered).
  2. Integrated Gradients from the background clip to the clip: Whale-VAD and NAVE in their input
     features (with the split into magnitude, cos, sin, PCEN), YOLO on its image. EigenCAM for YOLO.
  3. Interventions: the event box replaced by background, only the box kept, the band replaced over the
     whole clip, everything outside the event span replaced. The drop in score is compared with the
     relevance share inside the box (the "two techniques that agree" rule).
  4. Sanity check (Adebayo et al. 2018): RISE and IG with randomised weights for every k-th event; the
     maps of the trained model should not be similar to them.
Per event and model we keep shares of the positive relevance in five regions (box, same band before
and after, out of band during the event, elsewhere), the split of the in-box relevance into the first
and second half of the call, the frequency centroid of the relevance around the call (C6), and the
rank correlation between RISE and IG.

Outputs: outputs/phase2/evidence/maps/<event>_<variant>.npz (maps, spectrogram, score tracks, YOLO
boxes) and parts/; `collect` writes the tables evidence, interventions, ig_channels.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from . import adapters, attribution, common, events, masking
from .common import CLASSES, MODELS, ROOT, say

OUT = ROOT / "evidence"
MAPS = OUT / "maps"
PARTS = OUT / "parts"


def tag(msg):
    say("evidence", msg)


class Scorer:
    """Event scores of one model for a batch of mixed clips (torch float64 on the device)."""

    def __init__(self, name: str, ad, batch: int, workers: int):
        self.name, self.ad, self.batch, self.workers = name, ad, batch, workers

    def __call__(self, audio: torch.Tensor, box: adapters.Box) -> np.ndarray:
        if self.name == "yolo":
            return self.ad.score(audio.cpu().numpy(), box, batch=self.batch, workers=self.workers)
        return self.ad.score(audio.to(self.ad.device, torch.float32), box, batch=self.batch)


def map_stats(rel: np.ndarray, box: adapters.Box) -> dict:
    regs = common.region_masks(box.t0, box.t1, box.f0, box.f1, rel.shape[1])
    out = {f"share_{k}": v for k, v in common.shares(rel, regs).items()}
    out.update({f"area_{k}": v for k, v in common.area_shares(regs).items()})
    pos = np.clip(np.nan_to_num(rel), 0, None)
    t = common.grid_times(rel.shape[1])
    f = common.GRID_FREQS
    inbox = regs["box"]
    first = inbox & (t[None, :] < box.centre)
    second = inbox & (t[None, :] >= box.centre)
    tot = pos[inbox].sum()
    out["box_first_half"] = float(pos[first].sum() / tot) if tot > 0 else np.nan
    out["box_second_half"] = float(pos[second].sum() / tot) if tot > 0 else np.nan
    near = ((t[None, :] >= box.t0) & (t[None, :] <= box.t1)) & ((f[:, None] >= box.f0 - 10) & (f[:, None] <= box.f1 + 10))
    w = pos * near
    out["centroid_hz"] = float((w * f[:, None]).sum() / w.sum()) if w.sum() > 0 else np.nan
    out["box_centre_hz"] = 0.5 * (box.f0 + box.f1)
    # share at the position of the transient variant's burst (10 s before the call centre, +-1 s, all
    # frequencies); on the other variants the same window is the baseline for it
    burst = (t >= box.centre - 11) & (t <= box.centre - 9)
    out["burst_share"] = float(pos[:, burst].sum() / pos.sum()) if pos.sum() > 0 else np.nan
    # relevance-weighted time centre relative to the call centre, in seconds
    out["time_centroid_s"] = float((pos * (t[None, :] - box.centre)).sum() / pos.sum()) if pos.sum() > 0 else np.nan
    return out


def run_event(ev, variant: str, scorers: dict, rand_scorers: dict | None, a) -> tuple[list, list, list, dict]:
    c = events.clip(ev, variant)
    x, b, box = c["audio"], c["background"], c["box"]
    dev = a.device
    t_start = time.time()
    acc = {m: masking.RiseAccumulator((129, common.N_GRID_T), a.p) for m in scorers}
    racc = {m: masking.RiseAccumulator((129, common.N_GRID_T), a.p) for m in (rand_scorers or {})}
    n_chunks = int(np.ceil(a.masks / a.chunk))
    for ci in range(n_chunks):
        k = min(a.chunk, a.masks - ci * a.chunk)
        M = masking.rise_masks(k, masking.seed_of(ev.event_id, variant, ci), a.cell_t, a.cell_f, a.p)
        audio = masking.mixed_batch(x, b, M, dev)
        for m, sc in scorers.items():
            acc[m].add(sc(audio, box), M)
        if rand_scorers and ci < max(1, n_chunks // 2):
            for m, sc in rand_scorers.items():
                racc[m].add(sc(audio, box), M)
    # interventions
    xs = torch.from_numpy(np.stack([x, b]))
    inter_rows = []
    kinds = list(masking.INTERVENTIONS)
    Ms = torch.stack([masking.region_mask(kd, box) for kd in kinds])
    audio_iv = masking.mixed_batch(x, b, Ms, dev)
    for m, sc in scorers.items():
        base = sc(xs.to(dev), box)
        iv = sc(audio_iv, box)
        row = {"event_id": ev.event_id, "variant": variant, "model": m, "score_orig": float(base[0]),
               "score_bg": float(base[1])}
        row.update({kd: float(v) for kd, v in zip(kinds, iv)})
        inter_rows.append(row)
    base_of = {r["model"]: r for r in inter_rows}
    # maps
    npz = {"spec_db": common.power_db(x).astype(np.float16), "box": np.array([box.t0, box.t1, box.f0, box.f1]),
           "cls": np.array(box.cls), "variant": np.array(variant)}
    ev_rows, ig_rows = [], []
    for m in scorers:
        res = acc[m].result()
        npz[f"rise_{m}"] = res["rise_diff"].astype(np.float16)
        npz[f"riseraw_{m}"] = res["rise"].astype(np.float16)
        st = acc[m].score_stats()
        ad = scorers[m].ad
        if m == "yolo":
            ig = attribution.ig_yolo(ad, x, b, box, a.ig_steps)
            cam = attribution.eigencam_yolo(ad, x, box)
            npz["eigencam_yolo"] = cam.astype(np.float16)
        else:
            ig = attribution.ig_frame(ad, x, b, box, a.ig_steps)
            npz[f"igch_{m}"] = ig["per_channel"].astype(np.float16)
            for ch, s_, ab in zip(ig["channels"], ig["channel_sum"], ig["channel_abs"]):
                ig_rows.append({"event_id": ev.event_id, "variant": variant, "model": m, "channel": ch,
                                "attr_sum": float(s_), "attr_abs": float(ab),
                                "score_x": ig["score_x"], "score_b": ig["score_b"]})
        npz[f"ig_{m}"] = ig["map"].astype(np.float16)
        common_row = {"event_id": ev.event_id, "variant": variant, "model": m,
                      "score_orig": base_of[m]["score_orig"], "score_bg": base_of[m]["score_bg"], **st}
        r_rise = {**common_row, "method": "rise", **map_stats(res["rise_diff"], box),
                  "rise_ig_corr": common.rank_corr(res["rise_diff"], ig["map"])}
        r_ig = {**common_row, "method": "ig", **map_stats(ig["map"], box),
                "completeness_gap": ig["completeness_gap"], "rise_ig_corr": r_rise["rise_ig_corr"]}
        if m in racc:
            rr = racc[m].result()["rise_diff"]
            npz[f"rand_rise_{m}"] = rr.astype(np.float16)
            r_rise["rand_corr"] = common.rank_corr(res["rise_diff"], rr)
            rad = rand_scorers[m].ad
            rig = attribution.ig_yolo(rad, x, b, box, max(4, a.ig_steps // 4)) if m == "yolo" else \
                attribution.ig_frame(rad, x, b, box, max(4, a.ig_steps // 4))
            r_ig["rand_corr"] = common.rank_corr(ig["map"], rig["map"])
        ev_rows += [r_rise, r_ig]
        if m == "yolo":
            ev_rows.append({**common_row, "method": "eigencam", **map_stats(cam, box),
                            "rise_ig_corr": common.rank_corr(res["rise_diff"], cam)})
    # tracks for the explorer
    with torch.no_grad():
        for m, sc in scorers.items():
            ad = sc.ad
            if m == "yolo":
                npz["track_yolo"] = ad.track(x).astype(np.float16)
                dets = ad.detections(x, conf=0.05)
                npz["dets_yolo"] = np.array([[d["t0"], d["t1"], d["f0"], d["f1"], CLASSES.index(d["cls"]), d["conf"]]
                                             for d in dets] or np.zeros((0, 6)), dtype=np.float32)
            else:
                p = ad.probs(torch.from_numpy(x[None].astype(np.float32)).to(ad.device))[0]
                npz[f"track_{m}"] = p.float().cpu().numpy().astype(np.float16)
    for r in ev_rows:
        r["seconds"] = time.time() - t_start
    return ev_rows, inter_rows, ig_rows, npz


def select(ev: pd.DataFrame, a) -> pd.DataFrame:
    if a.events:
        ev = ev[ev.event_id.isin(a.events)]
    if a.categories:
        ev = ev[ev.category.isin(a.categories)]
    if a.per_category:
        ev = ev.groupby("category", group_keys=False, sort=False).head(a.per_category)
    if a.limit:
        ev = ev.head(a.limit)
    return ev


def run(a) -> None:
    common.ensure(MAPS, PARTS)
    ev = select(events.load(), a)
    ads = {m: adapters.load(m, a.device, a.test) for m in a.models}
    if "yolo" in ads and a.workers:
        ads["yolo"].start_pool(a.workers)
    scorers = {m: Scorer(m, ad, a.batch, a.workers) for m, ad in ads.items()}
    rads = {m: ad.randomised(seed=7) for m, ad in ads.items()} if a.sanity_every else {}
    rscorers = {m: Scorer(m, ad, a.batch, a.workers) for m, ad in rads.items()}
    jobs = [(r, v) for r in ev.itertuples() for v in events.variants_of(r)]
    tag(f"{len(jobs)} clips ({len(ev)} events), {a.masks} masks each, models {', '.join(ads)}")
    timer = common.Timer("evidence", 120)
    for i, (r, v) in enumerate(jobs, 1):
        part = PARTS / f"{r.event_id}_{v}.parquet"
        if part.exists() and not a.force:
            continue
        sanity = bool(a.sanity_every) and (int(r.event_id[1:]) % a.sanity_every == 0) and v == "orig"
        er, ir, gr, npz = run_event(r, v, scorers, rscorers if sanity else None, a)
        np.savez_compressed(MAPS / f"{r.event_id}_{v}.npz", **npz)
        pd.DataFrame(ir).to_parquet(PARTS / f"{r.event_id}_{v}.interv.parquet")
        pd.DataFrame(gr).to_parquet(PARTS / f"{r.event_id}_{v}.igch.parquet")
        pd.DataFrame(er).to_parquet(part)
        timer.tick(i, len(jobs), f"{r.event_id} {v}")
    tag("run done")


def collect(a) -> None:
    ev = events.load()
    meta = ev[["event_id", "category", "theme", "dataset", "cls", "fine", "snr_db", "out_yolo", "out_whalevad", "out_nave"]]
    def gather(kind):
        files = sorted(PARTS.glob("*.parquet"))
        if kind == "main":
            files = [f for f in files if not f.name.endswith((".interv.parquet", ".igch.parquet"))]
        else:
            files = [f for f in files if f.name.endswith(f".{kind}.parquet")]
        parts = [p for p in (pd.read_parquet(f) for f in files) if len(p)]
        return pd.concat(parts, ignore_index=True).merge(meta, on="event_id", how="left") if parts else pd.DataFrame()
    e = gather("main")
    iv = gather("interv")
    ig = gather("igch")
    if len(iv):
        drop = iv.score_orig - iv.score_bg
        for kd in masking.INTERVENTIONS:
            iv[f"{kd}_rel"] = (iv[kd] - iv.score_bg) / drop.where(drop.abs() > 1e-6)
    if len(ig):
        tot = ig.groupby(["event_id", "variant", "model"]).attr_abs.transform("sum")
        ig["share_abs"] = ig.attr_abs / tot
    for name, t in (("evidence", e), ("interventions", iv), ("ig_channels", ig)):
        if len(t):
            common.save_table(t, name)
            tag(f"{name}: {len(t)} rows")
    if len(e) and len(iv):
        rise = e[e.method == "rise"].merge(iv[["event_id", "variant", "model", "box_removed_rel"]],
                                           on=["event_id", "variant", "model"])
        rise["box_drop"] = 1 - rise.box_removed_rel
        summ = rise.groupby("model")[["share_box", "area_box", "box_drop"]].mean().round(3)
        tag("mean share of the relevance inside the box, its area share, and the drop when the box is removed:\n"
            + summ.to_string())


def add_args(p):
    p.add_argument("--masks", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--p", type=float, default=0.5, help="probability that a mask cell is kept")
    p.add_argument("--cell-t", type=float, default=1.0, help="mask cell length in seconds")
    p.add_argument("--cell-f", type=float, default=4.0, help="mask cell height in Hz")
    p.add_argument("--ig-steps", type=int, default=32)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8, help="processes for the YOLO images")
    p.add_argument("--sanity-every", type=int, default=5, help="randomised-weight check on every k-th event (0: never)")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--events", nargs="+")
    p.add_argument("--categories", nargs="+")
    p.add_argument("--per-category", type=int, help="at most this many events per category")
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true")
    p.add_argument("--test", action="store_true", help="YOLO with random weights (no baseline weights needed)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["run", "collect", "all"])
    add_args(p)
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    if a.step in ("run", "all"):
        run(a)
    if a.step in ("collect", "all"):
        collect(a)


if __name__ == "__main__":
    main()
