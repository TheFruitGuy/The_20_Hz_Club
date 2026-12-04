"""Checks that the Phase II code sees what the Phase I pipeline saw. Run once on the server before the
main Phase II runs, and again after any change to the adapters.

    python -m aivis.phase2.check [--device cuda] [--files 3]

  yolo_boxes      boxes of the adapter (baseline spectrogram, LetterBox, raw head, NMS) against the boxes
                  of the Phase I run (boxes_raw.parquet) for the same windows
  frame_probs     probabilities of the adapters on a 60 s clip against the saved Phase I frame
                  probabilities (NAVE: a clip on its tile grid; Whale-VAD: frames inside one of its tiles)
  lstm_split      the two single-layer BiLSTMs rebuilt from Whale-VAD's fused LSTM give its output
  attention       NAVE attention weights recomputed from the hooks reproduce the attention output
  masking         inverse STFT of the clip's STFT gives the clip; an all-background mask gives the background
  scores          event scores of the event set: higher for the labels a model hit than for those it missed
  epoch_runs      the NAVE training runs in checkpoints/nave_epochs: one per seed, 40 epochs each, and their
                  nave_best.pt is the Phase I checkpoint of that seed (sha256); AUG runs are listed if found
Prints a table and writes outputs/phase2/check.json. Every line should say ok.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from .. import paths
from . import adapters, common, events, masking
from .common import CLIP_S, MODELS, SR, say

P1 = paths.OUTPUTS / "phase1"


def tag(msg):
    say("check", msg)


def files_with_outputs(model: str, n: int) -> list[tuple[str, str]]:
    out = []
    for site in paths.SITES["validation"]:
        d = P1 / model / site / "frame_probs" / site
        if d.exists():
            out += [(site, f.stem + ".wav") for f in sorted(d.glob("*.npz"))[:n]]
    return out[:n]


def check_frame_probs(ad, model, n) -> dict:
    diffs = []
    for site, fn in files_with_outputs(model, n):
        with np.load(P1 / model / site / "frame_probs" / site / fn.replace(".wav", ".npz")) as z:
            ref = z["probs"].astype(np.float32)
        step = 58.0 if model == "nave" else 28.0
        t0 = 2 * step
        x = common.read("validation", site, fn, t0, CLIP_S)
        p = ad.probs(torch.from_numpy(x[None].astype(np.float32)).to(ad.device))[0].float().cpu().numpy()
        f0 = int(round(t0 / 0.02))
        # frames that lie in exactly one tile of the file's own tiling and of the clip's (no averaging)
        lo, hi = (int(2.5 / 0.02), int(55 / 0.02)) if model == "nave" else (int(2.5 / 0.02), int(27 / 0.02))
        diffs.append(float(np.abs(p[lo:hi] - ref[f0 + lo:f0 + hi]).max()))
    if not diffs:
        return {"status": "skipped (no Phase I frame probabilities)"}
    m = max(diffs)
    # Phase I wrote float16 probabilities computed with TF32 convolutions; Phase II computes in float32
    # (common.py). Rounding stays below 5e-3; a pipeline error (tiles, channels, grouping) is of order 0.1.
    return {"status": "ok" if m < 5e-3 else "MISMATCH", "max_abs_diff": m, "files": len(diffs),
            "note": "float16 storage and TF32 in Phase I limit the agreement to a few 1e-3"}


def check_yolo(ad, n) -> dict:
    site = paths.SITES["validation"][0]
    f = P1 / "yolo" / site / "boxes_raw.parquet"
    if not f.exists():
        return {"status": "skipped (no Phase I YOLO boxes)"}
    raw = pd.read_parquet(f)
    names = raw.filename.drop_duplicates().head(n)
    worst, matched, total = 0.0, 0, 0
    for fn in names:
        t0 = 30.0 * 4                         # clip windows at 0, 15, 30 s = file windows 4, 4.5, 5
        x = common.read("validation", site, fn, t0, CLIP_S)
        for w0 in ad.window_starts():
            win = (t0 + w0) / 30.0
            ref = raw[(raw.filename == fn) & np.isclose(raw.window, win) & (raw.conf >= 0.05)]
            with torch.no_grad():
                from ultralytics.utils import ops
                r = ad.raw(ad.to_input([ad.image(x, w0)]))
                det = ops.non_max_suppression(r, 0.01, 0.7, agnostic=True, max_det=300, nc=len(ad.net.names))[0].cpu().numpy()
            # ours in normalised xywh of the original image
            xs = (det[:, 0] + det[:, 2]) / 2 - ad.lb["left"]
            ws = det[:, 2] - det[:, 0]
            for rr in ref.itertuples():
                total += 1
                same = det[:, 5].astype(int) == rr.cls
                if not same.any():
                    continue
                dx = np.abs(xs[same] / ad.lb["nw"] - rr.x)
                j = int(np.argmin(dx))
                if dx[j] < 0.01:
                    matched += 1
                    worst = max(worst, abs(float(det[same][j, 4]) - rr.conf), abs(float(ws[same][j] / ad.lb["nw"]) - rr.w))
    if total == 0:
        return {"status": "skipped (no boxes in the checked windows)"}
    ok = matched / total > 0.95 and worst < 0.02
    return {"status": "ok" if ok else "MISMATCH", "boxes": total, "matched": matched, "worst_conf_or_width_diff": worst}


def check_lstm(ad) -> dict:
    x = torch.randn(1, int(30 * SR)) * 0.01
    feat = ad.features(x.to(ad.device), 0, x.shape[1])
    d = ad._tile_depths(feat)
    h2 = ad.lstm_layer2(d["lstm1"])
    m = float((h2 - d["lstm2"]).abs().max())
    return {"status": "ok" if m < 1e-4 else "MISMATCH", "max_abs_diff": m}


def check_attention(ad) -> dict:
    from nave_model import _apply_rope, _rope_cache   # noqa: E402
    x = torch.randn(1, int(60 * SR)) * 0.01
    feat = ad.features(x.to(ad.device), 0, x.shape[1])
    blk = ad.net.blocks[0]
    got = {}
    h = blk.attn.register_forward_hook(lambda m, i, o: got.update(inp=i[0].detach(), out=o.detach()))
    with torch.no_grad():
        ad.net(feat)
    h.remove()
    a = blk.attn
    z = got["inp"]
    B, T, D = z.shape
    with torch.no_grad():
        qkv = a.qkv(z).view(B, T, 3, a.nhead, a.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = _rope_cache(T, a.head_dim, z.device, z.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        w = torch.softmax(q @ k.transpose(-1, -2) / np.sqrt(a.head_dim), dim=-1)
        out = a.proj((w @ v).transpose(1, 2).reshape(B, T, D))
    m = float((out - got["out"]).abs().max())
    return {"status": "ok" if m < 1e-3 else "MISMATCH", "max_abs_diff": m}


def check_masking() -> dict:
    rng = np.random.default_rng(0)
    x, b = rng.standard_normal(common.N_CLIP) * 0.01, rng.standard_normal(common.N_CLIP) * 0.01
    M = torch.stack([torch.ones(129, common.N_GRID_T), torch.zeros(129, common.N_GRID_T)])
    out = masking.mixed_batch(x, b, M, "cpu").numpy()
    e1, e2 = float(np.abs(out[0] - x).max()), float(np.abs(out[1] - b).max())
    return {"status": "ok" if max(e1, e2) < 1e-8 else "MISMATCH", "orig_err": e1, "bg_err": e2}


def check_scores(ads, n: int) -> dict:
    try:
        ev = events.load()
    except FileNotFoundError:
        return {"status": "skipped (no event set)"}
    lab = ev[(ev.source == "label")].head(n)
    res = {}
    for m, ad in ads.items():
        hit, miss = [], []
        for r in lab.itertuples():
            c = events.clip(r)
            x = c["audio"][None]
            s = ad.score(x, c["box"]) if m == "yolo" else ad.score(torch.from_numpy(x.astype(np.float32)).to(ad.device), c["box"])
            (hit if getattr(r, f"out_{m}") == "hit" else miss).append(float(s[0]))
        res[m] = {"hit_median": float(np.median(hit)) if hit else np.nan,
                  "miss_median": float(np.median(miss)) if miss else np.nan}
    ok = all((v["hit_median"] > v["miss_median"]) for v in res.values() if np.isfinite(v["hit_median"]) and np.isfinite(v["miss_median"]))
    return {"status": "ok" if ok else "CHECK", **{f"{m}_{k}": v for m, d in res.items() for k, v in d.items()}}


def check_epoch_runs() -> dict:
    import hashlib
    from ..phase1 import seeds
    from . import epochs
    runs = epochs.find_runs("both")
    base = [r for r in runs if "fshift" not in r.name]
    if not base:
        return {"status": "skipped (no runs in checkpoints/nave_epochs)"}
    bad = []
    for r in base:
        ri = epochs.info(r)
        h = hashlib.sha256((r / "nave_best.pt").read_bytes()).hexdigest()[:16]
        if ri["seed"] not in seeds.SEEDS or seeds.SEEDS[ri["seed"]] != h or len(ri["epochs"]) != 40:
            bad.append(f"{r.name} (sha {h}, {len(ri['epochs'])} epochs)")
    seeds_found = sorted(epochs.info(r)["seed"] for r in base)
    return {"status": "ok" if not bad and seeds_found == sorted(seeds.SEEDS) else "FAILED",
            "base_seeds": " ".join(map(str, seeds_found)), "aug_runs": len(runs) - len(base),
            **({"bad": "; ".join(bad)} if bad else {})}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--files", type=int, default=3)
    p.add_argument("--events", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    dev = common.device(a.device)
    ads = {m: adapters.load(m, dev, a.test) for m in MODELS}
    res = {"masking": check_masking(), "lstm_split": check_lstm(ads["whalevad"]), "attention": check_attention(ads["nave"])}
    skip = {"status": "skipped (test mode: the Phase I outputs are synthetic)"}
    for m in ("whalevad", "nave"):
        res[f"frame_probs_{m}"] = skip if a.test else check_frame_probs(ads[m], m, a.files)
    res["yolo_boxes"] = skip if a.test else check_yolo(ads["yolo"], a.files)
    res["scores"] = skip if a.test else check_scores(ads, a.events)
    res["epoch_runs"] = skip if a.test else check_epoch_runs()
    for k, v in res.items():
        rest = {kk: vv for kk, vv in v.items() if kk != "status"}
        print(f"{k:22s} {v['status']:10s} " + ", ".join(f"{kk}={vv:.3g}" if isinstance(vv, float) else f"{kk}={vv}" for kk, vv in rest.items()))
    common.write_json(common.ROOT / "check.json", res)


if __name__ == "__main__":
    main()
