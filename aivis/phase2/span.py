"""Idea 8: how long do they listen? (C7, C8, H5)

    python -m aivis.phase2.span run [--device cuda]

Per event (orig variant) and model:
  erf         effective receptive field: |d event score / d input| per input frame (YOLO: per image
              column), summed over channels and frequencies, as a profile around the event centre;
              span50 / span90 = half-width around the centre that holds 50 / 90 % of the gradient mass,
              outside = share of the mass more than 1 s outside the event
  context     perturbation counterpart: everything outside [t0 - d, t1 + d] replaced by the event's
              background (all frequencies), d = 0 to 20 s, plus past-only and future-only context of
              10 s; retention = (score - score_bg) / (score_orig - score_bg)
  direction   Whale-VAD: the forward or the backward half of the last BiLSTM layer's output replaced by
              its mean over background frames (from the events' background clips)
  attention   NAVE: attention mass by time lag (0.5 s bins) for query frames inside the event, per block
              and head, with the same frames of the background clip as control
  psa         YOLO: C2PSA attention at stride 32 from the tokens inside the event box, by horizontal
              distance (1.5 s per token) and vertical distance (8.8 Hz per token)
Tables: span_erf, span_context, span_direction, span_attention, span_psa; profiles in span/profiles.npz.
"""
from __future__ import annotations

import argparse
import types

import numpy as np
import pandas as pd
import torch

from . import adapters, attribution, common, events, masking
from .adapters import frame_span
from .common import MODELS, ROOT, say

OUT = ROOT / "span"
CONTEXT_D = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
LAG_BINS = np.arange(-60, 60.01, 0.5)


def tag(msg):
    say("span", msg)


def spans(profile: np.ndarray, times: np.ndarray, box: adapters.Box) -> dict:
    p = np.clip(np.nan_to_num(profile), 0, None)
    tot = p.sum()
    if tot <= 0:
        return {"span50": np.nan, "span90": np.nan, "outside": np.nan, "before": np.nan, "after": np.nan}
    d = np.abs(times - box.centre)
    o = np.argsort(d)
    cum = np.cumsum(p[o]) / tot
    out = {"span50": float(d[o][np.searchsorted(cum, 0.5)]), "span90": float(d[o][min(np.searchsorted(cum, 0.9), len(o) - 1)])}
    out["outside"] = float(p[(times < box.t0 - 1) | (times > box.t1 + 1)].sum() / tot)
    out["before"] = float(p[times < box.t0 - 1].sum() / tot)
    out["after"] = float(p[times > box.t1 + 1].sum() / tot)
    return out


def context_masks(box: adapters.Box) -> tuple[list[str], torch.Tensor]:
    t = torch.arange(common.N_GRID_T) * common.GRID_HOP_S
    names, ms = [], []
    for d in CONTEXT_D:
        names.append(f"both{d:g}")
        ms.append(((t >= box.t0 - d) & (t <= box.t1 + d)).float())
    names.append("past10")
    ms.append(((t >= box.t0 - 10) & (t <= box.t1)).float())
    names.append("future10")
    ms.append(((t >= box.t0) & (t <= box.t1 + 10)).float())
    M = torch.stack(ms)[:, None, :].expand(len(ms), len(common.GRID_FREQS), common.N_GRID_T)
    return names, M.contiguous()


# --------------------------------------------------------------------- Whale-VAD direction

def background_mean_lstm(ad: adapters.FrameAdapter, ev: pd.DataFrame, n: int = 40) -> torch.Tensor:
    """Mean of the last BiLSTM layer's output over background frames (the events' background clips)."""
    acc, cnt = None, 0
    for r in ev.head(n).itertuples():
        b = events.background(r)
        d = ad.depth_features(torch.from_numpy(b[None].astype(np.float32)).to(ad.device))["lstm2"][0]
        s = d.sum(0)
        acc = s if acc is None else acc + s
        cnt += d.shape[0]
    return acc / max(cnt, 1)


def direction_scores(ad: adapters.FrameAdapter, x: np.ndarray, box: adapters.Box, mean: torch.Tensor) -> dict:
    H = mean.shape[0] // 2
    out = {}
    X = torch.from_numpy(x[None].astype(np.float32)).to(ad.device)
    for name, sl in (("orig", None), ("forward_off", slice(0, H)), ("backward_off", slice(H, 2 * H)),
                     ("both_off", slice(0, 2 * H))):
        def hook(_m, inp, sl=sl):
            z = inp[0].clone()
            if sl is not None:
                z[..., sl] = mean[sl]
            return (z,)
        h = ad.net.classifier.register_forward_pre_hook(hook)
        try:
            out[name] = float(ad.score(X, box)[0])
        finally:
            h.remove()
    return out


# ---------------------------------------------------------------------- NAVE attention

def nave_attention(ad: adapters.FrameAdapter, x: np.ndarray, frames_q: np.ndarray) -> np.ndarray:
    """(blocks, heads, lag bins) attention mass for the given query frames of the (single) NAVE tile."""
    from nave_model import _apply_rope, _rope_cache   # noqa: E402  (on the path after nave.load)
    X = torch.from_numpy(x[None].astype(np.float32)).to(ad.device)
    feat = ad.features(X, 0, X.shape[1])
    got = {}
    hooks = []
    for i, blk in enumerate(ad.net.blocks):
        def h(m, inp, _out, i=i):
            got[i] = inp[0].detach()
        hooks.append(blk.attn.register_forward_hook(h))
    with torch.no_grad():
        try:
            ad.net(feat)
        finally:
            for hk in hooks:
                hk.remove()
        res = []
        q_idx = torch.from_numpy(frames_q).to(ad.device)
        for i, blk in enumerate(ad.net.blocks):
            a = blk.attn
            z = got[i]
            B, T, D = z.shape
            qkv = a.qkv(z).view(B, T, 3, a.nhead, a.head_dim).permute(2, 0, 3, 1, 4)
            q, k = qkv[0], qkv[1]
            cos, sin = _rope_cache(T, a.head_dim, z.device, z.dtype)
            q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
            w = torch.softmax(q[:, :, q_idx] @ k.transpose(-1, -2) / np.sqrt(a.head_dim), dim=-1)[0]   # (H, Q, T)
            lag = (torch.arange(T, device=z.device)[None, :] - q_idx[:, None]).float() * 0.02          # (Q, T)
            bins = torch.bucketize(lag, torch.from_numpy(LAG_BINS).float().to(z.device)).clamp(1, len(LAG_BINS) - 1) - 1
            hist = torch.zeros(a.nhead, len(LAG_BINS) - 1, device=z.device)
            for hd in range(a.nhead):
                hist[hd].scatter_add_(0, bins.flatten(), w[hd].flatten())
            res.append((hist / len(frames_q)).cpu().numpy())
    return np.stack(res)


# ----------------------------------------------------------------------- YOLO C2PSA

def yolo_psa(ad: adapters.YoloAdapter, x: np.ndarray, box: adapters.Box) -> list[dict]:
    """Attention mass of the C2PSA tokens inside the event box by horizontal and vertical token distance."""
    psa = ad.net.model[adapters.YOLO_LAYERS["b5psa"]]
    attn_mods = [m for m in psa.modules() if type(m).__name__ == "Attention"]
    store = []

    def fwd(self, z):
        B, C, H, W = z.shape
        N = H * W
        qkv = self.qkv(z)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2)
        attn = ((q.transpose(-2, -1) @ k) * self.scale).softmax(dim=-1)
        store.append((attn.detach(), H, W))
        out = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        return self.proj(out)

    olds = [m.forward for m in attn_mods]
    rows = []
    try:
        for m in attn_mods:
            m.forward = types.MethodType(fwd, m)
        for w0 in ad.windows_for(box, len(x)):
            store.clear()
            with torch.no_grad():
                ad.raw(ad.to_input([ad.image(x, w0)]))
            for li, (A, H, W) in enumerate(store):
                sx, sy = ad.lb["W"] / W, ad.lb["H"] / H
                c0 = int(np.floor(ad.x_pixels(box.t0, w0) / sx))
                c1 = int(np.ceil(ad.x_pixels(box.t1, w0) / sx))
                r0 = int(np.floor(ad.y_pixels(box.f1) / sy))
                r1 = int(np.ceil(ad.y_pixels(box.f0) / sy))
                rr, cc = np.mgrid[0:H, 0:W]
                q = ((rr >= r0) & (rr < max(r1, r0 + 1)) & (cc >= c0) & (cc < max(c1, c0 + 1))).ravel()
                if not q.any():
                    continue
                qr, qc = rr.ravel()[q], cc.ravel()[q]
                dc = (cc.ravel()[None, :] - qc[:, None])
                dr = (rr.ravel()[None, :] - qr[:, None])
                Afull = A[0][:, torch.from_numpy(q).to(A.device)].mean(0).cpu().numpy()          # (Q, N)
                for d in range(-W + 1, W):
                    rows.append({"window": w0, "layer": li, "axis": "time", "dist_tokens": d,
                                 "dist": d * sx / ad.lb["nw"] * ad.WIN_S, "mass": float(Afull[dc == d].sum() / len(qr))})
                for d in range(-H + 1, H):
                    rows.append({"window": w0, "layer": li, "axis": "freq", "dist_tokens": d,
                                 "dist": -d * sy / ad.lb["nh"] * ad.F_TOP, "mass": float(Afull[dr == d].sum() / len(qr))})
    finally:
        for m, old in zip(attn_mods, olds):
            m.forward = old
    return rows


# ------------------------------------------------------------------------------ run

def run(a) -> None:
    common.ensure(OUT)
    ev = events.load()
    if a.events:
        ev = ev[ev.event_id.isin(a.events)]
    if a.limit:
        ev = ev.head(a.limit)
    ads = {m: adapters.load(m, a.device, a.test) for m in a.models}
    if "yolo" in ads and a.workers:
        ads["yolo"].start_pool(a.workers)
    mean_lstm = background_mean_lstm(ads["whalevad"], ev) if "whalevad" in ads else None
    rows = {k: [] for k in ("erf", "context", "direction", "attention", "psa")}
    profiles = {}
    timer = common.Timer("span", 120)
    for i, r in enumerate(ev.itertuples(), 1):
        c = events.clip(r, "orig")
        x, b, box = c["audio"], c["background"], c["box"]
        names, M = context_masks(box)
        audio = masking.mixed_batch(x, b, M, a.device)
        for m, ad in ads.items():
            if m == "yolo":
                g = attribution.input_gradient_yolo(ad, x, box)
                sc = lambda au: ad.score(au.cpu().numpy(), box, batch=a.batch, workers=a.workers)
            else:
                g = attribution.input_gradient_frame(ad, x, box)
                sc = lambda au, ad=ad: ad.score(au.to(ad.device, torch.float32), box, batch=a.batch)
            profiles[f"{r.event_id}_{m}"] = g["profile"].astype(np.float32)
            rows["erf"].append({"event_id": r.event_id, "model": m, "score": g["score"], "duration": box.t1 - box.t0,
                                **spans(g["profile"], g["times"], box)})
            base = sc(torch.from_numpy(np.stack([x, b])).to(a.device))
            vals = sc(audio)
            for nm, v in zip(names, vals):
                rows["context"].append({"event_id": r.event_id, "model": m, "context": nm, "score": float(v),
                                        "score_orig": float(base[0]), "score_bg": float(base[1])})
        if "whalevad" in ads:
            rows["direction"].append({"event_id": r.event_id, **direction_scores(ads["whalevad"], x, box, mean_lstm)})
        if "nave" in ads:
            f0, f1 = frame_span(box, 2949)
            q = np.arange(f0, f1, max(1, (f1 - f0) // 100))
            for kind, audio_q in (("event", x), ("background", b)):
                h = nave_attention(ads["nave"], audio_q, q)
                for blk in range(h.shape[0]):
                    for hd in range(h.shape[1]):
                        for li, mass in enumerate(h[blk, hd]):
                            if mass > 0:
                                rows["attention"].append({"event_id": r.event_id, "kind": kind, "block": blk + 1,
                                                          "head": hd + 1, "lag": float(LAG_BINS[li] + 0.25),
                                                          "mass": float(mass)})
        if "yolo" in ads:
            rows["psa"] += [{"event_id": r.event_id, **d} for d in yolo_psa(ads["yolo"], x, box)]
        timer.tick(i, len(ev), r.event_id)
    np.savez_compressed(OUT / "profiles.npz", **profiles)
    meta = ev[["event_id", "category", "cls", "dataset"]]
    for k, v in rows.items():
        if v:
            t = pd.DataFrame(v).merge(meta, on="event_id", how="left")
            if k == "context":
                t["retention"] = (t.score - t.score_bg) / (t.score_orig - t.score_bg).where(lambda s: s.abs() > 1e-6)
            if k == "direction":
                for c in ("forward_off", "backward_off", "both_off"):
                    t[f"{c}_rel"] = t[c] / t["orig"].where(t["orig"] > 1e-6)
            common.save_table(t, f"span_{k}")
            tag(f"span_{k}: {len(t)} rows")
    if rows["erf"]:
        e = pd.DataFrame(rows["erf"]).merge(meta, on="event_id")
        tag("median span90 (s) per model and class:\n" + e.pivot_table(index="model", columns="cls", values="span90", aggfunc="median").round(1).to_string())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["run"])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--events", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    run(a)


if __name__ == "__main__":
    main()
