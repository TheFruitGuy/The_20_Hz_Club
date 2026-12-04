"""Gradient-based attributions, mapped onto the shared grid (ideas 7 and 8).

    Whale-VAD, NAVE   Integrated Gradients (Sundararajan et al. 2017) in each model's own input features
                      (magnitude, cos, sin, and PCEN for NAVE), from the background clip's features to
                      the clip's, so the attribution also splits into the input channels
    YOLO              Integrated Gradients on the letterboxed image, from the background clip's image,
                      per window; and EigenCAM (Muhammad and Yeasin 2020) on the P3 neck output
All maps are summed into the bins of the shared grid (relevance is additive, so totals survive).
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

from .adapters import YOLO_LAYERS, Box, FrameAdapter, YoloAdapter
from .common import GRID_FREQS, GRID_HOP_S, N_GRID_T

DF = GRID_FREQS[1] - GRID_FREQS[0]


def grad_mode(ad):
    """cuDNN's LSTM has no backward pass in eval mode, so gradients through Whale-VAD's BiLSTM run without
    cuDNN (same numbers, slower); NAVE and YOLO keep cuDNN."""
    if getattr(ad, "kind", None) == "whalevad" and str(getattr(ad, "device", "cpu")).startswith("cuda"):
        return torch.backends.cudnn.flags(enabled=False, allow_tf32=False)
    return contextlib.nullcontext()


def bin_frame_map(attr_ft: np.ndarray, times: np.ndarray, n_t: int = N_GRID_T) -> np.ndarray:
    """(129, K) map of a frame model's STFT bins (frame centres `times`) -> (129, n_t) shared grid."""
    out = np.zeros((attr_ft.shape[0], n_t))
    ti = np.clip(np.round(times / GRID_HOP_S).astype(int), 0, n_t - 1)
    np.add.at(out.T, ti, attr_ft.T)
    return out


_PIX: dict = {}


def _pixel_index(ad: YoloAdapter, w0: float, n_t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (w0, n_t, ad.lb["H"], ad.lb["W"])
    if key not in _PIX:
        H, W = ad.lb["H"], ad.lb["W"]
        Y, X = np.mgrid[0:H, 0:W]
        inside = (Y >= ad.lb["top"]) & (Y < ad.lb["top"] + ad.lb["nh"]) & (X >= ad.lb["left"]) & (X < ad.lb["left"] + ad.lb["nw"])
        t = ad.pixel_time(X + 0.5, w0)
        f = ad.pixel_freq(Y + 0.5)
        ti = np.clip(np.round(t / GRID_HOP_S).astype(int), 0, n_t - 1)
        fi = np.clip(np.round(f / DF).astype(int), 0, len(GRID_FREQS) - 1)
        _PIX[key] = (inside, fi, ti)
    return _PIX[key]


def bin_image_map(ad: YoloAdapter, img_map: np.ndarray, w0: float, n_t: int = N_GRID_T) -> np.ndarray:
    """(H, W) map on the letterboxed image of window w0 -> (129, n_t) shared grid (padding dropped)."""
    inside, fi, ti = _pixel_index(ad, w0, n_t)
    out = np.zeros((len(GRID_FREQS), n_t))
    np.add.at(out, (fi[inside], ti[inside]), img_map[inside])
    return out


# ------------------------------------------------------------------------- frame models

def ig_frame(ad: FrameAdapter, x: np.ndarray, b: np.ndarray, box: Box, steps: int = 32,
             chunk: int = 8) -> dict:
    """Integrated Gradients of the event score in the model's feature space.

    Returns map (129, n_t) on the shared grid (summed over channels), per-channel maps, channel totals,
    and the completeness check (sum of attributions against score(x) - score(b))."""
    dev = ad.device
    X = torch.from_numpy(np.asarray(x, np.float32))[None].to(dev)
    Bk = torch.from_numpy(np.asarray(b, np.float32))[None].to(dev)
    tiles = ad.tiles(X.shape[1])
    with torch.no_grad():
        fx = [ad.features(X, s, e) for s, e in tiles]
        fb = [ad.features(Bk, s, e) for s, e in tiles]
        s_x = float(ad.score_from_features(list(zip([s for s, _ in tiles], fx)), box))
        s_b = float(ad.score_from_features(list(zip([s for s, _ in tiles], fb)), box))
    grads = [torch.zeros_like(f) for f in fx]
    alphas = (torch.arange(steps, device=dev, dtype=torch.float32) + 0.5) / steps
    for i in range(0, steps, chunk):
        a = alphas[i:i + chunk]
        k = len(a)
        fa = [(fb_i + a.view(k, 1, 1, 1) * (fx_i - fb_i)).requires_grad_(True) for fx_i, fb_i in zip(fx, fb)]
        with grad_mode(ad):
            score = ad.score_from_features(list(zip([s for s, _ in tiles], fa)), box).sum()
            g = torch.autograd.grad(score, fa)
        for j, gj in enumerate(g):
            grads[j] += gj.sum(0, keepdim=True).detach()
    n_t = N_GRID_T if X.shape[1] == 15000 else X.shape[1] // 25 + 1
    per_ch = None
    ch_tot = None
    for (s, _), fx_i, fb_i, g_i in zip(tiles, fx, fb, grads):
        attr = ((fx_i - fb_i) * g_i / steps)[0].float().cpu().numpy()        # (C, F, T) or (C, T, F)
        if ad.kind == "whalevad":
            attr = attr.transpose(0, 2, 1)
        times, _ = ad.feature_axes(fx_i, s)
        if per_ch is None:
            per_ch = np.zeros((attr.shape[0], 129, n_t))
            ch_tot = np.zeros((attr.shape[0], 2))
        for c in range(attr.shape[0]):
            m = bin_frame_map(attr[c], times, n_t)
            per_ch[c] += m
        ch_tot[:, 0] += attr.reshape(attr.shape[0], -1).sum(1)
        ch_tot[:, 1] += np.abs(attr).reshape(attr.shape[0], -1).sum(1)
    total = per_ch.sum(0)
    return {"map": total, "per_channel": per_ch, "channel_sum": ch_tot[:, 0], "channel_abs": ch_tot[:, 1],
            "channels": ad.channels, "score_x": s_x, "score_b": s_b,
            "completeness_gap": float(total.sum() - (s_x - s_b))}


def input_gradient_frame(ad: FrameAdapter, x: np.ndarray, box: Box) -> dict:
    """Gradient of the event score with respect to the input features (for the receptive field, idea 8):
    |grad| summed over channels and frequencies, per frame, on the clip's time axis."""
    dev = ad.device
    X = torch.from_numpy(np.asarray(x, np.float32))[None].to(dev)
    tiles = ad.tiles(X.shape[1])
    feats = [ad.features(X, s, e).detach().requires_grad_(True) for s, e in tiles]
    with grad_mode(ad):
        score = ad.score_from_features(list(zip([s for s, _ in tiles], feats)), box).sum()
        grads = torch.autograd.grad(score, feats)
    n_f = X.shape[1] // 5 + 1
    prof = np.zeros(n_f)
    for (s, _), f, g in zip(tiles, feats, grads):
        a = g[0].abs().float().cpu().numpy()
        a = a.sum(axis=(0, 1)) if ad.kind == "nave" else a.sum(axis=(0, 2))
        times, _ = ad.feature_axes(f, s)
        idx = np.clip(np.round(times / 0.02).astype(int), 0, n_f - 1)
        np.add.at(prof, idx, a)
    return {"profile": prof, "times": np.arange(n_f) * 0.02, "score": float(score)}


# ------------------------------------------------------------------------------- YOLO

def ig_yolo(ad: YoloAdapter, x: np.ndarray, b: np.ndarray, box: Box, steps: int = 32, chunk: int = 8) -> dict:
    """Integrated Gradients of the window score on the letterboxed image, for every window that
    contains the event centre, summed into the shared grid."""
    n_t = N_GRID_T if len(x) == 15000 else len(x) // 25 + 1
    total = np.zeros((129, n_t))
    s_x = s_b = 0.0
    gap = 0.0
    for w0 in ad.windows_for(box, len(x)):
        ix = ad.to_input([ad.image(x, w0)])
        ib = ad.to_input([ad.image(b, w0)])
        grad = torch.zeros_like(ix)
        alphas = (torch.arange(steps, device=ix.device, dtype=torch.float32) + 0.5) / steps
        for i in range(0, steps, chunk):
            a = alphas[i:i + chunk].view(-1, 1, 1, 1)
            img = (ib + a * (ix - ib)).requires_grad_(True)
            sc = ad.window_score(ad.raw(img), box, w0).sum()
            g, = torch.autograd.grad(sc, img)
            grad += g.sum(0, keepdim=True)
        attr = ((ix - ib) * grad / steps)[0].sum(0).float().cpu().numpy()
        with torch.no_grad():
            sx = float(ad.window_score(ad.raw(ix), box, w0))
            sb = float(ad.window_score(ad.raw(ib), box, w0))
        total += bin_image_map(ad, attr, w0, n_t)
        s_x, s_b = max(s_x, sx), max(s_b, sb)
        gap += float(attr.sum() - (sx - sb))
    return {"map": total, "score_x": s_x, "score_b": s_b, "completeness_gap": gap}


def eigencam_yolo(ad: YoloAdapter, x: np.ndarray, box: Box, layer: str = "n3") -> np.ndarray:
    """EigenCAM on one layer for the windows that contain the event, on the shared grid (class-agnostic)."""
    n_t = N_GRID_T if len(x) == 15000 else len(x) // 25 + 1
    total = np.zeros((129, n_t))
    for w0 in ad.windows_for(box, len(x)):
        with torch.no_grad():
            A = ad.layer_outputs(ad.to_input([ad.image(x, w0)]), {layer: YOLO_LAYERS[layer]})[layer][0]
        C, h, w = A.shape
        M = A.reshape(C, h * w).T.float()
        _, _, V = torch.linalg.svd(M, full_matrices=False)
        cam = (M @ V[0]).reshape(h, w)
        if cam.sum() < 0:
            cam = -cam
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam[None, None], size=(ad.lb["H"], ad.lb["W"]), mode="bilinear",
                                              align_corners=False)[0, 0].cpu().numpy()
        total += bin_image_map(ad, cam / max(cam.sum(), 1e-12), w0, n_t)
    return total


def input_gradient_yolo(ad: YoloAdapter, x: np.ndarray, box: Box) -> dict:
    """|d score / d image| summed over rows and channels, per image column, on the clip's time axis
    (receptive field, idea 8)."""
    n_f = len(x) // 5 + 1
    prof = np.zeros(n_f)
    best = 0.0
    for w0 in ad.windows_for(box, len(x)):
        img = ad.to_input([ad.image(x, w0)]).requires_grad_(True)
        sc = ad.window_score(ad.raw(img), box, w0).sum()
        g, = torch.autograd.grad(sc, img)
        col = g[0].abs().sum(dim=(0, 1)).float().cpu().numpy()
        X = np.arange(len(col))
        t = ad.pixel_time(X + 0.5, w0)
        ok = (X >= ad.lb["left"]) & (X < ad.lb["left"] + ad.lb["nw"])
        idx = np.clip(np.round(t[ok] / 0.02).astype(int), 0, n_f - 1)
        np.add.at(prof, idx, col[ok])
        best = max(best, float(sc.detach()))
    return {"profile": prof, "times": np.arange(n_f) * 0.02, "score": best}
