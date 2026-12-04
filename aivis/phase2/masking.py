"""Masks on the shared STFT grid and the audio they make (idea 7).

A mask M on the grid (129 bins x 601 frames for a 60 s clip) keeps the clip where M = 1 and puts the
STFT of call-free background from the same file where M = 0:  X_masked = M X + (1 - M) B, then the
inverse STFT gives the audio that every model runs its own pipeline on.

RISE masks (Petsiuk et al. 2018): a coarse random binary grid (cells of about 1 s x 4 Hz, each cell
kept with probability p), bilinearly upsampled with a random sub-cell shift, so the masks are smooth.
The same masks are used for all three models of an event (seeded by event and chunk), so the maps are
directly comparable.
"""
from __future__ import annotations

import zlib

import numpy as np
import torch
import torch.nn.functional as F

from .common import GRID_FREQS, GRID_HOP_S, N_CLIP, N_GRID_T, istft, stft

N_F = len(GRID_FREQS)


def seed_of(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def rise_masks(n: int, seed: int, cell_t_s: float = 1.0, cell_f_hz: float = 4.0, p: float = 0.5,
               n_t: int = N_GRID_T, device="cpu") -> torch.Tensor:
    """(n, 129, n_t) float masks in [0, 1]."""
    g = torch.Generator().manual_seed(seed)
    ct = max(1, int(round(cell_t_s / GRID_HOP_S)))
    cf = max(1, int(round(cell_f_hz / (GRID_FREQS[1] - GRID_FREQS[0]))))
    gt, gf = n_t // ct + 2, N_F // cf + 2
    grid = (torch.rand(n, 1, gf, gt, generator=g) < p).float()
    up = F.interpolate(grid, size=(gf * cf, gt * ct), mode="bilinear", align_corners=False)
    ot = torch.randint(0, ct, (n,), generator=g)
    of = torch.randint(0, cf, (n,), generator=g)
    out = torch.empty(n, N_F, n_t)
    for i in range(n):
        out[i] = up[i, 0, of[i]:of[i] + N_F, ot[i]:ot[i] + n_t]
    return out.to(device)


def mix(X: torch.Tensor, B: torch.Tensor, M: torch.Tensor, n: int = N_CLIP) -> torch.Tensor:
    """Audio (k, n) float64 for masks M (k, 129, T): M X + (1 - M) B, inverse STFT."""
    M = M.to(X.device, torch.float64)
    return istft(M * X + (1 - M) * B, n)


def region_mask(kind: str, box, n_t: int = N_GRID_T, margin_s: float = 1.0) -> torch.Tensor:
    """Masks for the interventions (1 = keep the clip, 0 = background).

    box_removed      the event box replaced by background
    box_only         only the event box kept
    band_removed     the event's band replaced over the whole clip
    context_removed  everything outside the event span (+- margin) replaced, all frequencies
    """
    t = torch.arange(n_t) * GRID_HOP_S
    f = torch.from_numpy(GRID_FREQS)
    in_t = ((t >= box.t0) & (t <= box.t1))[None, :]
    in_f = ((f >= box.f0) & (f <= box.f1))[:, None]
    near_t = ((t >= box.t0 - margin_s) & (t <= box.t1 + margin_s))[None, :]
    if kind == "box_removed":
        m = ~(in_t & in_f)
    elif kind == "box_only":
        m = in_t & in_f
    elif kind == "band_removed":
        m = ~in_f.expand(N_F, n_t)
    elif kind == "context_removed":
        m = near_t.expand(N_F, n_t)
    else:
        raise ValueError(kind)
    return m.expand(N_F, n_t).float()


INTERVENTIONS = ("box_removed", "box_only", "band_removed", "context_removed")


class RiseAccumulator:
    """Running sums for the RISE estimates of one model.

    rise       sum_i s_i M_i / (N p): the original estimator (expected score when a cell is kept)
    rise_diff  E[s | cell kept] - E[s | cell covered]: the effect of keeping a cell, centred, so that
               cells that do not matter come out near 0 (used for the shares)"""

    def __init__(self, shape, p: float):
        self.sm = np.zeros(shape)
        self.m = np.zeros(shape)
        self.s = 0.0
        self.n = 0
        self.p = p
        self.scores: list[np.ndarray] = []

    def add(self, scores: np.ndarray, masks: torch.Tensor) -> None:
        M = masks.double().cpu().numpy()
        self.sm += np.tensordot(scores, M, axes=(0, 0))
        self.m += M.sum(0)
        self.s += float(scores.sum())
        self.n += len(scores)
        self.scores.append(np.asarray(scores, np.float32))

    def result(self) -> dict[str, np.ndarray]:
        kept = self.sm / np.maximum(self.m, 1e-9)
        covered = (self.s - self.sm) / np.maximum(self.n - self.m, 1e-9)
        return {"rise": self.sm / (self.n * self.p), "rise_diff": kept - covered}

    def score_stats(self) -> dict[str, float]:
        s = np.concatenate(self.scores) if self.scores else np.zeros(1)
        return {"mask_score_mean": float(s.mean()), "mask_score_sd": float(s.std()), "n_masks": int(self.n)}


def mixed_batch(x: np.ndarray, b: np.ndarray, masks: torch.Tensor, dev) -> torch.Tensor:
    X = stft(torch.from_numpy(np.asarray(x))[None].to(dev))
    B = stft(torch.from_numpy(np.asarray(b))[None].to(dev))
    return mix(X, B, masks.to(dev), len(x))
