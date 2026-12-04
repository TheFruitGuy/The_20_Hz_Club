"""Shared pieces for Phase II: folders, the clip convention, the shared STFT grid and audio reading.

Clips. Every Phase II analysis looks at a 60 s clip with the event centre at 37.5 s, the same position as
the Phase I probes: inside one NAVE tile, inside the second Whale-VAD tile (28 to 58 s) and inside two
YOLO windows (15 to 45 s and 30 to 60 s), away from all their edges. Each model then runs its own
pipeline on the clip (tiling, windows, front end), so the clip is the shared input.

Shared grid. Relevance maps of all three models live on one STFT grid: 256-sample Hann window
(1.024 s), hop 25 samples (0.1 s), 129 bins of 0.977 Hz, frame t centred at t * 0.1 s (centre=True).
The masking in idea 7 is done on this STFT and inverted back to audio, so all models see the same edit.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from .. import paths

# full float32 everywhere in Phase II: TF32 convolutions on the server GPUs move probabilities by a few 1e-3
# against the Phase I outputs (check.py) and would add noise to the gradient maps
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

SR = 250
CLIP_S = 60.0
CENTRE_S = 37.5
N_CLIP = int(CLIP_S * SR)

ROOT = paths.OUTPUTS / "phase2"
TABLES = ROOT / "tables"
P1_TABLES = paths.OUTPUTS / "phase1" / "tables"
RESULTS = Path(os.environ.get("AIVIS_RESULTS", paths.ROOT / "results")) / "phase2"   # test mode points it elsewhere
FIGURES = RESULTS / "figures"

MODELS = ("yolo", "whalevad", "nave")
MODEL_NAMES = {"yolo": "YOLO", "whalevad": "Whale-VAD", "nave": "NAVE"}
COLOURS = {"yolo": "#8A949C", "whalevad": "#026E97", "nave": "#E8702A"}     # as on the Phase I slides
CLASSES = paths.CLASSES
CLASS_COLOURS = {"bmabz": "#2E7D32", "d": "#C62828", "bp": "#3F51B5"}

# shared STFT grid
NFFT = 256
HOP = 25
GRID_HOP_S = HOP / SR                      # 0.1 s
GRID_FREQS = np.arange(NFFT // 2 + 1) * SR / NFFT
N_GRID_T = N_CLIP // HOP + 1               # 601 frames for a 60 s clip
FRAME_HOP_S = 0.02                         # frame step of Whale-VAD and NAVE


def say(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", flush=True)


def device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ensure(*folders: Path) -> None:
    for f in folders:
        Path(f).mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def save_table(df: pd.DataFrame, name: str) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / f"{name}.parquet"
    tmp = out.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    return out


def load_table(name: str, phase: int = 2) -> pd.DataFrame:
    base = TABLES if phase == 2 else P1_TABLES
    f = base / f"{name}.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing" + (" (run the Phase I builds first)" if phase == 1 else ""))
    return pd.read_parquet(f)


class Timer:
    def __init__(self, tag: str, every_s: float = 60.0):
        self.tag, self.every, self.t0, self.last = tag, every_s, time.time(), 0.0

    def tick(self, i: int, n: int, extra: str = "") -> None:
        now = time.time() - self.t0
        if now - self.last >= self.every or i == n:
            self.last = now
            eta = now / max(i, 1) * (n - i)
            say(self.tag, f"{i}/{n} {extra} ({now / 60:.1f} min, about {eta / 60:.1f} min left)")


# ------------------------------------------------------------------------------- audio

def audio_path(split: str, site: str, filename: str) -> Path:
    return paths.audio_dir(split) / site / filename


def file_duration(split: str, site: str, filename: str) -> float:
    info = sf.info(str(audio_path(split, site, filename)))
    return info.frames / info.samplerate


def read(split: str, site: str, filename: str, t0: float, dur: float) -> np.ndarray:
    """dur seconds from t0 (file seconds) as float64. Parts before the file start or after its end are
    zeros, so the clip keeps its position (unlike a plain seek, which would shift it)."""
    n = int(round(dur * SR))
    out = np.zeros(n, dtype=np.float64)
    with sf.SoundFile(str(audio_path(split, site, filename))) as f:
        if f.samplerate != SR:
            raise ValueError(f"{filename}: {f.samplerate} Hz, expected {SR}")
        s = int(round(t0 * SR))
        a = max(0, s)
        if a >= f.frames:
            return out
        f.seek(a)
        x = f.read(min(n - (a - s), f.frames - a), dtype="float32", always_2d=True)[:, 0]
    out[a - s:a - s + len(x)] = x
    return out


# ------------------------------------------------------------------------- shared STFT

_WINDOWS: dict = {}


def _window(dev) -> torch.Tensor:
    key = str(dev)
    if key not in _WINDOWS:
        _WINDOWS[key] = torch.hann_window(NFFT, device=dev, dtype=torch.float64)
    return _WINDOWS[key]


def stft(x: torch.Tensor) -> torch.Tensor:
    """(B, n) float -> (B, 129, T) complex128 on the shared grid."""
    x = x.to(torch.float64)
    return torch.stft(x, NFFT, HOP, NFFT, _window(x.device), center=True, return_complex=True)


def istft(X: torch.Tensor, n: int) -> torch.Tensor:
    return torch.istft(X, NFFT, HOP, NFFT, _window(X.device), center=True, length=n)


def grid_times(n_frames: int = N_GRID_T) -> np.ndarray:
    return np.arange(n_frames) * GRID_HOP_S


def power_db(x: np.ndarray) -> np.ndarray:
    """Log power on the shared grid (129, T) for display."""
    X = stft(torch.from_numpy(np.asarray(x, dtype=np.float64))[None])[0].abs().pow(2).numpy()
    return 10 * np.log10(X + 1e-12)


def region_masks(t0: float, t1: float, f0: float, f1: float, n_t: int = N_GRID_T,
                 pad_t: float = 0.0) -> dict[str, np.ndarray]:
    """Boolean masks (129, n_t) on the shared grid for an event box in clip seconds and Hz.

    box         inside the time span and the band
    band_before same band, before the event        band_after  same band, after the event
    off_band    outside the band during the event  elsewhere   outside the band and outside the event
    The five parts cover the grid exactly once."""
    t = grid_times(n_t)[None, :]
    f = GRID_FREQS[:, None]
    in_t = (t >= t0 - pad_t) & (t <= t1 + pad_t)
    in_f = (f >= f0) & (f <= f1)
    m = {"box": in_t & in_f,
         "band_before": (t < t0 - pad_t) & in_f,
         "band_after": (t > t1 + pad_t) & in_f,
         "off_band": in_t & ~in_f,
         "elsewhere": ~in_t & ~in_f}
    return {k: np.broadcast_to(v, (len(GRID_FREQS), n_t)).copy() for k, v in m.items()}


REGIONS = ("box", "band_before", "band_after", "off_band", "elsewhere")


def shares(rel: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    """Share of the positive relevance in each region (sums to 1 when there is positive relevance)."""
    pos = np.clip(np.nan_to_num(rel), 0, None)
    tot = pos.sum()
    if tot <= 0:
        return {k: np.nan for k in masks}
    return {k: float(pos[m].sum() / tot) for k, m in masks.items()}


def area_shares(masks: dict[str, np.ndarray]) -> dict[str, float]:
    """Share of the grid area of each region: what a relevance spread evenly would give."""
    n = sum(m.sum() for m in masks.values())
    return {k: float(m.sum() / n) for k, m in masks.items()}


def resample_map(m: np.ndarray, src_t: np.ndarray, src_f: np.ndarray, n_t: int = N_GRID_T) -> np.ndarray:
    """Bring a (F_src, T_src) map with given bin centres onto the shared grid by linear interpolation
    along time and frequency (nearest outside the source range). Used for gradient maps of the models'
    own front ends."""
    from scipy.interpolate import RegularGridInterpolator
    src_t, src_f = np.asarray(src_t, float), np.asarray(src_f, float)
    ot, of = np.argsort(src_t), np.argsort(src_f)
    m = np.asarray(m, float)[of][:, ot]
    interp = RegularGridInterpolator((src_f[of], src_t[ot]), m, bounds_error=False, fill_value=None)
    ff, tt = np.meshgrid(GRID_FREQS, grid_times(n_t), indexing="ij")
    ff = np.clip(ff, src_f.min(), src_f.max())
    tt = np.clip(tt, src_t.min(), src_t.max())
    return interp(np.stack([ff, tt], axis=-1))


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    a, b = np.ravel(a), np.ravel(b)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(spearmanr(a[ok], b[ok]).statistic)
