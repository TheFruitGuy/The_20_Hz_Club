"""W67, W79: retrain NAVE so that the 24 to 28 Hz band carries no D evidence (ai-interactions/preregistration.md).

    python -m aivis.phase2.train_band --seed 0 [--p 0.8] [--workers 8]                     # W67, band flattened
    python -m aivis.phase2.train_band --seed 0 --mode transplant                            # W79, band transplanted
    python -m aivis.phase2.train_band --seed 0 --epochs 1 --out /tmp/band_test      # quick check

Everything is NAVE's own training (external/NAVE-SED/nave_train.py, unchanged: kernel 153, same data, epochs,
validation and model selection), like the AUG runs of Phase I (aivis.phase1.train_aug). The only change: in the
training loader, each segment that holds a D label and no Z label gets, with probability p, its 24 to 28 Hz band
flattened (STFT magnitude set to the per-frame median of 20 to 24 and 28 to 32 Hz, phase kept, the W48 operation).
D must then be found without the band, while Z-calls and call-free segments keep it. Validation and threshold
tuning see the original audio.

W79 (--mode transplant): the flat band of W67 only ever came with a D label, so the flattening itself could become a
D cue. Here the band's magnitude comes from a random segment of the same batch that holds no label at all, scaled per
frame by the ratio of the two segments' side bands (20 to 24 and 28 to 32 Hz), phase kept: the band then looks like
call-free audio at the segment's own level. Runs are tagged trans2428 instead of band2428.

Runs go to outputs/phase2/band_runs/nave_s<seed>_pcen1_fdy1_k153_band2428_<time>/ (nave_best.pt, every epoch).
The checkpoint's config records band_flatten, band_p and band_rule.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

from .. import paths

BAND_ROOT = paths.OUTPUTS / "phase2" / "band_runs"
BAND, SIDE_HZ, N_FFT, HOP = (24.0, 28.0), 4.0, 256, 32


def flatten_band(x: torch.Tensor, sr: int = 250, band: tuple[float, float] = BAND) -> torch.Tensor:
    """Rows of x (rows, samples) with the band's STFT magnitude set to the per-frame median of its side bands."""
    win = torch.hann_window(N_FFT, device=x.device)
    X = torch.stft(x.float(), N_FFT, HOP, window=win, return_complex=True)
    f = torch.fft.rfftfreq(N_FFT, 1.0 / sr).to(x.device)
    lo, hi = band
    sel = (f >= lo) & (f <= hi)
    side = ((f >= lo - SIDE_HZ) & (f < lo)) | ((f > hi) & (f <= hi + SIDE_HZ))
    mag = X.abs()
    ph = X / mag.clamp_min(1e-20)
    new = mag.clone()
    new[:, sel] = mag[:, side].median(dim=1).values[:, None, :].expand(-1, int(sel.sum()), -1)
    return torch.istft(new * ph, N_FFT, HOP, window=win, length=x.shape[-1]).to(x.dtype)


def transplant_band(x: torch.Tensor, donors: torch.Tensor, sr: int = 250, band: tuple[float, float] = BAND) -> torch.Tensor:
    """Rows of x with the band's STFT magnitude taken from the matching donor rows, scaled per frame by the ratio of
    x's side-band median to the donor's (x's phase kept)."""
    win = torch.hann_window(N_FFT, device=x.device)
    X = torch.stft(x.float(), N_FFT, HOP, window=win, return_complex=True)
    Y = torch.stft(donors.float(), N_FFT, HOP, window=win, return_complex=True)
    f = torch.fft.rfftfreq(N_FFT, 1.0 / sr).to(x.device)
    lo, hi = band
    sel = (f >= lo) & (f <= hi)
    side = ((f >= lo - SIDE_HZ) & (f < lo)) | ((f > hi) & (f <= hi + SIDE_HZ))
    mx, my = X.abs(), Y.abs()
    ph = X / mx.clamp_min(1e-20)
    gain = mx[:, side].median(dim=1).values / my[:, side].median(dim=1).values.clamp_min(1e-20)
    new = mx.clone()
    new[:, sel] = my[:, sel] * gain[:, None, :]
    return torch.istft(new * ph, N_FFT, HOP, window=win, length=x.shape[-1]).to(x.dtype)


class BandLoader:
    """Wraps NAVE's training loader: flattens (W67) or transplants (W79) the band in eligible segments before they
    reach the model."""

    def __init__(self, loader, d_idx: int, z_idx: int, p: float, gen: torch.Generator, counts: dict,
                 mode: str = "flatten"):
        self.loader, self.d, self.z, self.p, self.gen, self.counts = loader, d_idx, z_idx, p, gen, counts
        self.mode = mode

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for audio, targets, mask, extra in self.loader:
            has_d = (targets[..., self.d] > 0).reshape(targets.shape[0], -1).any(1)
            has_z = (targets[..., self.z] > 0).reshape(targets.shape[0], -1).any(1)
            elig = has_d & ~has_z
            pick = elig & (torch.rand(len(elig), generator=self.gen) < self.p)
            self.counts["segments"] += int(len(elig))
            self.counts["eligible"] += int(elig.sum())
            if self.mode == "transplant" and bool(pick.any()):
                free = torch.nonzero(~(targets > 0).reshape(targets.shape[0], -1).any(1)).flatten()
                if len(free) == 0:
                    self.counts["no_donor"] += int(pick.sum())
                    pick = torch.zeros_like(pick)
                else:
                    donor = free[torch.randint(len(free), (int(pick.sum()),), generator=self.gen)]
            self.counts["flattened"] += int(pick.sum())
            if bool(pick.any()):
                audio = audio.clone()
                if self.mode == "transplant":
                    audio[pick] = transplant_band(audio[pick], audio[donor])
                else:
                    audio[pick] = flatten_band(audio[pick])
            yield audio, targets, mask, extra


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--p", type=float, default=0.8, help="share of eligible segments (D label, no Z label) flattened")
    p.add_argument("--workers", type=int, default=8, help="data loader workers (NAVE's default is 16)")
    p.add_argument("--mode", choices=["flatten", "transplant"], default="flatten",
                   help="flatten the band (W67) or transplant it from a call-free segment of the batch (W79)")
    p.add_argument("--epochs", type=int, help="override NAVE's 40 epochs (only for a quick test run)")
    p.add_argument("--out", help="other output folder (for a quick test run)")
    a = p.parse_args(argv)

    os.environ.setdefault("NAVE_DATA_ROOT", str(paths.DEV))
    paths.use_repo("nave")
    import nave_config as cfg     # noqa: E402
    import nave_train as nt       # noqa: E402

    cfg.OUTPUT_DIR = Path(a.out) if a.out else BAND_ROOT
    cfg.NUM_WORKERS = a.workers
    if a.epochs:
        cfg.EPOCHS = a.epochs
    orig_tag, orig_conf = cfg.ablation_tag, cfg.ablation_config
    suffix = "_band2428" if a.mode == "flatten" else "_trans2428"
    cfg.ablation_tag = lambda: orig_tag() + suffix
    cfg.ablation_config = lambda: {**orig_conf(), "band_flatten": list(BAND), "band_p": a.p, "band_mode": a.mode,
                                   "band_rule": "segments with a D label and no Z label"}

    gen = torch.Generator().manual_seed(20_000 + a.seed)
    counts = {"segments": 0, "eligible": 0, "flattened": 0, "no_donor": 0}
    d_idx, z_idx = cfg.CALL_TYPES_3.index("d"), cfg.CALL_TYPES_3.index("bmabz")
    orig_train_epoch = nt._train_epoch
    word = "flattened" if a.mode == "flatten" else "transplanted"

    def train_epoch(model, spec_extractor, loader, *args, **kw):
        out = orig_train_epoch(model, spec_extractor, BandLoader(loader, d_idx, z_idx, a.p, gen, counts, a.mode), *args, **kw)
        print(f"[train_band] so far {counts['flattened']} of {counts['eligible']} eligible segments {word} "
              f"({counts['segments']} segments seen, {counts['no_donor']} without a donor)", flush=True)
        return out

    nt._train_epoch = train_epoch
    Path(cfg.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    print(f"[train_band] seed {a.seed}, 24-28 Hz {word} in {a.p:.0%} of the segments with a D label and no Z label, "
          f"runs in {cfg.OUTPUT_DIR}", flush=True)
    sys.argv = ["nave_train", "--seed", str(a.seed)]
    nt.main()


if __name__ == "__main__":
    main()
