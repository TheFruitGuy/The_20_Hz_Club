"""Which Z-call pitches did NAVE train on? The pitch of every training site-year against NAVE's pitch window (W21).

    python -m aivis.phase2.pitch [--per-site 300]      # CPU, reads train and validation audio

Z-calls are the fine labels bma and bmz, as in the drift measurement of Phase I (zcall_peak_by_year). Pitch of a
call: the peak of its power spectrum between 23 and 29 Hz over the whole label (Hann window, 16384-point FFT),
the same method. Up to --per-site calls per site-year (fixed seed).

The window comes from the Phase I shift probe: NAVE (seed 666), BMABZ probe calls, the shifts where detection
stays at or above 0.5 (linear interpolation, as aivis.phase1.slidefigs.nave_window), anchored at the median
pitch of the dev Z-calls (Kerguelen 2014/15). It is relative to each probe call, so in hertz it is an
approximation that holds for calls near the dev pitch.

Tables: train_zcall_pitch (split, dataset, year, label_id, fine, weight, hz; weight = Z-calls of the
site-year per sampled call, for pooled shares that follow the training data) and train_zcall_window (lo_hz, hi_hz, dev_hz).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import soundfile as sf

from .. import paths
from . import common

N_FFT = 16384


def tag(msg):
    common.say("pitch", msg)


def peak_hz(split: str, site: str, fn: str, s: float, e: float) -> float:
    with sf.SoundFile(str(paths.audio_dir(split) / site / fn)) as f:
        f.seek(max(0, int(s * common.SR)))
        x = f.read(int((e - s) * common.SR), dtype="float32")
    if len(x) < common.SR:
        return np.nan
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=N_FFT)) ** 2
    fr = np.fft.rfftfreq(N_FFT, 1 / common.SR)
    sel = (fr >= 23) & (fr <= 29)
    return float(fr[sel][np.argmax(X[sel])])


def window_hz(dev_hz: float) -> tuple[float, float]:
    from ..phase1 import slidefigs
    lo, hi = slidefigs.nave_window()
    return dev_hz + lo, dev_hz + hi


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-site", type=int, default=300)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(argv)
    from ..phase1 import core
    rows = []
    for split in ("train", "validation"):
        for site in paths.SITES[split]:
            g = core.load_labels(split, [site])
            g = g[g.fine.isin(["bma", "bmz"])]
            if not len(g):
                tag(f"{site}: no Z-calls")
                continue
            n = min(a.per_site, len(g))
            for r in g.sample(n, random_state=a.seed).itertuples():
                rows.append({"split": split, "dataset": site, "year": int(site[-4:]), "label_id": getattr(r, "label_id", -1),
                             "fine": r.fine, "weight": len(g) / n,
                             "hz": peak_hz(split, site, r.filename, r.start_s, r.end_s)})
            tag(f"{site}: {min(a.per_site, len(g))} of {len(g)} Z-calls")
    t = pd.DataFrame(rows).dropna(subset=["hz"])
    common.save_table(t, "train_zcall_pitch")
    dev_hz = float(t[t.dataset.isin(["kerguelen2014", "kerguelen2015"])].hz.median())
    lo, hi = window_hz(dev_hz)
    common.save_table(pd.DataFrame([{"dev_hz": dev_hz, "lo_hz": lo, "hi_hz": hi}]), "train_zcall_window")
    tr = t[t.split == "train"]
    tag(f"NAVE window {lo:.2f} to {hi:.2f} Hz (dev pitch {dev_hz:.2f} Hz)")
    tag("training Z-calls: median pitch per site-year and share inside / below / above the window:\n"
        + tr.groupby("dataset").hz.agg(median="median", inside=lambda h: ((h >= lo) & (h <= hi)).mean(),
                                       below=lambda h: (h < lo).mean(), above=lambda h: (h > hi).mean(),
                                       n="size").round(2).to_string())
    w = tr.weight / tr.weight.sum()                  # each sampled call stands for its share of the site's Z-calls
    tag(f"all training Z-calls, weighted by how many each site has: inside {(w * ((tr.hz >= lo) & (tr.hz <= hi))).sum():.1%}, "
        f"below {(w * (tr.hz < lo)).sum():.1%}, above {(w * (tr.hz > hi)).sum():.1%}")


if __name__ == "__main__":
    main()
