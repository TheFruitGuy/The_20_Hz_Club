"""More example minutes for the dashboard: the three models on a few 60 s windows of the test sites.

    python -m aivis.phase2.dashboard_minutes [--only slide d bp z casey] [--device cpu]

Each window is saved as outputs/phase2/lecture/minute_<key>.npz, in the format of lecture example (spectrogram,
labels, which labels each model found, the score curves) plus the file name and the audio of the window, so that the
dashboard can play it. aivis.phase2.dashboard lists every minute file it finds.

The windows: the slide minute, the D and the pulse stretch of W46 (neurons/stretches.parquet), and two windows
searched in the test labels on a 5 s grid: a kerguelen2015 minute with three Z-calls and two A-calls (the most Z-calls
among windows with no label cut at the edge and a median SNR of 4 dB or more) and one of the casey2017 minutes with
the most blue whale D-calls (five).
"""
from __future__ import annotations

import argparse

import numpy as np

from .. import paths
from . import common, lecture

MINUTES = {
    "slide": ("kerguelen2015", "2015-03-30T03-00-00_000.wav", 2594.0),
    "d": ("kerguelen2014", "2014-03-25T01-00-00_000.wav", 1916.0780000686646),
    "bp": ("kerguelen2014", "2014-03-25T01-00-00_000.wav", 401.6300001144409),
    "z": ("kerguelen2015", "2015-03-12T11-00-00_000.wav", 170.0),
    "casey": ("casey2017", "2017-05-21T00-00-00_000.wav", 210.0),
}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(MINUTES), default=list(MINUTES))
    p.add_argument("--device", default="cpu")
    p.add_argument("--test", action="store_true", help="YOLO with random weights (no checkpoint, test data)")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    for key in a.only:
        dataset, filename, t0 = MINUTES[key]
        name = f"minute_{key}"
        lecture._model_outputs(a, dataset, filename, t0, name)
        f = lecture.OUT / f"{name}.npz"
        with np.load(f, allow_pickle=True) as z:
            out = {k: z[k] for k in z.files}
        out["filename"] = np.array(filename)
        out["audio"] = common.read(paths.split_of_site(dataset), dataset, filename, t0, common.CLIP_S).astype(np.float32)
        np.savez_compressed(f, **out)
        print(f"saved {f} ({f.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
