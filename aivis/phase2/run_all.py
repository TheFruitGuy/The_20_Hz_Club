"""Run Phase II in order (every step is resumable: run it again after an interruption).

    python -m aivis.phase2.run_all --device cuda [--steps evidence span ...] [--workers 8]
    python -m aivis.phase2.run_all --test        # everything on a small synthetic data tree (CPU, about 30 min)

Steps (ai-interactions/preregistration.md and scripts/phase2_runs.sh have the details):
    check       the adapters against the Phase I outputs (must say ok before anything else)
    events      the draft event set (skipped when results/phase2/event_set.csv is frozen)
    evidence    idea 7      span      idea 8      represent   idea 9
    specific    idea 10     neighbours idea 11    dynamics    idea 12 (only with --nave-runs)
    pitch       Z-call pitch of the training sites against NAVE's window (CPU)
    epochs      NAVE epoch checkpoints: labels and probes per epoch, then the report (aivis.phase2.epochs)
    faint       W24, the shared misses against the SNR probe curves (CPU, Phase I tables)
    readout     W25 and W27, probes at the output's false-alarm rate, training neighbours of the dev labels
    stimuli     W26, pure tones and time-reversed calls
    weights     W28, which parts of NAVE are switched off (weight norms of every checkpoint, CPU)
    lstm        W29 to W31, Whale-VAD's BiLSTM: weights, memory of its units, readout, unit ablation (CPU)
    context     W32 to W34, misses and false alarms without context, call neighbours, context level
    norm        W35, W36, the context level with frozen normalisation, fin whale pulse trains
    level       W37 to W39, the context level in real recordings, its distance, shorter tiles
    atlas       W40 to W43, false-alarm atlas, unit atlas, call types across layers, training paths
    figures     all figures                        explorer    the HTML event explorer
--test makes a synthetic tree (aivis.phase2.synthetic) in the scratch folder given by --test-root, points
AIVIS_DATA, AIVIS_OUTPUTS and AIVIS_RESULTS at it and runs every step with tiny settings and a randomly
initialised YOLO. It only shows that the code runs; nothing in it means anything.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

STEPS = ["check", "events", "evidence", "span", "represent", "specific", "neighbours", "dynamics", "pitch", "epochs",
         "faint", "readout", "stimuli", "weights", "lstm", "context", "norm", "level", "atlas", "neurons", "lecture", "figures", "explorer"]


def say(msg):
    print(f"[run_all] {msg}", flush=True)


def plan(a) -> dict[str, list[list[str]]]:
    """Command lines (module and arguments) of every step."""
    t = ["--test"] if a.test else []
    dev = ["--device", a.device]
    small = a.test
    w = ["--workers", str(a.workers)]
    return {
        "check": [["check"] + dev + t + (["--events", "6"] if small else [])],
        "events": [["events", "build"]],
        "evidence": [["evidence", "all"] + dev + t + (["--masks", "16", "--chunk", "16", "--ig-steps", "2", "--batch", "8",
                                                       "--workers", "0", "--per-category", "1", "--sanity-every", "2",
                                                       "--categories", "ref_hit_all", "kerg_z_drift", "tile_edge", "fa_shared"]
                                                      if small else w)],
        "span": [["span", "run"] + dev + t + (["--limit", "3", "--batch", "4"] if small else w)],
        "represent": [["represent", "all"] + dev + t + (["--per-cell", "8", "--bg-per-site", "6", "--batch", "4", "--folds", "2",
                                                          "--cka-n", "120", "--nave-seeds"] if small else [])],
        "specific": [["specific", "run"] + dev + t + (["--limit", "1", "--tiles-per-site", "3", "--n-states", "3"] if small else [])],
        "neighbours": [["neighbours", "all"] + dev + t + (["--per-cell", "3", "--negatives", "30", "--batch", "4"] if small else [])],
        "dynamics": [["dynamics", "nave", "--runs", *a.nave_runs] + dev + (["--n-labels", "8", "--batch", "2"] if small else []),
                     ["dynamics", "summary"]] if a.nave_runs else [],
        "pitch": [] if small else [["pitch"]],
        "epochs": [] if small else [["epochs", "labels"] + dev, ["epochs", "probes"] + dev, ["epochs", "report"]],
        "faint": [["faint"]],
        "weights": [["weights"]],
        "lstm": [["lstm", "all"] + (["--limit", "3"] if small else [])],
        "context": [["context", step] + dev + t + (["--calls-per-class", "3", "--batch", "4", "--limit", "2"] if small else [])
                    for step in ("misses", "make", "run", "report", "level")],
        "norm": [["norm", step] + dev + t + (["--calls-per-class", "4", "--batch", "4", "--limit", "2"] if small else [])
                 for step in ("trains", "freeze", "depth", "example", "make", "run", "report")],
        "level": [["level", step] + dev + t + (["--limit", "6"] if small else []) for step in ("dev", "distance", "tiles")],
        "atlas": [["atlas", step] + dev + t + (["--fa-per-cell", "20", "--k", "4"] if small else [])
                  for step in ("paths", "heat", "units", "fa", "avg")],
        "neurons": [["neurons", "all"] + dev + t + (["--steps", "3"] if small else [])],
        "lecture": [["lecture", "all"] + dev + (["--quick"] if small else [])],
        "readout": [["readout", step] + dev + t + (["--neg-per-cell", "4", "--batch", "4", "--k", "3", "--sheet-per-cell", "2",
                                                    "--nave-seeds"] if small else [])
                    for step in ("items", "extract", "report", "knn", "sheet")],
        "stimuli": [["stimuli", step] + dev + t + (["--calls-per-class", "2", "--batch", "4", "--no-seeds", "--no-aug"]
                                                   if small else []) for step in ("make", "run", "report")],
        "figures": [["figures"]],
        "explorer": [["explorer"]],
    }


def inner(a) -> None:
    from . import events
    steps = plan(a)
    for s in a.steps:
        if s == "events" and events.FROZEN.exists():
            say("events: frozen set exists, not rebuilt")
            continue
        if not steps[s]:
            say(f"{s}: skipped" + (" (no --nave-runs)" if s == "dynamics" else " (not in test mode)" if a.test else ""))
            continue
        t0 = time.time()
        say(f"--- {s}")
        for cmd in steps[s]:
            # every step in its own process, so memory and worker pools of one step never pile up
            subprocess.run([sys.executable, "-m", f"aivis.phase2.{cmd[0]}", *cmd[1:]], check=True)
        say(f"--- {s} done in {(time.time() - t0) / 60:.1f} min")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--nave-runs", nargs="*", default=[], help="NAVE training run folders with nave_epoch_*.pt (idea 12)")
    p.add_argument("--test", action="store_true")
    p.add_argument("--test-root", help="where the synthetic tree goes (default: a new temporary folder)")
    p.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.test and not a.inner:
        root = Path(a.test_root or tempfile.mkdtemp(prefix="aivis_p2test_")).resolve()
        env = dict(os.environ, AIVIS_DATA=str(root / "data"), AIVIS_OUTPUTS=str(root / "outputs"), AIVIS_RESULTS=str(root / "results"))
        if not (root / "outputs" / "phase1" / "tables" / "labels_wide_loso.parquet").exists():
            subprocess.run([sys.executable, "-m", "aivis.phase2.synthetic", "--root", str(root)], env=env, check=True)
        runs = []
        if "dynamics" in a.steps:
            run_dir = root / "nave_run"
            run_dir.mkdir(exist_ok=True)
            from .. import paths
            for k in (1, 2):
                f = run_dir / f"nave_epoch_{k:02d}.pt"
                if not f.exists():
                    f.write_bytes(paths.weights("nave").read_bytes())
            runs = [str(run_dir)]
        cmd = [sys.executable, "-m", "aivis.phase2.run_all", "--inner", "--test", "--device", "cpu" if a.device == "auto" else a.device,
               "--steps", *a.steps] + (["--nave-runs", *runs] if runs else [])
        say(f"test mode in {root}")
        subprocess.run(cmd, env=env, check=True)
        say(f"test run finished; outputs in {root}")
        return
    from . import common
    a.device = common.device(a.device)
    inner(a)


if __name__ == "__main__":
    main()
