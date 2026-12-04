# Z-call drift fix at test time (Pair A, Phase II)

Code by Abhirup Mitra: a copy of his scripts in `aivis/phase2/` (state of 02.12.2026), set up to run inside this
repo with its own data, checkpoints and environment, so the four other NAVE seeds can run in parallel (W84). His
originals in `aivis/phase2/` are unchanged. Only these changes:

- outputs and caches go to `outputs/phase2/drift/` (not in git) instead of folders next to the code;
- `drift_dc_offset_chained_shift.py` keeps its threshold sweeps and its two result tables per seed
  (`grid_*/seed<N>/`, `tta_drift_checks_*_seed<N>.csv`), so several seeds can run at the same time and one seed
  never reuses another seed's sweeps;
- `drift_recovery.py` writes `tta_drift_scores_seed<N>.csv` and `tta_drift_contrasts_seed<N>.csv` when it runs one
  seed, for the same reason.

What it tests: the dev audio is shifted down (0.5 or 0.75 Hz, about the Z-call drift between the training years and
2019/20), thresholds stay as tuned on the unshifted dev sites, and NAVE's blue whale output is also computed on the
audio shifted 0.5 and 1 Hz up, keeping the frame-wise maximum ("shift+max"). In the chained version the up-shifts are
applied to the drifted audio, so no clean copy is in the maximum.

Order, per seed (the second step reads the passes and threshold sweeps of the first):

```bash
python aivis/phase2/drift/drift_recovery.py --seeds 0 --device cuda
python aivis/phase2/drift/drift_dc_offset_chained_shift.py --seed 0 --pre mean --device cuda
```

On the server, four seeds in parallel, one GPU each (job `drift` of `scripts/phase2_runs.sh`):

```bash
AIVIS_GPUS="a b c d" bash scripts/phase2_runs.sh drift
```

`--smoke` runs both steps on two files per dev site. Registered as W84 in `ai-interactions/preregistration.md`.
