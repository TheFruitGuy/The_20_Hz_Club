# Phase II: important AI interactions (AI-aided pair)

Phase II question: can NAVE recover from the Z-call pitch drift found in Phase I, and can its thresholds be
set on a new site without labels? Tool: Claude (Anthropic) as a coding agent with access to the project
folder, run on a laptop GPU. Used for: writing part of the scripts and confirming the results.

Each entry: what we asked for, what the AI produced, and what we decided.

## 1. Drift fix: shift+max (five seeds)

- **We asked for:** a test of whether NAVE gets its Z-calls back when the dev audio is shifted down by
  0.5 Hz (about the size of the drift) and the audio shifted up is run as well, with the frame-wise
  maximum taken over all passes. Five seeds, dev sites, thresholds tuned leave-one-site-out.
- **AI produced:** `drift_recovery.py` (cached per pass, resumable, bootstrap intervals). BMABZ recall
  0.245 → 0.593 and BMABZ F1 0.362 → 0.516. Macro B 0.499 without drift, 0.430 with drift and 0.463 with
  shift+max on BMABZ only (0.468 with all classes). Cost of the drift −0.069 [−0.081, −0.054], recovery
  +0.032 [0.018, 0.044], cost without drift +0.003.
- **We decided:** use it for BMABZ only, because D and BP lose precision when their audio is shifted.

## 2. Drift fix: DC offset, off-grid drift and chained shifts (02.12.2026)

- **We asked for:** scripts for two specific questions: does the DC offset of the shift cause the
  extra D and BP false alarms, and does the fix hold for a drift that is not in the shift set, such as
  −0.75 Hz. Seed 666, on the GPU, in parallel.
- **AI produced:** `drift_dc_offset_chained_shift.py`: mean removal or a 2 Hz high-pass before the
  shift, and shifts applied to the already drifted audio. Mean removal brings D precision from 0.392 to
  0.480 (0.536 without drift) and BP F1 from 0.475 to 0.527 (0.530 without drift). Chained shifts take
  recall from 0.274 to 0.562 at −0.5 Hz and from 0.090 to 0.551 at −0.75 Hz.
- **We decided:** report the chained numbers next to the 0.593, and call 0.593 an upper bound, because
  the maximum there contains the undrifted audio. The DC offset is the explanation we keep for the extra
  D and BP false alarms. These checks are seed 666 only.

## 3. Threshold rule without labels

- **We asked for:** a threshold for a new site without labels, and a test over the five seeds.
- **AI produced:** `label_free_threshold_rule.py`: the held-out site gets the threshold whose detections
  per hour are closest to the rate of the other two sites at their best threshold. BMABZ macro B goes
  0.501 → 0.526 and BMABZ F1 0.519 → 0.594.
- **We decided:** use the rule for BMABZ only. D and BP keep their tuned thresholds.

## 4. How we noticed it only works for BMABZ

- **We asked for:** the per-class results.
- **AI produced:** `threshold_rule_per_class.py`, which reads the saved folds and gives all classes: macro
  B 0.454 with the rule on all three classes (worse in 5 of 5 seeds), D F1 0.435 → 0.410, BP F1
  0.518 → 0.327. Labels per hour differ by 1.7 times between sites for BMABZ and by 12 times for BP.
- **We decided:** state the limit in the README: the rule assumes a similar call rate at every site.

## Failure patterns we noticed

- **A gain reported without its limit.** The +0.025 macro B from the threshold rule was shown for BMABZ
  only. The all-class version was in the saved table all along and fails: macro B 0.454, worse in 5 of 5
  seeds, BP F1 0.518 → 0.327. 
- **A best case as the headline.** BMABZ recall 0.245 → 0.593 includes the undrifted audio in the
  maximum. The chained test, which shifts the drifted audio itself, gave 0.274 → 0.562 at −0.5 Hz and
  0.090 → 0.551 at −0.75 Hz, so 0.593 is now stated as an upper bound.

## What worked

- **DC offset.** Claude said the extra false alarms on D and BP came from the DC offset of the shifted
  audio, before checking it. I then had Claude test it: removing the file mean before shifting fixed
  most of the precision loss on D and BP. The explanation was right, but it was a guess when Claude
  first gave it.
- **The 0.506 against 0.518 gap.** Our no-drift BMABZ F1 was 0.506 and theirs 0.518. We pasted our teammate's
  seed 1 counts into the chat, and the AI recomputed the pooled F1 at both thresholds. It found a
  near-tie at kerguelen2014 (0.5487 at 0.90, 0.5490 at 0.95) and showed that decoding and the picking
  rule were the same on both sides.
