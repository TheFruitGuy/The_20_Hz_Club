# Supplementary results (Phase II)

Results that did not fit into the 10-minute talk. For Phase II the pairs switched formal roles (matching the v5 slides):
**Pair A** (Abhirup Mitra, `k12137014`, and Gaurav Parajuli, `K12455655`, formally AI-aided) owned Q1 (what makes a
model say whale), Q2 (what context it uses), and the drift fix and threshold rule; **Pair B** (Matthias Nagl,
`k01126326`, and Klaus Lex, `k01027570`, formally human-only) owned Q3 (why the models miss calls) and the
context-level ablation. In practice, Matthias implemented and ran the shared Phase II XAI code on the CP servers with
Claude across both pairs' questions (everything except Pair A's standalone drift and threshold-rule scripts); every
test was pre-registered before running. The models are the task's YOLO baseline, Whale-VAD (2025 system) and NAVE
(2026 system), all scored on the three held-out dev sites (casey2017, kerguelen2014, kerguelen2015).

## 1. The Z-call neuron fires on D-calls in the chorus · Pair A · feature visualisation, top examples

![One NAVE neuron per call type: the optimised input on the left, its nine top real snippets on the right](results/phase2/suppl/neurons.png)

Feature visualisation (activation maximisation): starting from real background noise, the input was changed until one
neuron fires as strongly as possible. Next to it are the nine real dev snippets the neuron fires on most (blue frame:
a call of the neuron's own type, grey: anything else; orange: where it fires most, within its call type's band).

- The D-call neuron dreams falling sweeps, and 9 of its 9 top snippets are D-calls. The fin pulse neuron: 8 of 9.
- The Z-call neuron dreams a clean line at 26 Hz, the Z-call tone, but only 1 of its 9 top snippets is a Z-call; 6
  are D-calls and fin downsweeps. What all nine share is the 26 Hz band of the Z chorus at the bottom.
- The 26 Hz tone appears in all 12 optimised inputs, also when the target is D or fin (11 to 13 dB above the
  neighbouring frequencies for D). This led to Q2: does the chorus band help with other calls?

One channel of the released NAVE seed; an illustration, the test of Q2 is in the talk (band removal and retraining).

## 2. NAVE finds D-calls in two ways · Pair A · SpRAy

![SpRAy map of 300 D-calls found by NAVE: one group explained through the call, one through the chorus](results/phase2/suppl/spray_d_strategies.png)

Spectral relevance analysis (SpRAy): the saliency maps of 300 D-calls NAVE found, clustered. Each dot is one call.

- In 58 % of the calls NAVE's D score reacts most to the 26 Hz band of the Z chorus next to the call (orange), in
  42 % to the downsweep itself (blue): a Clever-Hans strategy in the sense of Lapuschkin et al.
- Whale-VAD uses the chorus for a quarter of its D-calls (one of five groups); YOLO's six groups all sit on or next
  to the call, none at 26 Hz.
- The chorus group depends on the site: 78 % of the casey2017 calls, 33 % of kerguelen2015.

## 3. A technique that did not work · Pair A · TCAV

![TCAV scores of four sound concepts for every NAVE block and Whale-VAD layer](results/phase2/suppl/tcav.png)

Testing with concept activation vectors, with four concepts (26 Hz tone, downsweep, pulse train, 102 Hz tone).

- For NAVE every whale-band concept pushes every output up (TCAV 1.00 at block 4), and random directions already
  scatter between 0 and 1, so nothing is significant. The first run had to be fixed, because NAVE's 95 constant
  block 4 channels decided the concept fit.
- Whale-VAD's last layer is selective: each output's own concept scores 1.00, the others 0.00 to 0.20, and its D
  output points away from the 26 Hz tone (0.00).

So TCAV could not answer Q2 for NAVE; saliency maps, band removal and retraining did.

## 4. Call types separate through the layers, D last · Pair A · UMAP projections per layer

![UMAP of the dev items at each depth of NAVE, Whale-VAD and YOLO, coloured by call type](results/phase2/suppl/layers_umap.png)

Projections of the same dev items at each depth, with the silhouette of the three call types (1 = fully apart).

- In NAVE the call types move apart from the stem (0.12) to block 4 (0.51); D-calls are the most mixed type at
  blocks 1 and 2 and only separate at block 4.
- In Whale-VAD the separation stays low (0.28 at the end), and its D-calls stay mixed with the rest, which fits its
  low D recall.

## 5. The DC offset behind the extra false alarms of the drift fix · Pair A · input intervention (mean removal)

The single-sideband shift that simulates the drift (and the shift+max fix) turns the recordings' DC offset into a
slow oscillation that the D and fin outputs react to. Removing the file mean (or a 2 Hz high-pass) before the 0.5 Hz
shift brings fin pulse F1 back to its undrifted value (0.527 against 0.530), recovers about two thirds of the fin
pulse precision loss and 60 % of the D precision loss, and adds 0.017 macro F1. D keeps a gap (F1 0.444 against
0.472). These numbers are seed 666. The four other seeds show the same (mean, threshold step 0.05): mean removal
brings fin pulse F1 from 0.477 to 0.506 against 0.516 undrifted (within 0.005 in three seeds, seed 1 keeps a gap
of 0.035), recovers 60 % of the fin pulse and 56 % of the D precision loss, adds 0.014 macro F1, and D keeps a gap
(F1 0.407 against 0.435).

## 6. A threshold rule without labels · Pair A · detection-rate calibration

![Per-seed macro F1 with the label-free detection-rate threshold rule: gains in all five seeds for BMABZ only, losses in all five seeds for all three classes](results/phase2/suppl/threshold_rule.png)

For a held-out site, the threshold is set so that its detections per hour match those of the two tuning sites at
their best threshold; no labels of the new site are needed. Mean over the five NAVE seeds, leave one site out (dot plot
drawn from Pair A's `results/phase2/csvs/threshold_rule_macro_b.csv` by Matthias's figure script,
`python -m aivis.phase2.deck_options threshold_rule`):

| class | labelled thresholds of the other sites | rule without labels | seeds better |
|---|---|---|---|
| Z/A/B (blue whale) | 0.519 | 0.594 | 5 of 5 |
| D | 0.435 | 0.410 | 1 of 5 |
| fin pulses | 0.518 | 0.327 | 0 of 5 |

Applied to the blue whale class only, macro F1 rises from 0.501 to 0.526 on all five seeds; applied to all three
classes it falls to 0.454. The rule assumes a similar call rate at every site, which holds for blue whale calls
(labels per hour differ by a factor of 1.7 between the dev sites) but not for fin pulses (a factor of 12). Three
site-years, two of them at the same place, so this is exploratory; not tested on 2019/20.

## 7. Louder context, not other calls, holds a call down · Pair B · context ablation

![Detection of a faint call with neighbouring calls, and the retention of hits when the context gets louder or quieter](results/phase2/suppl/context_level.png)

- With everything more than 1 s from a call made 10 dB louder and the call untouched, the models keep 41 % (NAVE),
  60 % (Whale-VAD) and 23 % (YOLO) of their score; at +20 dB almost nothing. A quieter context changes little.
- Two calls of the same type before and after a faint call never raise its detection (at most +0.02).
- With the context of the calls that all three models miss replaced by call-free background, 16 of 49 gain more
  than 0.1 in NAVE's score and 11 cross its threshold, most of them fin pulses in trains.

So it is the level of the surrounding audio, not its content, that matters: a loud stretch around a call can push it
under the threshold, which adds to faintness as a reason for the calls every model misses.

## 8. What separates the calls NAVE finds from those it misses · Pair B · surrogate decision tree

![One decision tree per call type that predicts whether NAVE finds a labelled call; each leaf shows the share of calls found](results/phase2/suppl/surrogate_tree.png)

A surrogate tree (lecture 4): per call type, a small decision tree (three levels) predicts from simple properties of a
label (SNR, duration, pitch, bandwidth, background level, neighbouring calls) whether NAVE finds it. Each leaf shows
the share of calls NAVE found. This was on an earlier version of slide 9 and left the talk for time.

- For Z/A/B calls and fin pulses the first split is SNR: faint calls are missed. For Z/A/B the next split on the faint
  side is pitch (below 24.9 Hz), which fits the narrow pitch window of slides 5 and 6.
- For D-calls the first split is not SNR but duration: of the labels shorter than 1.7 s NAVE finds between 2 % and
  53 %, of the longer ones up to 76 %.
- The label audit explains that split: 81 % of the D labels under 1.7 s are fin whale downsweeps, which are also in
  class D, and 40 % are the copied kerguelen2015 labels (slide 9). NAVE finds 16 % of the fin downsweeps against 53 %
  of the blue whale D-calls.
- The three-level trees keep 94 to 96 % of the cross-validated AUC of a 200-tree boosting model on the same
  features (AUC 0.74, 0.81 and 0.76), so the simple picture loses little.

So the tree did not explain the misses by itself: it pointed at short labels, and only the manual label check showed
that "short" mostly means a different call type and copied labels.
