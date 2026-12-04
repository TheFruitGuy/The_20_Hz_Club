# Reflection on GenAI use, final (Phase I and Phase II)

**Phase I — AI-aided (Pair B):** Matthias Nagl (k01126326), Klaus Lex (k01027570)
**Phase I — human-only (Pair A):** Abhirup Mitra (k12137014), Gaurav Parajuli (K12455655)

**Phase II (roles switched) — AI-aided (Pair A):** Abhirup Mitra (k12137014), Gaurav Parajuli (K12455655)
**Phase II (roles switched) — human-only / human-led (Pair B):** Matthias Nagl (k01126326), Klaus Lex (k01027570)

Team: The 20 Hz Club. In Phase I, Pair B worked AI-aided while Pair A worked strictly human-only. For Phase II the
pairs switched roles: Pair A took the AI-aided role to scale the Phase II XAI analyses (Q1, Q2: ICE curves, feature
visualisation, saliency, SpRAy, TCAV, UMAP, and five-seed chorus-band retraining) alongside test-time drift mitigation
(`shift+max`, DC-offset mean removal) and label-free threshold calibration, while Pair B took the human-only /
human-led role to drive the missed-call diagnosis (Q3), domain hypotheses, pre-registration criteria, manual
verification of the 344 copied 2014 → 2015 labels with the organisers, and plain-language slide review (using shared
pipeline scripts only where needed to execute the common multi-seed server jobs in one reproducible repository). The
Phase I reflection is in [`ai_reflection_midpoint.md`](ai_reflection_midpoint.md); the interaction logs are in
[`ai-interactions/phase1.md`](ai-interactions/phase1.md) and [`ai-interactions/phase2.md`](ai-interactions/phase2.md),
and every pre-registered test with its prior expectation and outcome is in
[`ai-interactions/preregistration.md`](ai-interactions/preregistration.md).

## How we worked with AI

**Phase I (Pair B, AI-aided; Pair A, human-only).** Pair B used Claude (Anthropic) as a chat partner and coding agent
with access to the repo and CP servers, setting the research questions and analysis rules: identical thresholds and
official matching across all three models, an expectation written down before every run, and a known reference number
for every new script. AI wrote most of the pipeline code, ran server jobs, drafted candidate hypotheses to select from,
and generated figure variants, yielding about 40 pre-registered tests, five seeds per NAVE variant, and synthetic
probes for all three models. Meanwhile, Pair A worked without AI on fewer questions and uncovered the two core domain
anomalies of the project: the multi-year Z-call pitch drift and shared misses across NAVE seeds.

**Phase II (roles switched — Pair A, AI-aided; Pair B, human-led).** Following the role switch, Pair A used AI to scale
the Phase II XAI and drift-mitigation experiments across Q1 and Q2 — ICE curves, pure-tone probes, feature
visualisation, saliency maps, SpRAy, TCAV, UMAP, five-seed chorus-band retraining, test-time `shift+max`, DC-offset
mean removal, and label-free threshold calibration — while Pair B drove Q3 (missed-call diagnosis), domain hypotheses,
manual spectrogram verification of the 344 copied 2014 → 2015 labels with the organisers, and plain-language revision
of the slides. Across Phase II, **83 tests were pre-registered (`W0` to `W84`, excluding two illustrations `W51` and
`W57`)** in [`ai-interactions/preregistration.md`](ai-interactions/preregistration.md), using the shared CP server
pipeline (`aivis/phase2/`, `scripts/phase2_runs.sh`) so all five-seed tables and slide figures remain reproducible.

## Questions and directions

- **What AI suggested.** In Phase I, AI widened the analysis: ten candidate hypotheses with one view or probe each,
  controlled synthetic probes (1 Hz shift, +20 dB level, distant loud burst, tile edge), and 18 scoring variants. In
  Phase II, AI helped Pair A translate Q1 and Q2 into model-internal tests across all three detectors and rapidly build
  test-time mitigation sweeps (`shift+max`, mean removal, threshold calibration). Feature visualisation (NAVE's Z-call
  neuron firing most on D-calls sitting in the 26 Hz chorus, W47) directly sparked Q2.
- **What human-only / human-led work found.** In Phase I, Pair A worked without AI and went deeper on fewer questions,
  finding the downward Z-call pitch drift across years and the shared misses across NAVE seeds — the two findings that
  gave rise to Q1 and Q3 in Phase II. In Phase II, Pair B's human-led diagnosis of Q3 started from an anomaly that did
  not fit (NAVE finding only 1 of 344 fin whale downsweep labels at `kerguelen2015`). While the shared pipeline
  measured box energy against random boxes, the real finding — that all 344 labels were copied verbatim from 2014 onto
  2015 audio — came from Pair B tracing the boxes by hand in both years' spectrograms and confirming the issue directly
  with the BioDCASE organisers.

## Breadth and depth

AI kept Phase II as broad as Phase I while letting us go deeper on the main mechanisms.

- **Broader:** 83 pre-registered tests (`W0` to `W84`, excluding two illustrations `W51` and `W57`) across three models,
  five seeds, and several XAI and mitigation techniques, plus a self-contained interactive HTML event explorer
  (`aivis/phase2/explorer.py`) that displays every frozen dev event with its spectrogram, label and YOLO boxes,
  side-by-side RISE and Integrated Gradients maps for all three models, frame score tracks, and category/class/outcome
  filters.
- **Deeper:** individual findings could be followed all the way to their cause. The 26 Hz chorus cue progressed from
  feature visualisation (W47) and saliency (W48) to band removal with a 100–104 Hz control band, a tone-only input,
  SpRAy clustering (W56), and two rounds of five-seed retraining (W67, W78, W79 to W83). Likewise, the Phase I pitch
  drift finding progressed to a five-seed −0.069 macro F1 benchmark, chained `shift+max` recovery, DC-offset diagnosis
  and mean removal, and multi-seed W84 replication.

At the midpoint we expected to cover fewer questions in Phase II; after switching roles, Pair A used AI to scale Q1,
Q2, and the drift/threshold sweeps while Pair B drove Q3, domain hypotheses, and manual label verification on the
shared CP server pipeline, so the team kept both breadth and depth.

## Visualization designs of the two pairs

- **Phase I.** Pair B (AI-aided) asked for five to six layout options per key figure and chose deliberately among them
  (`aivis/phase1/slidefigs.py` — chance comparison for shared misses, loudness curves, SNR vs threshold curves, and a
  sketch of each model's typical error). Pair A (human-only) focused on direct diagnostic plots of five-seed shared
  misses and Z-call pitch shifts in Python/matplotlib without exploring many visual-encoding variants; the shared-miss
  figure on the midpoint slides was later redrawn into the deck palette by Pair B's script.
- **Phase II.** Pair A (AI-aided) produced multi-panel diagnostic plots directly inside their evaluation scripts
  (`aivis/phase2/seed_agreement.py`, `shift_max_dev.py`, `threshold_transfer.py`, `decode_sweep.py` — per-site F1 vs
  threshold curves, seed-agreement panels, and dev/eval shift comparisons) together with per-seed CSV tables
  (`results/phase2/csvs/`), while the Q1/Q2 XAI figures (ICE curves, average saliency maps, SpRAy clusters, UMAP per
  layer, five-seed retraining dot plot, and the interactive event explorer) were drawn directly from saved tables in
  the shared scripts (`aivis/phase2/deck.py`, `deck_options.py`, `explorer.py`, `results/phase2/suppl/`). Pair B
  (human-led) centred Q3 on raw side-by-side spectrogram comparisons for the 344 copied 2014 → 2015 labels, checked all
  14 regenerated deck figures against the tables, and led the editorial revision of the deck.
- **What differed.** AI-aided design made layout exploration and multi-panel diagnostic sweeps cheap, whereas
  human-only and human-led design stayed closer to raw domain evidence (spectrograms, single targeted diagnostics) and
  served as the editorial filter that turned busy or technical plots into clear slides.
- **Where AI helped and where it went wrong.** AI made table-driven regeneration fast — including redrawing all 14
  final slide figures from repo code before submission — but early drafts leaned on summary bars instead of mechanisms
  (replaced after midpoint feedback from Amal), leaked internal shorthand onto slides ("macro B"), introduced an
  off-palette violet, and used stiff, abstract headlines and vague phrases ("around the call"). Klaus flagged those
  issues during Pair B's human review, and we rewrote the text in plain words and fixed the palette.

## Findings

- **How the pairs' findings fit together.** Because the pairs owned complementary questions, the results formed one
  coherent picture: NAVE scores highest overall, but for Z-calls it acts like a narrow-band tone detector (Q1) and for
  D-calls it leans on the 26 Hz Z chorus as context (Q2), tying its performance to the training years and sites. When
  any model misses a D-call, it still attends to the call itself; most misses come from short fin whale downsweeps or
  copied labels (Q3).
- **Found by each pair.**
  - *Phase I:* Pair A (human-only) found the multi-year pitch drift and shared five-seed misses; Pair B (AI-aided)
    found burst sensitivity (−31 %), tile-edge misses (fixed by centre stitching, +0.025 macro F1), and loudness
    sensitivity.
  - *Phase II:* Pair A (AI-aided) quantified the −0.069 macro F1 cost of 0.5 Hz drift, built and debugged the
    `shift+max` drift fix and DC-offset mean removal, built the BMABZ label-free threshold rule (+0.025 macro F1) and
    identified its failure on fin pulses, and scaled the Q1/Q2 XAI analyses (ICE, saliency, SpRAy, TCAV, UMAP,
    five-seed chorus-band retraining); Pair B (human-led) drove the Q3 missed-call diagnosis and uncovered and verified
    the 344 copied 2014 → 2015 labels (1 in 8 D labels), lowering the three-model shared-miss rate on D from 43 % to
    35 %.
- **Where AI led to misinterpretations, and how we caught them.**
  - **Phase I, −0.18 F1 fusion bug:** the first three-model fusion made NAVE look 0.18 worse than its known
    single-model score. Checking against the known baseline exposed a float32 rounding bug in the AI-written fusion
    code.
  - **Phase I, agreement-based precision:** AI proposed inter-model agreement as a precision estimate on unlabelled eval
    audio. Checking it on a labelled dev site showed it was off by ~0.3, so we dropped it.
  - **Phase II, ×11.6 flat-band shortcut (W67, W78):** NAVE retrained with the 24–28 Hz band flattened looked clean at
    first because the chorus effect flipped sign. Adding a control on 60 call-free backgrounds showed the flat band
    itself raised the D output 11.6× on average (6.1× to 16.5× across seeds). Only retraining with a band transplanted
    from call-free audio (W79) answered Q2 cleanly.
  - **Phase II, DC-offset wobble and clean-copy leakage in `shift+max`:** the first drift-recovery script put an exact
    0.0 Hz clean copy inside the shift set and applied a Hilbert shift without removing the recording mean, turning DC
    offset into a slow oscillation that caused D and fin-pulse false alarms. Chaining shifts on drifted audio, testing
    an out-of-grid −0.75 Hz drift, and subtracting the file mean before shifting fixed both issues.
  - **Phase II, all-class label-free threshold collapse on fin pulses:** applying the detection-rate threshold rule to
    all three classes dropped macro F1 from 0.501 to 0.454 across all five seeds because fin pulse (BP) F1 collapsed
    from 0.518 to 0.327 (BP call rates vary 12× across sites vs 1.7× for BMABZ).
  - **Phase II, single seed taken for the model (W84):** chained `shift+max` recovered 0.56 / 0.55 BMABZ recall on seed
    666, but averaged 0.49 / 0.48 across the four other seeds; slide 6 therefore reports the five-seed mean.
  - **Phase II, labels taken as ground truth (W77):** until Pair B's manual label audit, the 344 copied `kerguelen2015`
    labels were counted as calls all three models missed (43 % instead of 35 %).

## Speed and the cost of checking

AI made Phase II much faster, but a real share of the time went into verification, and every check cost less than the
error it caught:

- the ×11.6 flat-band shortcut required registering a call-free background control (W78) and running a second round of
  five-seed retraining with the band transplanted (W79), adding about one extra day (30.11 to 01.12);
- the drift fix required rewriting net shifts into chained shifts with an out-of-grid −0.75 Hz test and DC-offset
  mean removal (`drift_dc_offset_chained_shift.py`), running four more seeds in parallel (W84), and fixing a path bug
  in `w84_check.py` that initially read the wrong output folder;
- the label-free threshold rule required checking per-class and per-site breakdowns to catch the fin-pulse F1 collapse
  (0.518 → 0.327) instead of shipping an all-class heuristic;
- the label audit was the slowest part, because the 344 copied labels had to be traced by hand across the 2014 and
  2015 spectrograms and confirmed with the BioDCASE organisers;
- before submission we regenerated all 14 slide figures from the repo code and verified them against the deck.

Without these checks, four wrong claims would have reached the slides: a retraining result driven by a ×11.6 flat-band
shortcut, a drift fix judged on seed 666 alone, an all-class threshold rule broken on fin pulses, and 344 copied labels
counted as missed calls — just as Phase I's −0.18 F1 fusion bug would have corrupted the ensemble table without a
baseline check.

## Confidence

- **Pair B (Q3, label audit, shared XAI controls).** Most confident where a pre-registered test held in every seed with
  an explicit control: the 26 Hz chorus cue for D-calls (saliency, 100–104 Hz control-band removal, tone-only input,
  and lower D F1 in all five transplanted seeds) and the 344 copied labels (box energy against random boxes, traced by
  hand, confirmed by the organisers). Less confident where effects depend on the site (the chorus cue matters most at
  `casey2017`, W80) or rest on a matched subset (the missed D-call on slide 9 illustrates 50 missed against 50 found
  calls). Least confident about precision on unlabelled 2019/20 audio: the blind listening check planned at the
  midpoint (`aivis/phase1/listen.py`, `notebooks/03_listening_check.ipynb`, LC1 to LC4) was built as a pack but not
  carried out (decided 01.12.2026), so precision on the 2019/20 sites stays unmeasured.
- **Pair A (drift fix, DC-offset removal, threshold rule).** Highest confidence in the drift cost (−0.069 macro F1
  across all five seeds) and DC-offset mechanism (mean removal restores fin-pulse precision across all five seeds,
  `w84_check.py --dc`), where the signal-processing cause and multi-seed evidence align cleanly. Moderate confidence in
  the exact size of `shift+max` recall recovery: it recovers 80 to 92 % of undrifted recall in all five seeds under
  chained −0.5 Hz and −0.75 Hz drift, yet the pre-registered ≥0.50 recall bar held in only two of five seeds (seed 666
  and seed 42; W84 refuted as registered). Lowest confidence in the label-free threshold rule: it beats labelled LOSO
  on BMABZ in all five seeds (+0.025 macro F1), but fails on fin pulses (12× call-rate variation across sites) and is
  evaluated on only three dev site-years (two at Kerguelen) without 2019/20 labels, so we treat it strictly as
  exploratory.

## How we collaborated with the AI

**Most helpful:** turning hypotheses into multi-seed code, sweeps, and table-driven figures within hours; re-running
pipelines cleanly after bug fixes; and keeping preregistration rows, CSV tables, and figure scripts aligned in one repo.

**Least helpful:** deciding what is actually true. AI's initial interpretations were routinely confident and plausible,
yet close to half of the Phase I tests and **about two thirds of the 83 registered Phase II tests (59 of 83; 22 fully
supported plus 2 supported trivially in W0 and W9, against 12 refuted outright, 11 multi-part tests with at least one
refuted part, 23 not supported, and 13 partly supported)** did not hold fully as registered in
[`ai-interactions/preregistration.md`](ai-interactions/preregistration.md). AI was also weakest on data-integrity
questions (copied labels) and plain-language prose for an audience.

**Where human intervention mattered most:**

- writing down prior expectations and explicit refutation criteria before every run;
- checking every new number against a known baseline (catching the −0.18 F1 fusion bug and verifying single-seed LOSO
  scores);
- adding a control immediately whenever an intervention looked too clean (catching the ×11.6 flat-band shortcut and the
  TCAV constant-channel bug);
- inspecting per-class precision, recall, and raw site statistics (catching the DC-offset false alarms and the 12×
  fin-pulse prevalence jump behind the threshold-rule failure);
- inspecting audio spectrograms and labels by hand (Pair B tracing the 344 copied 2014 → 2015 labels and confirming
  them with the organisers);
- replicating results across all five seeds before putting any number on a slide (W84).

**How our way of working changed.** Early in Phase I we learned not to promote exploratory AI summaries into findings
and instituted a strict pre-registration rule. In Phase II we moved controls even earlier: registering controls
alongside each intervention, checking per-class and per-site breakdowns by default, requiring all five seeds before a
slide claim, and drawing every figure from saved tables in code.

**Best practices we keep:**

1. Pre-register every test, including what would prove it wrong, before running it.
2. Compare every new number with a known baseline or reference score.
3. Pair every intervention with a control, and add another control whenever a result looks suspiciously clean.
4. Report the mean over seeds rather than the best single seed.
5. Keep humans on data integrity, labels, and domain hypotheses.
6. Ask for several analysis and figure options and choose deliberately rather than accepting the first draft.
7. Write audience-facing text ourselves, or rewrite AI drafts into plain language.

## Pair A, Phase II (Abhirup Mitra, Gaurav Parajuli — AI-aided)

Switching from human-only in Phase I to AI-aided in Phase II changed our pace completely. Using Claude alongside our
Python scripts (`aivis/phase2/shift_max_dev.py`, `drift_recovery.py`, `drift_dc_offset_chained_shift.py`,
`threshold_transfer.py`, `label_free_threshold_rule.py`, plus the shared Q1/Q2 XAI plots), we could move from a Phase I
observation — that 0.5 Hz pitch drift costs −0.069 macro F1 (BMABZ recall 0.584 → 0.245) — to a full five-seed
`shift+max` recovery benchmark with file-level bootstrap CIs, DC-offset controls, and cross-site threshold calibration
in days instead of weeks.

AI helped us most when scaffolding parallel evaluation harnesses, plotting ICE/saliency/SpRAy/threshold-transfer views
directly from tables, and iterating quickly once we knew what to test. It misled us whenever an implementation shortcut
hid a domain flaw: our first `shift+max` sweep accidentally included an exact undrifted copy (`0 Hz`) in the shift set
and applied a Hilbert shift without removing the file mean, turning recording DC offsets into a slow wobble that sank
D and fin-pulse precision until we added chained shifts, an out-of-grid −0.75 Hz test, and `--pre mean` (which restored
fin-pulse F1 almost to baseline, 0.527 vs 0.530 on seed 666 and 0.477 → 0.506 across the other four seeds). Likewise,
applying our label-free detection-rate threshold rule to all three classes raised BMABZ F1 (+0.075, +0.025 macro F1 when
restricted to BMABZ across all five seeds) but collapsed fin-pulse F1 from 0.518 to 0.327 because fin-pulse rates vary
12× across sites versus 1.7× for BMABZ.

Compared with our human-only work in Phase I, AI gave us far wider coverage across seeds, classes, and XAI methods,
while the discipline we built in Phase I — questioning unexpected drops, checking per-class and per-site raw numbers,
and insisting on domain explanations before accepting a score — was what caught every subtle AI mistake in Phase II.
