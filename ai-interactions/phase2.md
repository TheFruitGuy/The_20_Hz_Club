# Phase II: important AI interactions

Phase II questions, agreed by all four of us and built directly from Phase I: what in a call makes a model say whale
(Q1, from the pitch drift), whether a model uses more than the call itself (Q2, from the loud burst and Z-call chorus),
and where a model looks when it misses a call (Q3, from the calls all models miss). Test ids (W0 to W84) refer to
[`preregistration.md`](preregistration.md).

**Phase II role switch.** After the midpoint, the pairs switched roles:

- **Pair A — Abhirup Mitra (k12137014), Gaurav Parajuli (K12455655) — AI-aided:** led Q1, Q2, and the test-time drift
  mitigation and threshold-calibration experiments, using Claude (Anthropic) to scale the XAI analyses, multi-seed
  drift sweeps, DC-offset checks, and label-free threshold evaluations.
- **Pair B — Matthias Nagl (k01126326), Klaus Lex (k01027570) — human-only / human-led:** led Q3 (missed-call
  diagnosis), domain hypotheses, pre-registration criteria, manual tracing of the 344 copied 2014 → 2015 labels
  (confirmed with the organisers), and plain-language review of the slides and figures, relying on shared pipeline
  scripts only where needed to execute common multi-seed server jobs and keep every figure reproducible in one repo.

Each entry below records what we asked for (shortened prompt/goal), what the AI produced, and what we accepted,
modified, or caught.

## Pair A (Abhirup Mitra, Gaurav Parajuli — AI-aided)

### 1. Q1 and Q2 XAI plots: ICE curves, pure tones, feature visualisation, saliency, SpRAy, TCAV and UMAP (mid to late November 2026, W26, W46 to W49, W52 to W53, W56)

- **We asked for:** model-internal explanations tied directly to Q1 (why the models lose drifted Z-calls) and Q2
  (whether they rely on surrounding context), across all three detectors (NAVE, Whale-VAD, YOLO) on the same frozen
  dev items, with clean plots directly from saved tables.
- **AI produced:** ICE pitch-shift curves (`aivis/phase1/probes.py`, `aivis/phase2/deck.py`), pure-tone vs real-call
  and time-reversed stimulus probes (`aivis/phase2/stimuli.py`, W26), activation maximisation and top real snippets
  (`aivis/phase2/neurons.py`, W46, W47), input-gradient saliency maps with 24–28 Hz vs 100–104 Hz control band
  flattening (`aivis/phase2/lecture.py`, W48, W53), SpRAy relevance clustering (`aivis/phase2/gallery.py`, W56), TCAV
  concept tests (`lecture.py`, W49), and Procrustes-aligned UMAP projections per layer (`lecture.py`, W52).
- **What we accepted and modified:**
  - **Accepted:** ICE curves showing that blue whale detections collapse within 1 Hz below training pitch (NAVE 36 → 3
    of 40 probe calls, Whale-VAD 34 → 1, YOLO 25 → 2); pure-tone probes confirming NAVE detects a plain 26 Hz tone as
    BMABZ at least as often as a real call (88 % vs 80 %, half-detection edges within 0.30 Hz) while reversed D-calls
    drop to 0 %; saliency and band-removal confirming NAVE (−6.8 %) and Whale-VAD (−5.3 %) use the 24–28 Hz Z chorus
    for D-calls (YOLO 0 %; a 26 Hz tone alone raises NAVE's D output 7×); SpRAy showing 58 % of 300 NAVE D-call hits
    lean on the 26 Hz chorus (78 % at `casey2017`) vs 42 % on the downsweep itself; and UMAP showing NAVE call-type
    silhouette rising from 0.12 (stem) to 0.51 (block 4) with D separating last.
  - **Followed up from an unexpected plot:** NAVE's Z-call neuron optimised to a clean 26 Hz line, yet 6 of its top 9
    real dev snippets were D-calls and fin downsweeps sitting over a 26 Hz chorus (W47, [`../suppl.md`](../suppl.md) §1).
    That plot became the main anchor for Q2.
  - **Fixed and kept as a negative result (TCAV, W49):** the first TCAV script standardised channels and divided the CAV
    normal by channel standard deviation, so NAVE's 95 constant block-4 channels dominated every direction. After fixing
    it to plain logistic regression on raw activations, random directions still scattered between 0 and 1, giving TCAV
    no statistical power for NAVE. We kept TCAV in [`../suppl.md`](../suppl.md) §3 as a method that did not work here
    rather than hiding it.

### 2. Chorus-band retraining and catching the flat-band shortcut (23 to 30.11.2026, W67, W78 to W83)

- **We asked for:** a causal check on whether NAVE still needs the 24–28 Hz chorus once trained without it — retrain
  all five NAVE seeds with the 24–28 Hz band removed from D-only training segments, and compare LOSO and per-site best
  D F1 against the five base seeds.
- **AI produced:** `aivis/phase2/train_band.py` and `aivis/phase2/cue.py`, first retraining five seeds with 24–28 Hz
  flattened to the side-band median (W67), then evaluating chorus effect, false alarms, and site-level breakdown.
- **What we caught (×11.6 flat-band shortcut, W78):** the first retraining looked clean at first glance because the
  chorus drop flipped sign (−0.106 instead of +0.061), while D F1 fell by −0.064. Before trusting that reading, we
  registered a control on 60 call-free backgrounds (W78): flattening 24–28 Hz on empty audio raised the retrained
  models' D output 6.1× to 16.5× (**11.6× on average**; +395 % on Z/fin clips, control 100–104 Hz within 1.4 %). Because
  flat bands only ever occurred on D segments in training, NAVE had traded one shortcut for another.
- **What we changed (W79 to W83):** we switched `train_band.py` to `--mode transplant`, replacing the 24–28 Hz STFT
  magnitude with a scaled band transplanted from a random unlabelled segment in the same batch. That eliminated the
  cue and flip (chorus effect 0.061 → 0.003) and showed that D F1 still drops in all five seeds (−0.031 mean at best
  thresholds; −0.051 at `casey2017`, −0.030 at `kerguelen2015`, −0.019 at `kerguelen2014`). Both the failed flattened
  run and the transplanted run stay on slide 8.

### 3. Quantifying 0.5 Hz pitch drift (−0.069 macro F1) and `shift+max` recall recovery (late November to 04.12.2026, W84)

- **We asked for:** a reproducible test of how much a realistic 0.5 Hz downward Z-call drift costs NAVE across all five
  seeds on the dev sites (with LOSO thresholds fixed from undrifted audio), and a training-free test-time mitigation
  (`shift+max`) taking the frame-wise maximum probability over upward single-sideband shifts.
- **AI produced:** shared decoding/seed helpers (`aivis/phase2/decode_sweep.py`, `aivis/phase2/seed_agreement.py`),
  dev/eval shift sweep (`aivis/phase2/shift_max_dev.py`), five-seed drift recovery with paired file bootstrap
  (`aivis/phase2/drift_recovery.py`, tables `results/phase2/csvs/tta_drift_scores.csv` and `tta_drift_contrasts.csv`),
  and chained-shift verification (`aivis/phase2/drift_dc_offset_chained_shift.py`, replicated in `aivis/phase2/drift/`).
- **What we accepted and modified:**
  - **Measured drift cost (5-seed mean, LOSO 0.05 grid):** shifting dev audio down 0.5 Hz cut BMABZ recall from 0.584 to
    0.245 (−0.339), BMABZ F1 from 0.506 to 0.362 (−0.145), and macro F1 (macro B) from 0.499 to 0.430 (**−0.069**,
    95 % CI [−0.081, −0.054]).
  - **Narrowed shifts and restricted to BMABZ:** AI's first draft swept shifts up to +2.0 Hz (`{0, +0.5, +1.0, +1.5,
    +2.0}` Hz) and applied `shift+max` to all three classes (`drift all-class TTA`). We cut the shift set to `{0, +0.5,
    +1.0}` Hz so undrifted dev audio paid zero cost (+0.003 macro F1, 0.499 → 0.502), and restricted `shift+max` to
    BMABZ only because all-class TTA reduced D recall (0.380 → 0.351) and BP recall (0.471 → 0.415).
  - **Caught clean-copy leakage and tested out-of-grid drift:** `drift_recovery.py` computed net shifts `t − d`, which
    at `d = 0.5` Hz put an exact 0.0 Hz clean copy inside the shift set, making the 0.593 BMABZ recall (macro F1
    0.430 → 0.463) an upper bound. We had the AI rewrite the evaluation into `drift_dc_offset_chained_shift.py` to
    chain `+0.5` and `+1.0` Hz directly on the already-drifted audio in float64 and added an out-of-grid −0.75 Hz drift
    (absent from `{0, +0.5, +1.0}` Hz). On seed 666, chained `shift+max` recovered recall 0.27 → 0.56 at −0.5 Hz and
    0.09 → 0.55 at −0.75 Hz.
  - **Multi-seed check (W84):** running the chained script on seeds 0, 1, 42 and 1337 (`aivis/phase2/drift/w84_check.py`)
    showed smaller mean gains (0.24 → 0.49 at −0.5 Hz and 0.08 → 0.48 at −0.75 Hz, keeping 80–92 % of undrifted recall,
    meeting the ≥0.50 registered bar only in seed 42). We replaced the single-seed seed-666 plot on slide 6 with the
    five-seed mean.

### 4. Diagnosing DC-offset false alarms and fixing them with mean removal (`drift_dc_offset_chained_shift.py`, `suppl.md` §5)

- **Starting point:** even after BMABZ-only `shift+max` restored BMABZ F1 under −0.5 Hz drift (0.516 vs 0.506
  undrifted), macro F1 stayed 0.036 below undrifted (0.463 vs 0.499) because D precision dropped (0.514 → 0.396) and
  fin pulse (BP) precision dropped sharply (0.632 → 0.486, BP F1 0.519 → 0.476).
- **We asked for:** a root-cause check on why shifting audio by 0.5 Hz hurt D and BP precision, plus a controlled test
  of pre-shift file-mean subtraction (`--pre mean`) and a 4th-order 2 Hz high-pass (`--pre hp2`) before the Hilbert
  single-sideband shift.
- **AI produced:** the diagnosis — the analytic-signal modulation `Re(hilbert(x) * exp(2j*pi*t*n/sr))` turns each
  recording's constant DC offset into a slow 0.5 Hz oscillation that NAVE's D and BP heads misread as calls — together
  with the `--pre mean` and `--pre hp2` branches in `aivis/phase2/drift_dc_offset_chained_shift.py` and the multi-seed
  printout in `aivis/phase2/drift/w84_check.py --dc`.
- **What we accepted and modified:**
  - Removing the file mean before shifting brought BP F1 almost back to its undrifted value on seed 666 (0.527 vs
    0.530), recovered roughly two thirds of the BP precision loss and 60 % of the D precision loss, and added +0.017
    macro F1. Across the four other seeds (`w84_check.py --dc`), mean removal raised BP F1 from 0.477 to 0.506 (vs
    0.516 undrifted), recovered 60 % of BP and 56 % of D precision loss, and added +0.014 macro F1, while D kept a
    smaller residual gap (0.407 vs 0.435).
  - We kept plain file-mean subtraction (`--pre mean`) as the clean intervention rather than adding a filter order choice
    (`hp2`), since mean removal already eliminated the DC-modulation artefact without touching low-frequency whale bands.

### 5. Label-free threshold calibration (+0.025 macro F1 on BMABZ, failure on fin pulses) (`threshold_transfer.py`, `label_free_threshold_rule.py`, `suppl.md` §6)

- **We asked for:** a site-transfer audit of NAVE's LOSO thresholds and a label-free calibration rule that sets a
  held-out site's threshold so its detection rate (events/hour) or frame exceedance fraction matches the tuning sites
  at their optimal threshold, evaluated across all five seeds with zero target-site labels.
- **AI produced:** `aivis/phase2/threshold_transfer.py` (per-site F1 vs threshold curves, label density profile, and
  comparison of oracle, labelled LOSO, detection-rate, frame-fraction and stored-checkpoint rules) and
  `aivis/phase2/label_free_threshold_rule.py` (five-seed evaluation writing `results/phase2/csvs/threshold_*.csv`).
- **What we accepted and rejected:**
  - **Accepted (BMABZ only):** matching detection rate per hour raised pooled BMABZ F1 from 0.519 to 0.594 (+0.075,
    5 of 5 seeds; largest gain at `kerguelen2014`: 0.471 → 0.635, +0.164) and raised macro F1 from 0.501 to 0.526
    (**+0.025**, beating labelled LOSO in 5 of 5 seeds and approaching the BMABZ oracle ceiling of 0.532). The
    frame-fraction rule gave a similar gain (+0.022, 5 of 5 seeds).
  - **Rejected (all-class rule) after inspecting per-class failure:** AI initially evaluated applying the same
    rate-matching rule to every class. Checking `threshold_rule_macro_b.csv` and `threshold_rule_f1_per_class.csv`
    showed macro F1 **falling from 0.501 to 0.454** (−0.047, worse in all 5 seeds): fin pulse (BP) F1 collapsed from
    0.518 to 0.327 (0 of 5 seeds better; `kerguelen2014` 0.512 → 0.248, `casey2017` 0.257 → 0.153) and D F1 dropped
    from 0.435 to 0.410 (1 of 5 seeds better).
  - **Why it broke and how we scoped it:** `threshold_profile.csv` showed that label rates differ by only 1.7× across
    the three dev sites for BMABZ, but by **12×** for fin pulses (BP). Assuming a constant call rate across sites forces
    extreme thresholds whenever fin whale prevalence changes. We restricted the rule to BMABZ only and reported it
    explicitly as exploratory (three dev site-years, two at Kerguelen, not tested on 2019/20).

### Pair A: failure patterns we noticed

- **Evaluation leakage hidden inside convenient math:** computing net shifts `t − d` put an exact undrifted copy (`0 Hz`)
  inside the `shift+max` set until we replaced it with chained shifts and an out-of-grid −0.75 Hz test.
- **Signal-processing side effects causing off-class false alarms:** AI's Hilbert frequency-shift snippet did not remove
  recording DC offset first, turning a constant offset into a 0.5 Hz wobble that sank D and fin pulse precision until
  we inspected per-class precision rather than BMABZ alone.
- **One-size-fits-all heuristics failing on skewed prevalence:** applying the label-free detection-rate rule to all
  three classes looked tidy in code but collapsed fin pulse F1 from 0.518 to 0.327 because BP call rates vary 12×
  between sites.
- **Interventions creating new shortcuts:** flattening 24–28 Hz during retraining looked clean on the target metric while
  teaching NAVE a ×11.6 flat-band shortcut on empty audio (W78).
- **Single-seed optimism:** seed 666 recovered more recall under chained `shift+max` (0.56 / 0.55) than the four other
  seeds (mean 0.49 / 0.48, W84), and TCAV failed silently until we noticed 95 constant block-4 channels (W49).

### Pair A: what worked

- **Pre-registering thresholds, controls and refutation bars before runs:** every intervention carried an explicit
  control (100–104 Hz control band, call-free backgrounds, out-of-grid −0.75 Hz drift, labelled LOSO baseline).
- **Checking per-class precision, recall and per-site breakdowns:** catching both the DC-offset false alarms on D/BP
  and the fin-pulse threshold collapse required looking past headline macro F1.
- **Testing assumptions against raw data statistics:** checking actual label-rate ratios across sites (1.7× vs 12×)
  explained immediately where the label-free threshold rule holds and where it breaks.
- **Requiring five-seed confirmation before putting a result on a slide:** moving from seed 666 to all five seeds kept
  our slide claims calibrated to actual seed variance.

---

## Shared XAI pipeline and Pair B's human-led verification (Q3, server runs and slides)

Pair B (Matthias Nagl, Klaus Lex) led Q3 (why models miss calls), formulated the domain hypotheses and pre-registration
criteria, traced the copied labels by hand with the organisers, and reviewed every slide in plain language. Shared
AI-assisted pipeline tooling on the CP servers (`aivis/phase2/`, `scripts/phase2_runs.sh`, run with Claude) was used
only where needed to execute common multi-seed jobs across all 83 registered Phase II tests and regenerate slide
figures reproducibly from tables.

### 1. Shared XAI harness and frozen event set (12 to 14.11.2026, W0 to W23)

- **Goal:** build one shared internal-view adapter across YOLO, Whale-VAD and NAVE on a frozen set of dev calls and
  false alarms, starting with a randomised-weights sanity check (W0).
- **Outcome:** shared adapters and per-epoch / per-layer probes ran cleanly across all three models (`aivis/phase2/run_all.py`).
  Most first-round hypotheses were refuted or not supported as registered — e.g., a loud burst does not pull NAVE's
  evidence away from the call (W3, refuted), and NAVE's pitch window is already narrow at epoch 2 rather than narrowing
  gradually (W16, refuted).

### 2. Missed D-calls: matched saliency and surrogate decision tree (23 to 28.11.2026, W50, W55)

- **Goal (Q3, Pair B):** compare saliency on 50 missed vs 50 SNR-matched found D-calls (rather than cherry-picking
  single maps) and fit a three-level surrogate decision tree explaining NAVE misses (`aivis/phase2/lecture.py`).
- **Outcome:** W55 (a) was refuted — all three models still look at missed D-calls (NAVE focus per unit box area 7.5×
  vs 6.2× after removing copies). The surrogate tree split D-calls first at duration < 1.7 s; Pair B kept the reading
  open until checking what call types and labels sat inside that short-duration bucket.

### 3. Manual label audit: 344 copied 2014 → 2015 labels (30.11 to 02.12.2026, W74 to W77)

- **Starting point (Pair B domain diagnosis):** NAVE found only 1 of 344 fin whale downsweep (`bpd`) labels at
  `kerguelen2015`.
- **Shared check (`aivis/phase2/thraudit.py`):** measured in-box energy against 5 s surrounding audio and random boxes
  of identical size (W77). The `kerguelen2015` boxes held no more energy than random boxes (median −0.39 vs −0.36 dB),
  whereas `kerguelen2014` boxes held +3.77 dB.
- **Manual verification by Pair B:** Matthias and Klaus traced the 344 identical boxes at identical timestamps by hand
  across the 2014 and 2015 spectrograms (also matching Table 6 of Miller et al. 2021) and confirmed the duplicate-label
  bug directly with the BioDCASE organisers. Removing those 344 copies (1 in 8 D labels) lowers the share of D-calls
  missed by all three models from 43 % to 35 %, and explains the surrogate tree's 1.7 s split (81 % of D labels under
  1.7 s are fin downsweeps and 40 % are copied labels).

### 4. Multi-seed server replication of Pair A's drift fix and figure verification (04.12.2026, W84)

- **Server check (`aivis/phase2/drift/`):** wrapped Pair A's drift scripts for parallel execution across seeds 0, 1, 42
  and 1337 (`scripts/phase2_runs.sh drift`) and added `w84_check.py`. Caught an AI path bug on the server when the
  first check script pointed at the wrong output folder and reported missing CSVs.
- **Human slide and figure review (Klaus & Matthias):** regenerated all 14 slide figures from repo tables (`deck.py`,
  `deck_options.py`) and verified them against the deck. Following Klaus's editorial review, rewrote AI-drafted slide
  headlines and vague phrases (such as "around the call" and internal shorthand like "macro B") into plain domain
  language, replaced an off-palette violet colour with black, and updated slide 6 from seed 666 to the five-seed mean.
