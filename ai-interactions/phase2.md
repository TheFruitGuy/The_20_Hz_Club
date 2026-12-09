# Phase II: important AI interactions (both pairs)

Phase II questions, agreed by all four of us and taken from Phase I: what in a call makes a model say whale (Q1, from
the pitch drift), whether a model uses more than the call itself (Q2, from the loud burst), and where a model looks
when it misses a call (Q3, from the calls all models miss). Pair A (Abhirup Mitra, `k12137014`; Gaurav Parajuli,
`K12455655`) owned Q1, Q2, and the drift fix / threshold rule; Pair B (Matthias Nagl, `k01126326`; Klaus Lex,
`k01027570`) owned Q3. Test ids (`W0` to `W84`) refer to [`preregistration.md`](preregistration.md).

**Who used AI.** For Phase II the pairs switched formal roles (matching the v5 slides): Pair A was formally AI-aided
and Pair B was formally human-only. In practice, the strict separation of Phase I blurred when Matthias implemented and
ran the shared Phase II XAI code across both pairs' questions with Claude (Anthropic), in chat and as a coding agent
with access to the repo and the CP servers, so heavy multi-seed runs stayed reproducible in one codebase. This record
therefore logs both Pair B's shared-pipeline interactions and Pair A's Phase II AI interactions below.

Each entry: what we asked for, what the AI produced, and what we decided or caught. Prompts are shortened to what we
asked for.

## Pair B & shared XAI pipeline (Matthias Nagl, Klaus Lex, formally human-only in Phase II)

### 1. From Phase I findings to registered tests (12 to 14.11.2026, W0 to W23)

- **We asked for:** tests that open the models for every open Phase I finding, with gradients, activations and weights
  instead of outputs only, plus an interactive HTML event explorer (`aivis/phase2/explorer.py`) to inspect every frozen
  event side by side across all three models.
- **AI produced:** candidate tests per finding (attribution in and around the call, how much context a model uses,
  probes per layer, the training epochs), adapters that give the same internal views for all three models, a fixed set
  of calls and false alarms to run them on, and `aivis/phase2/explorer.py`.
- **We decided:**
  - freeze that set before computing any map, so no test is tuned on what it shows;
  - start with a sanity check that the maps explain the trained models and not the architecture (W0);
  - register every test before running it, as in Phase I.
- **Kept as not supported or refuted:** most of the first round, for example that a loud burst pulls NAVE's evidence
  away from the call (W3, refuted) or that NAVE's pitch window narrows gradually while it trains (W16, refuted: it is
  already narrow after two epochs).

### 2. Lecture techniques tied to our questions (23.11.2026, W46 to W52)

- **We asked for:** the lecture techniques (feature visualisation, saliency, TCAV, a surrogate tree, nearest
  neighbours, projections per layer) on the three models, each one tied to a question, not a gallery of maps.
- **AI produced:** `aivis/phase2/neurons.py` and `aivis/phase2/lecture.py`, one step per technique.
- **We decided:**
  - fix and keep TCAV in the record as a technique that did not work here: the first run divided by channel standard
    deviation so NAVE's 95 constant block-4 channels dominated every CAV; even after fixing to raw activations, random
    directions scattered between 0 and 1, leaving almost no power (W49, [`../suppl.md`](../suppl.md) §3);
  - follow up the feature visualisation: NAVE's Z-call neuron wants a clean 26 Hz line but fires most on D-calls in the
    chorus (W47, [`../suppl.md`](../suppl.md) §1). That observation became Q2.

### 3. The chorus cue: from a saliency map to retraining (23 to 30.11.2026, W48, W58 to W67, W78, W79)

- **We asked for:** whether the 26 Hz chorus is evidence for D-calls, tested by changing the input and finally by
  retraining NAVE without it.
- **AI produced:** band removal with a control band at 100 Hz and a tone-only input (W48), then
  `aivis/phase2/train_band.py`, which retrains five NAVE seeds with 24 to 28 Hz flattened (W67).
- **We caught (×11.6 flat-band shortcut):** the first retraining looked like a clean result because the cue had
  flipped (−0.106 instead of +0.061). A control on 60 call-free backgrounds, registered before we used the result
  (W78), showed that the flattened band itself had become evidence for D: with no call present, the D output rose 6.1
  to 16.5 times (**11.6 times on average**) when the band was flat. The models had learned a new shortcut instead of
  losing the old one.
- **We decided:** retrain once more with the band transplanted from call-free audio (W79). Then the cue is gone (0.061
  → 0.003) and D F1 drops in all five seeds (−0.031 on average at each site's best threshold; site-dependent, W80 to
  W82). The flattened version stays on slide 8 as a failed first try.

### 4. Missed calls: saliency and a surrogate tree (23 to 28.11.2026, W50, W55)

- **We asked for:** saliency on missed D-calls compared with found D-calls of the same loudness, instead of single
  maps, and a small tree that says when NAVE misses a call.
- **AI produced:** the matched comparison (60 missed, 60 SNR-matched found per model; 50 pairs after removing copied
  labels), Grad-CAM on the front end, and a three-level tree.
- **We decided:** report W55 (a) as refuted (less of the saliency lies in the label box of a missed call, mostly
  because missed labels are shorter; per unit box area NAVE's focus is 7.5× vs 6.2× after removing copies), and keep
  the tree's 1.7 s split open until the labels were checked (entry 5).

### 5. Manual label audit: 344 copied labels (30.11 to 02.12.2026, W74 to W77)

- **Starting point:** the threshold audit (W74 to W76) and NAVE finding only 1 of the 344 fin whale downsweep labels at
  `kerguelen2015`.
- **We asked for:** the level inside every label box against its surroundings, per site, with random boxes of the same
  size as a control (W77).
- **AI produced:** `aivis/phase2/thraudit.py` (`copies`, `copyfig`). The `kerguelen2015` boxes hold no more energy than
  random boxes (median −0.39 against −0.36 dB), whereas the `kerguelen2014` boxes do (+3.77 dB).
- **We checked by hand:** we traced the copies in the spectrograms of both years (identical boxes at identical
  seconds, matching Table 6 of Miller et al. 2021) before reporting them, and the BioDCASE organisers confirmed the
  duplicate-label error. Part (b) of W77 failed by the letter because our 1 % bound was too tight for coarse box sizes;
  the copy itself stands.
- **Effect:** 1 in 8 D labels is a copy. Without them, 35 % instead of 43 % of the D-calls are missed by all three
  models, and the tree's split at 1.7 s (entry 4) turns out to separate mostly call types: 81 % of the D labels under
  1.7 s are fin downsweeps, and 40 % are copied labels.

### 6. Replicating Pair A's drift fix across five seeds (04.12.2026, W84)

- **We asked for:** Abhirup's drift scripts set up in our repo so that the four other NAVE seeds run in parallel (plus
  a rerun of seed 666 with the same scripts), with the bar taken from his seed 666 result registered before the runs.
- **AI produced:** `aivis/phase2/drift/` (one output folder per seed) and `w84_check.py`, which reads the result tables
  and applies the registered bar (`--dc` prints the multi-seed DC-offset check for [`../suppl.md`](../suppl.md) §5).
- **Result:** refuted as registered. Chained `shift+max` helps in all four new seeds (recall 0.24 → 0.49 at 0.5 Hz
  lower and 0.08 → 0.48 at 0.75 Hz lower on average; seed 666 rerun 0.274 → 0.561 and 0.090 → 0.551; five-seed mean
  0.24 → 0.51 and 0.08 → 0.49), but the expected recall of at least 0.50 held only in seed 42 among the four new seeds
  (and seed 1 fell to 0.433 at −0.75 Hz).
- **We decided:** slide 6 shows the mean of all five seeds instead of seed 666 alone.
- **AI error:** the first version of `w84_check.py` looked in the wrong output folder and reported that no tables
  existed. We saw it when we ran it on the server.

### 7. Slides and figures (end of November to 04.12.2026)

- **We asked for:** several figure options per slide from the real tables, the v5 deck figures, a compact dot plot for
  Pair A's label-free threshold table ([`../suppl.md`](../suppl.md) §6), and later cuts to fit 10 minutes. For figures
  we already had in mind we sketched them on paper and gave the AI the sketch, for example slide 4: one minute with a
  zoom box linked to the close-ups of the same call.
- **AI produced:** options per figure, the slide and supplementary figures in code (`aivis/phase2/deck.py`,
  `aivis/phase2/deck_options.py`), and drafts of the slide text and speaker notes.
- **We changed:**
  - slide text that read as generated (long, abstract headlines, vague phrases like "around the call") into plain words,
    after feedback from Klaus;
  - an off-palette colour (violet) of the zoom box on slide 4 into black, and its lines thicker so they stay visible on
    a small screen;
  - the drift strip from one seed to the mean of five (entry 6).
- **We checked:** all 14 figures in the deck were drawn again from the repo code and compared with the deck: the same
  data, only the font rendering differs.

### 8. Interactive dashboard (09.12.2026)

- **We asked for:** a dashboard in the style of our slides, built from the result tables we already had. After the
  first version: more example minutes in the first view (more D-calls, more pulses, more Z-calls), and a pass over the
  text because it read as generated.
- **AI produced:** `aivis/phase2/dashboard.py` and `dashboard_template.html` (one HTML page, four views:
  [`../docs/index.html`](../docs/index.html)), `aivis/phase2/dashboard_minutes.py` for the model outputs on five
  example minutes, and the text on the page. It picked the three new example minutes from the label table.
- **We did:** ran `dashboard_minutes.py` on the server, looked at the page and asked for the changes above.
- **Checked:** the AI compared the numbers on the page with the slides (34, 43 and 54 % found, −6.8 and −5.3 %,
  7.5 against 6.2 times, 43 % → 35 %, 1 in 8). The slide minute and the kerguelen2014 minute come out of the new
  script the same as the files we already had. No new test and no new result.
- **AI error:** the first headings of the probe view stated a finding for every call type, although only the one for
  the pitch shift of blue whale calls had been checked. They now name the probe and the call type.

### Failure patterns we noticed

- A result that works for the wrong reason: the flattened band became a new shortcut (×11.6), found only through a
  control.
- One seed taken for the model: seed 666 recovered more from the drift than the four other seeds (W84).
- Labels taken as truth: 344 copied labels counted as missed calls until the manual audit (W77).
- Code errors that look like results or like missing results: TCAV's constant-channel normalisation bug (W49) and the
  wrong output folder in the W84 check.
- Plausible mechanisms that did not hold: out of 83 registered Phase II tests (`W0` to `W84`, excluding illustrations
  `W51` and `W57`), only 22 were fully supported (plus 2 supported trivially in W0 and W9), while 59 held only in part,
  were not supported, or were refuted.
- Text that sounds right but is vague or reads as generated.

### What worked

- Registering every test before running it, and registering a control as soon as a result looked surprising (W78).
- A control next to every intervention: a band at 100 Hz, call-free backgrounds, random boxes.
- Comparing with numbers we already knew: the released seed's score, the base seeds before retraining.
- Repeating a result on all five seeds before it goes on a slide (W84).
- Looking at the data ourselves for label questions: the AI measured, we traced the copies and asked the organisers.
- Drawing every slide and supplementary figure from the tables in code, so it can be drawn again and checked.

---

## Pair A (Abhirup Mitra, Gaurav Parajuli, formally AI-aided in Phase II)

**Tools.** Claude (Anthropic) as a coding agent with access to our project folder. It wrote the drift-fix and threshold-rule scripts and read their result tables. We ran every script and checked each number against its CSV.

**Q1.** Our part of Q1 was the drift fix: can test-time shifting recover the Z-calls the pitch drift costs NAVE?

### 1. Drift fix: shift+max, DC offset, chained shifts

- **We asked for:** a test of whether NAVE recovers Z-calls when dev audio shifted down 0.5 Hz is also run shifted up, taking the frame-wise maximum (five seeds). Then scripts for two follow-up questions: does the DC offset of the shift cause the extra D and BP false alarms, and does the fix hold at an off-grid drift of −0.75 Hz (seed 666).
- **AI produced:** `drift_recovery.py` (BMABZ recall 0.245 → 0.593, five-seed mean) and `drift_dc_offset_chained_shift.py` (mean removal; shifts applied to the drifted audio: recall 0.274 → 0.561 at −0.5 Hz, 0.090 → 0.551 at −0.75 Hz).
- **We decided:** use it for BMABZ only, and call 0.593 an upper bound because the maximum contains the undrifted audio. The four other seeds gave a five-seed mean of 0.24 → 0.51 (entry 6), so seed 666 was a good seed.
- **AI error:** Claude blamed the DC offset for the false alarms before testing it. Mean removal confirmed it (D precision 0.392 → 0.480, 0.536 without drift).

### 2. Label-free threshold rule

- **We asked for:** a way to set a new site's threshold without labels, over five seeds.
- **AI produced:** `label_free_threshold_rule.py`: match the site's detections per hour to the other two sites'. BMABZ macro B goes 0.501 → 0.526.
- **We decided:** BMABZ only. On all three classes macro B falls to 0.454, worse in every seed (BP F1 0.518 → 0.327), because call rates per hour differ 1.7 times between sites for BMABZ and 12 times for BP.
- **AI error:** Claude reported the BMABZ gain without the all-class failure, which was already in the saved table. We found it when the per-class result was asked for.

### Failure patterns we noticed

- A mechanism stated before it was tested; a best case as the headline (0.593); a gain shown without its limit.
- A wrong explanation for the 0.506 against 0.518 F1 gap (the threshold grid); the cause was a near-tie at kerguelen2014.
- A time estimate of about 55 minutes for a five-seed run that took 3 h 58 min.
- Over-estimating available hardware and providing scripts that crash the system.

### What worked

- Scripts written faster and better optimized than we would have managed ourselves.
- Finding the kerguelen2014 near-tie from the other group's raw counts.
