# Reflection on GenAI use, final (Phase I and Phase II)

**Phase I — AI-aided (Pair B):** Matthias Nagl (k01126326), Klaus Lex (k01027570)
**Phase I — human-only (Pair A):** Abhirup Mitra (k12137014), Gaurav Parajuli (K12455655)

**Phase II (formal role switch) — AI-aided (Pair A):** Abhirup Mitra (k12137014), Gaurav Parajuli (K12455655)
**Phase II (formal role switch) — human-only (Pair B):** Matthias Nagl (k01126326), Klaus Lex (k01027570)

Team: The 20 Hz Club. Pair labels match the final v5 slides. In Phase I the human-only boundary held strictly: Pair B
worked AI-aided while Pair A worked without generative AI. For Phase II the pairs switched formal roles (Pair A took
Q1, Q2, and the drift fix / threshold rule as the AI-aided pair; Pair B took Q3 as the formally human-only pair). In
practice, **that strict separation blurred in Phase II**: to scale the heavy XAI runs reproducibly on the CP servers
across all three models and five seeds, Matthias used Claude (Anthropic) to implement and run the shared Phase II XAI
code (`aivis/phase2/`: ICE, feature visualisation, saliency, SpRAy, TCAV, UMAP, five-seed retraining, missed-call
saliency, surrogate tree, event explorer, and slide figures) across both pairs' questions, while Pair A built their
standalone drift-mitigation and threshold-calibration scripts (`aivis/phase2/drift_*.py`, `shift_max_dev.py`,
`label_free_threshold_rule.py`, `threshold_transfer.py`).

Rather than hiding that blur, this reflection focuses on how our AI workflow evolved across the two phases and why
**human judgment remained the decisive bottleneck** even when AI scaled the code and server runs. The Phase I
reflection is in [`ai_reflection_midpoint.md`](ai_reflection_midpoint.md); the interaction records are in
[`ai-interactions/phase1.md`](ai-interactions/phase1.md) and [`ai-interactions/phase2.md`](ai-interactions/phase2.md),
and every pre-registered test with its prior expectation and outcome is in
[`ai-interactions/preregistration.md`](ai-interactions/preregistration.md).

## How our AI workflow evolved across Phase I and Phase II

**Phase I (strict separation: Pair B AI-aided, Pair A human-only).** Pair B used Claude (Anthropic) as a chat partner
and coding agent with access to our repo and the CP servers, setting the research questions and analysis rules: identical
thresholds and official matching for all three models, a written expectation before every run, and a known reference
number for every script. AI wrote most of the pipeline code, ran long jobs, drafted candidate hypotheses to choose
from, and generated figure options — producing about 40 pre-registered tests, five seeds per NAVE variant, and
synthetic probes for all three models. Working strictly without AI, Pair A went deeper on fewer questions and found the
two domain anomalies that anchor the entire project: the multi-year Z-call pitch drift and the five NAVE seeds missing
the same calls.

**Phase II (formal switch, shared AI-scaled XAI pipeline).** At the midpoint we expected Pair B to cover fewer
questions without AI in Phase II. As Phase II expanded to multi-seed retraining, model-internal attribution across
three architectures, and 83 pre-registered tests (`W0` to `W84`, excluding two illustrations `W51` and `W57`), the
strict boundary blurred: Matthias used Claude on the CP servers to build and run the shared XAI harness across both
pairs' questions, while Pair A worked as the formally AI-aided pair on Q1/Q2, the drift fix, and the label-free
threshold rule (see Pair A's section below). The key shift in workflow was moving verification earlier: registering
controls alongside every intervention, running all five seeds before any slide claim, and regenerating every figure
directly from saved tables in code.

## Breadth and depth

AI kept Phase II as broad as Phase I while letting us go much deeper on individual mechanisms:

- **Broader:** 83 registered tests (`W0` to `W84` excluding `W51`, `W57`) across three models, five seeds, and multiple
  XAI techniques, plus a self-contained interactive HTML event explorer (`aivis/phase2/explorer.py`) that displays
  every frozen dev event with its spectrogram, label and YOLO boxes, side-by-side RISE/IG evidence maps for all three
  models, frame score tracks, and category/class/outcome filters.
- **Deeper:** single findings could be followed all the way to their cause. The 26 Hz chorus cue went from feature
  visualisation (W47) and saliency (W48) to band removal with a 100–104 Hz control band, a tone-only input, SpRAy
  clustering (W56), and two rounds of five-seed retraining (W67, W78, W79 to W83).

## Questions and directions

- **What AI suggested.** In Phase I, AI widened the analysis: ten hypotheses with one view or probe each, synthetic
  probes (a call 1 Hz lower, +20 dB louder, with a loud burst 20 s away, or at a tile edge), and 18 scoring variants.
  In Phase II, AI turned each question into candidate model-internal tests and ran the lecture techniques across all
  three models. Feature visualisation — showing that NAVE's Z-call neuron wants a clean 26 Hz line yet fires most on
  D-calls sitting in the chorus (W47) — is where Q2 came from.
- **What human-only / human-driven work found.** In Phase I, Pair A worked without AI and uncovered the two core domain
  anomalies: Z-calls drifting lower over the years (so models trained on older calls listen too high) and five NAVE
  seeds missing the same calls (27 % missed by all five vs. 0.9 % if independent). Q1 and Q3 of Phase II grew directly
  out of those two findings.
- **What human domain judgment added in Phase II.** The label audit started from a number that did not fit (NAVE
  finding only 1 of 344 fin whale downsweep labels at `kerguelen2015`). The AI-written script measured box energy
  against random boxes (−0.39 vs. −0.36 dB in 2015 vs. +3.77 dB in 2014), but the conclusion — that all 344 labels were
  copied verbatim from 2014 onto 2015 audio — came from tracing the boxes by hand in both years' spectrograms and
  confirming the duplicate-label error directly with the BioDCASE organisers.

## Visualization designs of the two pairs

- **Phase I.** Pair B (AI-aided) asked for five to six visual-encoding options per key figure and chose deliberately
  (`aivis/phase1/slidefigs.py` — chance comparison for shared misses, loudness curves, SNR vs. threshold curves, and a
  sketch of each model's typical error). The shared-miss figure on the midpoint slides was redrawn into the deck
  palette by Pair B's script.
- **Phase I.** Pair A (human-only) — seed_agreement.py draws one four-panel matplotlib figure, with each seed's 
  macro B against the ensemble, the share of labels hit by 0 to 5 seeds against the independent-seed share, event 
  precision against the number of other seeds that agree, and macro B when keeping only events several seeds agree on.
- **Phase II.** Pair B (and shared XAI figures): all shared XAI figures (ICE curves, average saliency maps, SpRAy
  clusters, UMAP per layer, five-seed retraining dot plot, side-by-side copied-label spectrograms, and the interactive
  event explorer) were drawn in code with Claude and checked against the tables, and all 14 final deck figures were
  regenerated from repo code before submission. From Pair A's exported CSV tables (`results/phase2/csvs/`), Matthias's
  figure code (`aivis/phase2/deck_options.py`) also drew the five-seed drift strip on slide 6 and the per-seed
  threshold dot plot in [`suppl.md`](suppl.md) §6.
- **Phase II.** Pair A (AI-aided) — We reported the drift fix and the threshold rule as tables, because each condition has only a few numbers (recall, F1, macro B) that have to be read side by side. We made no plots for the final results; our scripts only draw diagnostic panels. Claude wrote the scripts that produce the tables.
- **Sketch first, then let AI build it.** When we already knew what a figure should look like, we sketched it on
  paper and gave the sketch to Claude, which turned it into a figure in code and in the deck style. The context figure
  on slide 4 started this way: one minute of audio with a zoom box linked to the close-ups of the same call. After
  that we only fixed details by looking (time axes, the box colour, thicker lines). This got us much closer to what we
  wanted than describing a figure in words.
- **Where AI visual/text drafts went wrong.** First figures showed summary numbers rather than mechanisms (replaced
  after midpoint feedback from Amal), internal shorthand leaked onto slides ("macro B"), an off-palette violet slipped
  in, and AI-drafted slide text read as generated (long, abstract headlines and vague phrases like "around the call").
  Klaus caught those issues in review, and we rewrote the text in plain words and fixed the palette.
- **What differed between the pairs:**
  - **Purpose of the figures.** Pair B drew figures to communicate findings to others: several options per figure,
    chosen to show the mechanism in the deck colours, plus the interactive event explorer. Pair B also drew Pair A's
    results for the slides and [`suppl.md`](suppl.md) (shared misses, the slide 6 drift strip, the §6 threshold plot).
    Pair A drew figures to check its own work: multi-panel matplotlib diagnostics inside the scripts
    (`seed_agreement.py`, `decode_sweep.py` in Phase I; `shift_max_dev.py`, `threshold_transfer.py` in Phase II).
  - **Final results.** Pair A reported the drift fix and the threshold rule as tables, because a few numbers side by
    side carried the result. Pair B's results needed a picture: maps, curves, spectrograms.
  - **What AI changed.** AI changed how much each pair drew, not why. Pair B used it to try many layouts; Pair A, in
    Phase II, used it to write the table scripts faster.

## Findings and where AI misled us

- **How the findings fit together.** Because the pairs owned complementary questions, the findings formed one coherent
  story: NAVE scores best overall, but for Z-calls it acts like a narrow-band tone detector (Q1) and for D-calls it
  uses the 26 Hz Z chorus as context (Q2), tying it to its training years and sites. When a model misses a D-call, it
  still looks at the call; most misses are short fin whale downsweeps or copied labels (Q3).
- **Found by one pair only.** Phase I: Pair A (human-only) found the pitch drift and shared five-seed misses; Pair B
  (AI-aided) found the burst sensitivity (−31 %), tile-edge misses (fixed by centre stitching, +0.025 macro F1), and
  loudness effect. Phase II: Pair A built the test-time drift fix (`shift+max`, DC-offset mean removal) and the
  label-free threshold rule (+0.025 macro F1 on BMABZ only, exploratory); Pair B audited and confirmed the 344 copied
  2014 → 2015 labels (1 in 8 D labels), lowering three-model shared misses on D from 43 % to 35 %.
- **Where AI led to misinterpretations, and how human checks caught them:**
  - **Phase I, −0.18 F1 fusion bug:** the first three-model fusion made NAVE look 0.18 worse than its known
    single-model score. Comparing against that known score exposed a float32 rounding bug in the AI-written fusion code.
  - **Phase I, precision from model agreement:** AI proposed inter-model agreement as a precision estimate on
    unlabelled audio. Checking it on a labelled dev site showed it was off by ~0.3, so we dropped it.
  - **Phase II, ×11.6 flat-band retraining shortcut (W67, W78):** NAVE retrained with 24 to 28 Hz flattened looked like
    a clean result because the chorus cue flipped sign. Registering a control on 60 call-free backgrounds showed the
    flat band itself raised D output **11.6 times on average** (6.1× to 16.5× across seeds). Only retraining with the
    band transplanted from call-free audio (W79) answered Q2 without a shortcut.
  - **Phase II, TCAV constant-channel bug (W49):** the first TCAV script standardised channels so NAVE's 95 constant
    block-4 channels dominated every CAV. Even after fixing it to raw activations, random directions scattered 0 to 1,
    leaving TCAV with almost no power here.
  - **Phase II, one seed taken for the model (W84):** Pair A's chained `shift+max` was first reported on seed 666
    (recall 0.27 → 0.56 at −0.5 Hz, 0.09 → 0.55 at −0.75 Hz; confirmed on rerun: 0.274 → 0.561 and 0.090 → 0.551). Run
    on the four other seeds it helped less (mean 0.24 → 0.49 and 0.08 → 0.48; five-seed mean 0.24 → 0.51 and 0.08 →
    0.49), so slide 6 shows the five-seed mean rather than seed 666 alone.
  - **Phase II, labels taken as truth (W77):** until the manual label audit, the 344 copied `kerguelen2015` labels
    counted as missed calls (43 % instead of 35 % of D-calls missed by all three models).

## Speed and the cost of checking

AI made Phase II much faster, but a real share of the time went into verification — and every check cost less than the
error it caught:

- catching the ×11.6 flat-band shortcut cost a registered control (W78) and a second round of five-seed retraining with
  the band transplanted (W79), about one extra day (30.11 to 01.12);
- replicating Pair A's drift fix cost four parallel seed runs, a rerun of seed 666 with the same scripts (W84), and
  fixing a path bug in `w84_check.py` that initially read the wrong output folder;
- the label audit was the slowest step because the 344 copied boxes had to be traced by hand in the 2014 and 2015
  spectrograms and confirmed with the BioDCASE organisers;
- before submission we regenerated all 14 slide figures from the repo code and checked them against the deck.

Without these checks, three wrong statements would have reached the slides: a retraining result driven by a new
shortcut, a drift fix judged from one seed, and 344 copied labels counted as missed calls — just like Phase I's −0.18
F1 fusion bug.

## Confidence

- **Pair B (Q3, label audit, shared XAI tests).** Most confident where a pre-registered test held across all five seeds
  with an explicit control: the 26 Hz chorus cue for D-calls (saliency, 100–104 Hz control-band removal, tone-only
  input, and lower D F1 in all five transplanted seeds) and the 344 copied labels (box energy against random boxes,
  traced by hand, confirmed by the organisers). Less confident where effects depend on the site (the chorus cue matters
  most at `casey2017`, W80). The missed D-call on slide 9 is one example; the claim rests on 50 missed against 50 found
  calls. Least confident about precision on unlabelled 2019/20 audio: the blind listening check planned at the midpoint
  (`aivis/phase1/listen.py`, `notebooks/03_listening_check.ipynb`, LC1 to LC4) was built as a pack but **not carried
  out** (decided 01.12.2026), so precision on the 2019/20 sites stays unmeasured.
- **Pair A:** Drift fix: it helps in all five seeds (recall 0.24 → 0.51 on average), but the registered 0.50 recall bar was 
  met in only 2 of 5 seeds (666 and 42, W84). Our own chained-shift and DC-offset runs were seed 666 only (before W84 ran the other four seeds).
  The drift is simulated, exactly 0.5 Hz, and we have no labels on the real 2019/20 audio, so we trust that it helps but not the
  size of the gain. Label-free threshold rule: we are less sure. It only works for BMABZ (macro B 0.501 → 0.526). Applied to all
  three classes it is worse in every seed (macro B 0.454, BP F1 0.518 → 0.327), because the call rate per hour is similar across
  sites for BMABZ (1.7 times apart) but not for BP (12 times). It is tested on three dev site-years, two of them at Kerguelen,
  and not on 2019/20, and the seed 1 near-tie at kerguelen2014 (0.5487 against 0.5490) shows how much one threshold can move a
  result, so we treat it as exploratory.

## How we collaborated with the AI

**Most helpful:** implementing and running many tests and seeds, turning a question into code and a table-driven figure
within hours, re-running everything after a fix, and keeping tables, figures, and preregistration rows in one place.

**Least helpful:** deciding what is true. AI's first readings were often confident and plausible, yet close to half of
the Phase I tests and **about two thirds of the 83 registered Phase II tests (59 of 83; 22 fully supported plus 2
supported trivially in W0 and W9, against 12 refuted outright, 11 multi-part tests with at least one refuted part, 23 not
supported, and 13 partly supported)** did not hold fully as registered in
[`ai-interactions/preregistration.md`](ai-interactions/preregistration.md). AI was also least helpful on label-integrity
questions and on plain-language text for an audience.

**Where human intervention stayed critical:**

- pre-registering every hypothesis and explicit refutation criterion before running;
- comparing every new number against a known baseline (catching the −0.18 F1 float32 fusion bug in Phase I);
- adding a control immediately whenever a result looked too clean (catching the ×11.6 flat-band retraining shortcut in
  W78);
- inspecting audio spectrograms and annotations by hand (tracing the 344 copied 2014 → 2015 labels and confirming them
  with the BioDCASE organisers);
- domain knowledge: noticing the multi-year Z-call drift without AI in Phase I and knowing that class D mixes blue
  whale D-calls with fin whale 40 Hz downsweeps;
- repeating a result on all five seeds before putting it on a slide (W84) and rewriting AI slide drafts into plain
  words (Klaus's review).

**Best practices we keep:**

1. Pre-register every test, including what would prove it wrong, before the run.
2. Compare every new number with one you already know.
3. Put a control next to every intervention, and add another control whenever a result looks too clean.
4. Report the mean over seeds, not the best single seed.
5. Keep humans on data integrity, labels, and the domain question.
6. Ask for several options and choose yourself, for analyses and for figures.
7. Write audience-facing text yourself, or rewrite the AI's draft in plain words.
8. Sketch a figure on paper first, let the AI build it from the sketch, then fix the details by eye.

## Pair A, Phase II (Abhirup Mitra, Gaurav Parajuli)

**Tools and what for.** We used Claude (Anthropic) as a coding agent with access to our project folder, running on a laptop GPU. 
It wrote the scripts for the drift fix, the DC-offset and chained-shift checks and the label-free threshold rule and read the result 
tables; the scripts were then checked and executed by us.

**Drift fix.** We asked Claude for scripts for the DC-offset and off-grid (−0.75 Hz) questions, seed 666 only. Claude had blamed the extra
D and BP false alarms on the DC offset, and removing the file mean confirmed it (D precision 0.392 → 0.480, 0.536 without drift). The chained shifts 
took recall from 0.274 to 0.561 at −0.5 Hz and from 0.090 to 0.551 at −0.75 Hz, so we now call 0.59 recall an upper bound.

**Threshold rule.** Claude suggested setting a new site's threshold so that its detections per hour match the other sites, 
and we only keep it for BMABZ (macro B 0.501 → 0.526), because on all three classes it is worse in every seed (0.454, 
BP F1 0.518 → 0.327). The rule assumes a similar call rate at every site, which holds for BMABZ (labels per hour differ 1.7 times) 
but not for BP (12 times).

**Where the AI helped most.** The scripts were written faster and were better optimized than we would have managed ourselves. 
It also found why our no-drift BMABZ F1 (0.506) differed from the other group's (0.518): from their seed 1 counts it recomputed 
the F1 and showed a near-tie between two thresholds at kerguelen2014, which each side broke differently.

**Where it misled us.** It stated the DC mechanism before testing it. It showed the threshold-rule gain for BMABZ only, though the 
all-class failure was in the saved table. It gave 0.593 as the headline when it was a best case. Its first explanation for the 0.506 
against 0.518 gap was the threshold grid, and it claimed the two grids agree within 0.005 when BMABZ F1 was 0.506 against 0.519. We caught 
these by reading each number against the CSV it came from. It also vastly under-estimated the five-seed drift execution time. 

**AI-aided in Phase II against human-only in Phase I.** Phase II was not broader. We again stayed on one claim and followed it, 
from shift+max to chained shifts, DC offset and the off-grid drift. What changed is that each follow-up script came back within one session. 
Checking the numbers and the text took longer than writing the scripts, but the time gained from this was offset by the constant verification 
needed.
