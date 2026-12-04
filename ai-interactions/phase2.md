# Phase II: important AI interactions (both pairs)

Phase II questions, agreed by all four of us and taken from Phase I: what in a call makes a model say whale (Q1, from
the pitch drift), whether a model uses more than the call itself (Q2, from the loud burst), and where a model looks
when it misses a call (Q3, from the calls all models miss). Pair A took Q1 and Q2, Pair B took Q3. Test ids (W0 to
W84) refer to [`preregistration.md`](preregistration.md).

**Who used AI.** After the switch, Pair A (Abhirup Mitra, Gaurav Parajuli) was the AI-aided pair. Pair B (Matthias
Nagl, Klaus Lex) used AI as well: Matthias implemented and ran the explanation code for both pairs' questions with
Claude (Anthropic), in chat and as a coding agent with access to the repo and the CP servers. The strict separation
of Phase I therefore does not hold for Phase II, and this record has a part for each pair.

Each entry: what we asked for, what the AI produced, and what we decided or caught. Prompts are shortened to what we
asked for.

## Pair B (Matthias Nagl, Klaus Lex)

### 1. From Phase I findings to registered tests (12 to 14.11.2026, W0 to W23)

- **We asked for:** tests that open the models for every open Phase I finding, with gradients, activations and weights
  instead of outputs only.
- **AI produced:** candidate tests per finding (attribution in and around the call, how much context a model uses,
  probes per layer, the training epochs), adapters that give the same internal views for all three models, and a
  fixed set of calls and false alarms to run them on.
- **We decided:**
  - freeze that set before computing any map, so no test is tuned on what it shows;
  - start with a sanity check that the maps explain the trained models and not the architecture (W0);
  - register every test before running it, as in Phase I.
- **Kept as not supported or refuted:** most of the first round, for example that a loud burst pulls NAVE's evidence
  away from the call (W3, refuted) or that NAVE's pitch window narrows gradually while it trains (W16, refuted: it
  is already narrow after two epochs).

### 2. Lecture techniques tied to our questions (23.11.2026, W46 to W52)

- **We asked for:** the lecture techniques (feature visualisation, saliency, TCAV, a surrogate tree, nearest
  neighbours, projections per layer) on the three models, each one tied to a question, not a gallery of maps.
- **AI produced:** `aivis/phase2/neurons.py` and `aivis/phase2/lecture.py`, one step per technique.
- **We decided:**
  - keep TCAV in the record as a technique that did not work, with the reason: the random directions already give 0
    or 1, so the test has almost no power here (W49, suppl 3);
  - follow up the feature visualisation: NAVE's Z-call neuron wants a clean 26 Hz line but fires most on D-calls in
    the chorus (W47). That observation became Q2.

### 3. The chorus cue: from a saliency map to retraining (23 to 30.11.2026, W48, W58 to W67, W78, W79)

- **We asked for:** whether the 26 Hz chorus is evidence for D-calls, tested by changing the input and finally by
  retraining NAVE without it.
- **AI produced:** band removal with a control band at 100 Hz and a tone-only input (W48), then
  `aivis/phase2/train_band.py`, which retrains five NAVE seeds with 24 to 28 Hz flattened (W67).
- **We caught (×11.6):** the first retraining looked like a clean result, because the cue had flipped. A control on
  60 call-free backgrounds, registered before we used the result (W78), showed that the flattened band itself had
  become evidence for D: with no call present, the D output rose 6 to 16 times (11.6 times on average) when the band
  was flat. The models had learned a new shortcut instead of losing the old one.
- **We decided:** retrain once more with the band transplanted from call-free audio (W79). Then the cue is gone and
  D F1 drops in all five seeds (−0.031 on average). The flattened version stays on slide 8 as a failed first try.

### 4. Missed calls: saliency and a surrogate tree (23 to 28.11.2026, W50, W55)

- **We asked for:** saliency on missed D-calls compared with found D-calls of the same loudness, instead of single
  maps, and a small tree that says when NAVE misses a call.
- **AI produced:** the matched comparison (50 missed, 50 found), Grad-CAM on the front end, and a three-level tree.
- **We decided:** report W55 (a) as refuted (less of the saliency lies in the label box of a missed call, but the total
  is not lower), and keep the tree's reading open until the labels were checked (entry 5).

### 5. Label audit: 344 copied labels (30.11 to 02.12.2026, W74 to W77)

- **Starting point:** the threshold audit (W74 to W76) and NAVE finding 1 of the 344 fin whale downsweep labels of
  kerguelen2015.
- **We asked for:** the level inside every label box against its surroundings, per site, with random boxes of the same
  size as a control (W77).
- **AI produced:** `aivis/phase2/thraudit.py` (`copies`, `copyfig`). The kerguelen2015 boxes hold no more energy than
  random boxes (median −0.39 against −0.36 dB), the kerguelen2014 boxes do (+3.77 dB).
- **We checked by hand:** we traced the copies in the spectrograms of both years, the same boxes at the same seconds,
  before reporting them, and the organisers confirmed it. Part (b) of W77 failed by the letter, because our bound was
  too tight for coarse box sizes; the copy itself stands.
- **Effect:** 1 in 8 D labels is a copy. Without them, 35 % instead of 43 % of the D-calls are missed by all three
  models, and the tree's split at 1.7 s (entry 4) turns out to separate mostly call types: 81 % of the D labels
  under 1.7 s are fin downsweeps, and 40 % are copied labels.

### 6. Replicating Pair A's drift fix (04.12.2026, W84)

- **We asked for:** Abhirup's drift scripts set up in our repo so that four more NAVE seeds run in parallel, with the
  bar taken from his seed 666 result registered before the runs.
- **AI produced:** `aivis/phase2/drift/` (one output folder per seed) and `w84_check.py`, which reads the result
  tables and applies the registered bar.
- **Result:** refuted as registered. Shift+max helps in all four seeds (recall 0.24 → 0.49 at 0.5 Hz lower, on
  average), but the expected recall of at least 0.50 holds only in seed 42.
- **We decided:** slide 6 shows the mean of all five seeds instead of seed 666 alone.
- **AI error:** the first version of the check script looked in the wrong output folder and reported that no tables
  existed. We saw it when we ran it on the server.

### 7. Slides and figures (end of November to 04.12.2026)

- **We asked for:** several figure options per slide from the real tables, the deck itself, and later cuts to fit
  10 minutes.
- **AI produced:** options per figure, the slide figures in code (`aivis/phase2/deck.py`,
  `aivis/phase2/deck_options.py`) and drafts of the slide text and speaker notes.
- **We changed:**
  - slide text that read as generated (long, abstract headlines, vague phrases like "around the call") into plain
    words, after feedback from Klaus;
  - an off-palette colour (violet) into black;
  - the drift strip from one seed to the mean of five (entry 6).
- **We checked:** all 14 figures in the deck were drawn again from the repo code and compared with the deck: the same
  data, only the font rendering differs.

### Failure patterns we noticed

- A result that works for the wrong reason: the flattened band became a new shortcut (×11.6), found only through a
  control.
- One seed taken for the model: seed 666 recovered more from the drift than the four other seeds.
- Labels taken as truth: 344 copied labels counted as missed calls until the audit.
- Code errors that look like results or like missing results: the wrong output folder in the W84 check.
- Plausible mechanisms that did not hold: about a third of the 83 Phase II tests held as registered; the rest held
  only in part, were not supported, or were refuted.
- Text that sounds right but is vague or reads as generated.

### What worked

- Registering every test before running it, and registering a control as soon as a result looked surprising (W78).
- A control next to every intervention: a band at 100 Hz, call-free backgrounds, random boxes.
- Comparing with numbers we already knew: the released seed's score, the base seeds before retraining.
- Repeating a result on all seeds before it goes on a slide (W84).
- Looking at the data ourselves for label questions: the AI measured, we traced the copies and asked the organisers.
- Drawing every slide figure from the tables in code, so it can be drawn again and checked.

> Klaus: add anything from your side that is missing here.

## Pair A (Abhirup Mitra, Gaurav Parajuli)

> **Placeholder, to be filled in by Abhirup and Gaurav.** Paste your Phase II prompts and notes here, in the same form
> as Pair B's part: for each important interaction, what you asked for (the prompt, shortened), what the AI
> produced, and what you accepted, changed or rejected, and why.

Suggested entries:

- **Q1 and Q2:** how you set the questions and expectations, and what you asked the AI for.
- **Drift fix at test time:** shift+max, the chained shifts, the DC offset and the mean removal (`aivis/phase2/drift_*.py`,
  `aivis/phase2/shift_max_dev.py`).
- **Label-free threshold rule:** why it only works for BMABZ (`aivis/phase2/label_free_threshold_rule.py`,
  `aivis/phase2/threshold_transfer.py`).
- **Failure patterns** you saw in the AI's suggestions or code.
- **What worked** for you.

<!-- PAIR A: paste your entries below this line -->
