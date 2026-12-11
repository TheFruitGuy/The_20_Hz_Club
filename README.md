# The 20 Hz Club

Group project for JKU 364.036 AI and Visualization, WS 2026.

**[Final video](https://drive.google.com/file/d/15YvSx6ci_ulxSWBJMViutamq5G8JQNCJ/view?usp=sharing)** · **[Interactive dashboard](https://thefruitguy.github.io/The_20_Hz_Club/)** · [final slides](results/phase2/slides/final_slides.pdf) · [further results](suppl.md)

## Team

| name | student id | pair | Phase I | Phase II (formal role) |
|---|---|---|---|---|
| Matthias Nagl | k01126326 | Pair B | AI-aided | human-only |
| Klaus Lex | k01027570 | Pair B | AI-aided | human-only |
| Abhirup Mitra | k12137014 | Pair A | human-only | AI-aided |
| Gaurav Parajuli | K12455655 | Pair A | human-only | AI-aided |

The pairs switched formal roles for Phase II (matching the v5 slides). The strict human-only separation held in
Phase I, but blurred in Phase II when Matthias used Claude on the CP servers to scale heavy shared XAI experiments
across both pairs' questions (see [Phase II](#phase-ii) and [`ai_reflection_final.md`](ai_reflection_final.md)).

## Project

- **Task:** [BioDCASE 2026 Task 2](https://biodcase.github.io/challenge2026/task2), detecting Antarctic
  blue and fin whale calls in long underwater recordings (250 Hz). Three classes: BMABZ (blue whale A, B
  and Z-calls), D (D-calls and 40 Hz downsweeps) and BP (fin whale 20 Hz pulses).
- **Models:** the YOLO baseline of the task (object detection on spectrogram images), Whale-VAD and NAVE
  (both give a probability for every 20 ms frame).
- **Dataset:** the task's dev set (train and validation sites with expert labels) and eval audio (four
  new sites from 2019/20, no public labels), both from Zenodo.
- **Phase I question:** how do the three detectors behave beyond one leaderboard score? Which calls do
  they miss, how do they react to pitch, loudness and faint calls, and how far can we trust the labels?
- **Phase II questions:** what in a call makes a model say whale (Q1), whether it uses more than the call itself (Q2), and where
  it looks when it misses a call (Q3).

## Dashboard

**<https://thefruitguy.github.io/The_20_Hz_Club/>**

The results behind the slides on one page, to click through:

- **The task:** five example minutes with the labels, the scores of the three models and the sound
- **Q1 · Probes:** the Phase I probes as ICE curves, one line per call
- **Q2 · Chorus cue:** saliency, the band-removal test and the retraining per seed and site
- **Q3 · Missed calls:** saliency on missed calls, the matched pairs and the three kinds of D labels

No new test, it reads the tables behind the slides. The file is [`docs/index.html`](docs/index.html), rebuilt with
`python -m aivis.phase2.dashboard`. Built with Claude ([`ai-interactions/phase2.md`](ai-interactions/phase2.md),
entry 8).

## Phase I results

The midpoint slides are in
[`results/phase1/slides/midpoint_slides.pdf`](results/phase1/slides/midpoint_slides.pdf), their figures in the
same folder, made with `python -m aivis.phase1.slidefigs` from the Phase I tables. Every test, with
what we expected before running it, is in [`ai-interactions/preregistration.md`](ai-interactions/preregistration.md).

Human-only pair:

- The five NAVE seeds miss the same calls: 27 % of the blue whale calls are missed by all five, against
  0.9 % if the seeds failed independently.
- NAVE only listens in a narrow pitch band. The Z-calls got lower over the years, so at the 2019/20 pitch
  it finds 19 of 100 known calls instead of 55. Shifting the 2019/20 audio up gives 2.5 times more
  detections per hour.

AI-aided pair:

- About 40 pre-registered tests, among them synthetic probes: the same call 1 Hz lower, 20 dB louder, with a loud
  burst 20 s away, or at the edge of the model's window.
- A loud burst anywhere in NAVE's 60 s window costs it about a third of the calls it finds (−31 %).
- NAVE misses calls at the edges of its 60 s tiles; a decoding change fixes it (+0.025 macro B).
- Faint calls never reach the threshold. A typical call only gets over the model's own threshold above
  about 2 dB SNR for NAVE, 4 dB for Whale-VAD and 10 dB for YOLO.
- Each model goes wrong in its own way: YOLO finds calls twice and misses others, Whale-VAD adds short
  noise detections, NAVE merges calls that are close together.
- Half of the 2019/20 Z-calls at Kerguelen fall below the pitch band where NAVE listens.
- Loudness changes what each model finds: at +20 dB Whale-VAD gives more than twice as many false alarms
  and NAVE finds fewer calls, YOLO hardly changes.

## Phase II

For Phase II the pairs switched formal roles: **Pair A** (Abhirup Mitra, Gaurav Parajuli, formally AI-aided) owned Q1,
Q2, and the test-time drift fix and threshold rule, while **Pair B** (Matthias Nagl, Klaus Lex, formally human-only)
owned Q3 (missed-call diagnosis and label audit). In practice, the strict Phase I separation blurred when Matthias
implemented and ran the shared Phase II XAI code (`aivis/phase2/`: ICE, neurons, saliency, band removal, five-seed
retraining, saliency on misses, surrogate tree, label audit, event explorer, and slide figures, so everything except
Pair A's standalone drift fix and threshold-rule scripts) with Claude on the CP servers so all multi-seed runs stayed
reproducible in one repository. Every test is pre-registered before its run in
[`ai-interactions/preregistration.md`](ai-interactions/preregistration.md) (W rows; 83 tests, `W0` to `W84` excluding
two illustrations), the 344 copied 2014 → 2015 labels were traced by hand and confirmed with the BioDCASE organisers,
and further results are in [`suppl.md`](suppl.md).

### Pair A (Abhirup Mitra, Gaurav Parajuli, formally AI-aided in Phase II): what makes a model say whale (Q1), and what context it uses (Q2)

- ICE curves: blue whale calls are lost within 1 Hz below the training pitch. NAVE finds 36 of 40 probe calls as
  recorded and 3 one hertz lower (Whale-VAD 34 and 1, YOLO 25 and 2).
- A plain tone at the same pitch is found as often as the real call (NAVE 88 % against 80 %).
- Feature visualisation: NAVE's Z-call neuron wants a clean 26 Hz line, but fires most on D-calls in the chorus
  ([`suppl.md`](suppl.md)).
- Saliency maps: NAVE and Whale-VAD use the 26 Hz Z chorus to find D-calls, YOLO only the call.
- Taking the 24 to 28 Hz band away lowers the D score (NAVE −6.8 %, Whale-VAD −5.3 %, YOLO 0); a 26 Hz tone alone
  raises NAVE's D output 7 times.
- NAVE retrained without the chorus, five seeds: flattening the band created a new shortcut; with the band
  transplanted from call-free audio, D F1 drops in all five seeds (−0.03 on average), and how much depends on the site.

Drift fix at test time:

We tested how NAVE copes with the Z-call pitch drift. We shifted the dev audio down 0.5 Hz, about the size of the drift, and tried to recover it by also running the audio shifted up and taking the frame-wise maximum ("shift+max"). Five seeds, dev sites, thresholds tuned leave-one-site-out (0.05 threshold step).

| dev audio | BMABZ recall | BMABZ F1 | macro B |
|---|---|---|---|
| as is | 0.58 | 0.51 | 0.50 |
| shifted down 0.5 Hz | 0.25 | 0.36 | 0.43 |
| shifted down 0.5 Hz, shift+max | 0.59 | 0.52 | 0.46 |

- Shift+max costs nothing without drift (macro B +0.003).
- The 0.59 is an upper bound, because the maximum contains the undrifted audio. With the shifts applied to the drifted audio instead (seed 666, rerun with the same scripts on 04.12.2026), recall goes 0.27 → 0.56 (0.274 → 0.561) at −0.5 Hz and 0.09 → 0.55 (0.090 → 0.551) at −0.75 Hz, a drift that is not in the shift set. In the four other seeds (registered as W84) it helps less: 0.24 → 0.49 and 0.08 → 0.48 on average (mean of all five seeds: 0.24 → 0.51 and 0.08 → 0.49), and our expected recall of at least 0.50 held only in seed 42 among the four new seeds.
- The shift adds false alarms: its DC offset becomes a slow wobble that D and BP react to. Removing the file mean before shifting brings BP F1 back to its undrifted value (seed 666).
- A label-free threshold rule, which sets a site's threshold so that its detections per hour match the other sites, raises BMABZ F1 from 0.519 to 0.594 and macro B from 0.501 to 0.526 (+0.025, all five seeds, 0.02 threshold step), mostly at kerguelen2014. It only works for BMABZ: applied to all three classes, macro B falls to 0.454 (worse in all five seeds), mainly because BP F1 drops from 0.518 to 0.327 (D from 0.435 to 0.410). The rule assumes a similar call rate at every site. That holds for BMABZ (labels per hour differ by 1.7 times between the three sites) but not for BP (12 times). It is tested on three site-years, two of them at the same place, so it is exploratory.

### Pair B (Matthias Nagl, Klaus Lex, formally human-only in Phase II): why the models miss calls (Q3)

- Saliency maps on missed D-calls: all three models look at the call. Over 50 missed and 50 found calls of the same
  loudness, NAVE's focus on the label box is no lower (7.5 against 6.2 times).
- A surrogate decision tree (lecture 4): the misses are mostly short labels (under 1.7 s), and two thirds of them are
  fin whale downsweeps, which are also in class D. NAVE finds 16 % of those, against 53 % of the blue whale D-calls.
- Label audit: 344 fin downsweep labels at kerguelen2015 are copies of the kerguelen2014 labels (same boxes at the
  same seconds, no calls inside), 1 in 8 of all D labels. Traced by hand and confirmed by the organisers. Without
  them, 35 % instead of 43 % of the D-calls are missed by all three models.

## Repo

```
aivis/              our code: running the models, scoring, the Phase I analyses (aivis/phase1/)
notebooks/          01 first look at data and models, 02 Phase I tables, 03 listening check
results/phase1/     slide figures (aivis/phase1/slidefigs.py)
aivis/phase2/       Phase II: the explanation tests (python -m aivis.phase2.run_all, lecture.py, cue.py, train_band.py,
                    explorer.py interactive HTML event explorer, deck.py / deck_options.py for the slide and suppl
                    figures) and Pair A's drift fix and threshold rule (drift_*.py, shift_max_dev.py,
                    label_free_threshold_rule.py, run as scripts)
results/phase2/     Phase II tables (csvs/), the figures of suppl.md (suppl/) and the final slide deck (slides/)
docs/index.html     interactive dashboard of the results behind the slides (aivis/phase2/dashboard.py); the
                    tables and maps it reads are in results/phase2/dashboard/
suppl.md            further Phase II results that did not fit into the talk
ai-interactions/    records of our GenAI use, Phase I (phase1.md) and Phase II (phase2.md), and preregistration.md
                    (every test, written before the run)
config/ scripts/    pinned versions, the setup script and the Phase II server runs (scripts/phase2_runs.sh)
```

- Final video (10 minutes): [Google Drive](https://drive.google.com/file/d/15YvSx6ci_ulxSWBJMViutamq5G8JQNCJ/view?usp=sharing), backup copy in the repo:
  [`results/phase2/slides/final_presentation.mp4`](results/phase2/slides/final_presentation.mp4) (93 MB, H.265)
- Final slide deck: [`results/phase2/slides/final_slides.pdf`](results/phase2/slides/final_slides.pdf)
- Dashboard: <https://thefruitguy.github.io/The_20_Hz_Club/> (see [Dashboard](#dashboard))
- Video on slide 2 (one minute of audio, 8 times faster, with the labels and what each model finds):
  [`results/phase2/slides/slide2_example_minute.mp4`](results/phase2/slides/slide2_example_minute.mp4), made with
  `python -m aivis.phase2.deck_options example_video_gs`
- Final reflection on GenAI use: [`ai_reflection_final.md`](ai_reflection_final.md)
- Midpoint files: [`ai_reflection_midpoint.md`](ai_reflection_midpoint.md), [`ai-interactions/`](ai-interactions/),
  [`team-info.json`](team-info.json), [`workload.json`](workload.json)
- Progress-update video: [Google Drive](https://drive.google.com/file/d/1PwkOyK-NHCzf-FPXbLSSO_JqnWnKydOG/view?usp=sharing).

## Code map

Where the code behind each finding is, which pair owned the question, how to run it again and where it is shown.
**Pair A** is Abhirup Mitra (`k12137014`) and Gaurav Parajuli (`K12455655`), human-only in Phase I, formally AI-aided
in Phase II. **Pair B** is Matthias Nagl (`k01126326`) and Klaus Lex (`k01027570`), AI-aided in Phase I, formally
human-only in Phase II (with Matthias running shared Phase II XAI code across both pairs' questions on the CP servers,
see [Phase II](#phase-ii)). "Slide" means the final v5 presentation, "suppl" a section of [`suppl.md`](suppl.md). Test
ids (S6, W48, ...) refer to [`ai-interactions/preregistration.md`](ai-interactions/preregistration.md), whose rows also
name the module of every test that is not listed here. Commands run from the repo root after the [setup](#setup); all
files stay where they are.

**Shared**

| what | code | command | shown in |
|---|---|---|---|
| the three models, the official scorer, thresholds | `aivis/predict.py`, `aivis/evaluate.py`, `aivis/tune.py` | `python -m aivis.predict nave --split validation` (also `yolo`, `whalevad`), `python -m aivis.evaluate outputs/nave/validation`, `python -m aivis.tune outputs/nave/validation` | slide 3 |
| the task example: one minute, its labels and what each model finds | `aivis/phase2/deck_options.py` | `python -m aivis.phase2.deck_options example_task` (also `example_video`, `models_v3`) | slides 2 and 3 |

**Phase I: how do the models behave?**

| # | finding | pair | code | command | shown in |
|---|---|---|---|---|---|
| 1 | The five NAVE seeds miss the same calls (27 % of the blue whale calls missed by all five, 0.9 % expected) | Pair A, human-only | Pair A's code: `aivis/phase1/seed_agreement.py` (with `aivis/phase1/decode_sweep.py`); Pair B's follow-up on all classes: `aivis/phase1/seed_agree.py` | `python aivis/phase1/seed_agreement.py`, `python -m aivis.phase1.seed_agree` | midpoint slides (`python -m aivis.phase1.slidefigs seed_misses`) |
| 2 | NAVE listens in a narrow pitch band and the Z-calls got lower over the years: 19 instead of 55 of 100 calls at the 2019/20 pitch, 2.5 times the detections with the 2019/20 audio shifted up | Pair A, human-only | Reproducible F1/F2 tests and Z-call pitch per year: `aivis/phase1/followups.py`, `aivis/phase1/reportfigs.py` (Pair A's Phase II drift extension: `aivis/phase2/drift_recovery.py`, `aivis/phase2/shift_max_dev.py`) | `python -m aivis.phase1.followups all`, `python -m aivis.phase1.reportfigs` | slide 5 (`python -m aivis.phase2.deck_options pitch`) |
| 3 | Synthetic probes: the same call 1 Hz lower, 20 dB louder, with a loud burst 20 s away, at the edge of the model's window | B, AI-aided | `aivis/phase1/probes.py` | `python -m aivis.phase1.probes make`, then `run` and `collect` | slide 4 (`python -m aivis.phase2.deck v3`) |
| 4 | A loud burst anywhere in NAVE's 60 s window costs about a third of the calls it finds (−31 %), in every seed (S6) | B, AI-aided | `aivis/phase1/probes.py`, `aivis/phase1/seeds.py` | `python -m aivis.phase1.seeds run`, then `report` | slide 5 |
| 5 | Loudness: at +20 dB Whale-VAD gives more than twice the false alarms, NAVE finds fewer calls, YOLO hardly changes (S5, L4, M1 to M4) | B, AI-aided | `aivis/phase1/probes.py`, `aivis/phase1/extra.py`, `aivis/phase1/ablate.py` | `python -m aivis.phase1.extra level`, `python -m aivis.phase1.ablate report` | slide 4 (spoken), midpoint slides (`python -m aivis.phase1.slidefigs loudness`) |
| 6 | NAVE misses calls at its tile edges; centre stitching fixes it without retraining (+0.025, E1, E2) | B, AI-aided | `aivis/phase1/followups.py`, `aivis/phase1/decode.py` | `python -m aivis.phase1.followups e2` | midpoint slides |
| 7 | Faint calls never reach the threshold (about 2, 4 and 10 dB SNR for NAVE, Whale-VAD and YOLO) | B, AI-aided | `aivis/phase1/slidefigs.py` | `python -m aivis.phase1.slidefigs threshold_vs_snr` | midpoint slides |
| 8 | Each model fails in its own way: YOLO finds calls twice, Whale-VAD adds short noise detections, NAVE merges close calls | B, AI-aided | `aivis/phase1/anatomy.py`, `aivis/phase1/views.py` | `python -m aivis.phase1.anatomy` | midpoint slides |
| 9 | Ablations and frequency-shift augmentation (L, A, G, H, M) | B, AI-aided | `aivis/phase1/ablate.py`, `aivis/phase1/fdy_test.py`, `aivis/phase1/layer_test.py` | `python -m aivis.phase1.ablate run`, then `report` | not in the talk |
| 10 | Combining the three models (EN1 to EN4) | B, AI-aided | `aivis/phase1/ensemble.py` | `python -m aivis.phase1.ensemble fuse`, then `report` | slide 11 (the fusion bug) |
| 11 | Decoders (D, R, F) | B, AI-aided | `aivis/phase1/decode.py` | `python -m aivis.phase1.decode run` | not in the talk |
| 12 | Blind listening check (LC1 to LC4; the pack is built, the labelling was not carried out) | B, AI-aided | `aivis/phase1/listen.py`, `notebooks/03_listening_check.ipynb` | `python -m aivis.phase1.listen pack` | not in the talk |

All of Phase I in one go: `python -m aivis.phase1.run_all`.

**Phase II: what did the models learn?** Question ownership matches the v5 slides: **Pair A** (formally AI-aided) owned
Q1, Q2, and the drift fix / threshold rule (rows 1 to 11); **Pair B** (formally human-only) owned Q3 and the
context-level ablation (rows 12 to 15). Rows 4, 10 and 11 are Abhirup Mitra's standalone scripts (set up for multi-seed
W84 server runs in `aivis/phase2/drift/`); the shared XAI pipeline code behind rows 1 to 3, 5 to 9 and 12 to 15 (plus
the interactive event explorer `aivis/phase2/explorer.py` and the `suppl 6` dot plot in `deck_options.py`) was
implemented and run by Matthias Nagl with Claude on the CP servers across both pairs' questions.

| # | finding | question, owner | code | command | shown in |
|---|---|---|---|---|---|
| 1 | ICE curves: blue whale calls are lost within 1 Hz below the training pitch | Q1, Pair A | per-call scores of the Phase I shift probe (`aivis/phase1/probes.py`), curves in `aivis/phase2/deck.py` | `python -m aivis.phase1.probes collect`, `python -m aivis.phase2.deck v2` | slides 6 and 10 |
| 2 | A plain tone at the training pitch is found as often as the real call (W26) | Q1, Pair A | `aivis/phase2/stimuli.py` | `python -m aivis.phase2.stimuli all` | slide 6 |
| 3 | Feature visualisation: NAVE's Z-call neuron fires most on D-calls in the chorus (W46, W47) | Q1, Pair A | `aivis/phase2/neurons.py` | `python -m aivis.phase2.neurons all --device cuda` | suppl 1 (`python -m aivis.phase2.deck v2`) |
| 4 | Drift fix at test time (shift+max): helps in all five seeds, but less than in seed 666 (W84) | Q1, Pair A | `aivis/phase2/drift_recovery.py`, `aivis/phase2/drift_dc_offset_chained_shift.py`, `aivis/phase2/shift_max_dev.py`; the same scripts set up for several seeds at once in `aivis/phase2/drift/` | `python aivis/phase2/drift/drift_recovery.py --seeds 0 --device cuda`, then `python aivis/phase2/drift/drift_dc_offset_chained_shift.py --seed 0 --pre mean --device cuda`, then `python aivis/phase2/drift/w84_check.py` | slide 6 (`python -m aivis.phase2.deck_options drift_fix`) |
| 5 | Saliency: NAVE and Whale-VAD use the 26 Hz chorus to find D-calls; taking 24 to 28 Hz away lowers the D score, a 26 Hz tone alone raises it (W48) | Q2, Pair A | `aivis/phase2/lecture.py` | `python -m aivis.phase2.lecture saliency --device cuda` | slides 7 and 10 (`python -m aivis.phase2.deck saliency`, `python -m aivis.phase2.deck_options example_chorus`) |
| 6 | NAVE retrained without the chorus, five seeds: the flattened band became a shortcut (W67, W78); with the band transplanted, D F1 drops in every seed (W79), by how much depends on the site (W80 to W82) | Q2, Pair A | `aivis/phase2/train_band.py`, `aivis/phase2/cue.py` | `python -m aivis.phase2.train_band --seed 0 --mode transplant`, `python -m aivis.phase2.cue retrained --variant trans --device cuda`, `python -m aivis.phase2.cue artefact --device cuda`, `python -m aivis.phase2.cue sites` | slide 8 (`python -m aivis.phase2.deck retrain`) |
| 7 | SpRAy: NAVE finds D-calls in two ways (W56) | Q2, Pair A | `aivis/phase2/gallery.py` | `python -m aivis.phase2.gallery spray --device cuda` | suppl 2 (`python -m aivis.phase2.deck strategies`) |
| 8 | TCAV, a technique that did not work here (W49) | Q2, Pair A | `aivis/phase2/lecture.py` | `python -m aivis.phase2.lecture tcav --device cuda` | suppl 3 (`python -m aivis.phase2.slides --only 19`) |
| 9 | UMAP per layer: the call types separate through the layers, D last (W52) | Q2, Pair A | `aivis/phase2/lecture.py` | `python -m aivis.phase2.lecture depth` | suppl 4 (`python -m aivis.phase2.slides --only 22`) |
| 10 | The DC offset behind the extra false alarms of the drift fix | Pair A | `aivis/phase2/drift_dc_offset_chained_shift.py` (`--pre mean`) | `python aivis/phase2/drift/w84_check.py --dc` | suppl 5 |
| 11 | A threshold rule without labels | Pair A | `aivis/phase2/label_free_threshold_rule.py`, `aivis/phase2/threshold_transfer.py` | `python aivis/phase2/label_free_threshold_rule.py` | suppl 6 (`python -m aivis.phase2.deck_options threshold_rule`) |
| 12 | Saliency on missed D-calls: all three models look at the call (W55) | Q3, Pair B | `aivis/phase2/lecture.py` | `python -m aivis.phase2.lecture misses --device cuda` | slides 9 and 10 (`python -m aivis.phase2.deck misses`) |
| 13 | Surrogate tree: the misses are mostly short labels, two thirds of them fin whale downsweeps (W50) | Q3, Pair B | `aivis/phase2/lecture.py` | `python -m aivis.phase2.lecture tree` | suppl 8, not on the slides (`python -m aivis.phase2.slides --only 20`) |
| 14 | Label audit: 344 fin downsweep labels copied from 2014 to 2015, 1 in 8 D labels (W77) | Q3, Pair B | `aivis/phase2/thraudit.py` | `python -m aivis.phase2.thraudit copies` | slide 9 (`python -m aivis.phase2.deck copies`) |
| 15 | A louder context, not other calls, holds a call down (W33, W34) | Pair B | `aivis/phase2/context.py` | `python -m aivis.phase2.context all` | suppl 7 (`python -m aivis.phase2.figures --only 14c`) |

**Supporting Phase II investigations & interactive explorer**

| scope, owner | focus & preregistered tests | code | documented / run |
|---|---|---|---|
| Q3, Pair B | Missed-call & false-alarm follow-ups (W13, W24–W27, W40–W45): SHAP baseline for the surrogate tree (`xai.py`), SNR vs. shared misses (`faint.py`), linear-probe readout gap & kNN training neighbours (`readout.py`, `neighbours.py`), and false-alarm UMAP/k-means atlas (`atlas.py`) | `aivis/phase2/xai.py`, `aivis/phase2/faint.py`, `aivis/phase2/readout.py`, `aivis/phase2/neighbours.py`, `aivis/phase2/atlas.py` | [`ai-interactions/preregistration.md`](ai-interactions/preregistration.md) |
| Context, Pair B | Context-level & normalisation follow-ups (W35–W39): frozen normalisation, pulse-train suppression, and real-recording context level (extends Row 15 `context.py`) | `aivis/phase2/norm.py`, `aivis/phase2/level.py` | [`ai-interactions/preregistration.md`](ai-interactions/preregistration.md) |
| Q1/Q2, Pair A | Chorus origin/emergence (`shortcut.py`, W58–W62), test-time flattening & DC-offset checks (`fix.py`, W63, W69–W73), training Z-call pitch (`pitch.py`, W21), and Abhirup's shared helpers imported locally by Pair A's Phase II scripts (`decode_sweep.py`, `seed_agreement.py`; same copies as in `aivis/phase1/`) | `aivis/phase2/shortcut.py`, `aivis/phase2/fix.py`, `aivis/phase2/pitch.py`, `aivis/phase2/decode_sweep.py`, `aivis/phase2/seed_agreement.py` | [`ai-interactions/preregistration.md`](ai-interactions/preregistration.md) |
| Shared | Interactive HTML event explorer: self-contained browser view with spectrogram, RISE/IG evidence maps, and score tracks across all three models | `aivis/phase2/explorer.py` | `python -m aivis.phase2.explorer` |
| Shared | Interactive dashboard ([`docs/index.html`](docs/index.html)): the results behind the slides in four views, with five example minutes to listen to. No new test, it reads the existing tables. Built with Claude on 09.12.2026 ([`ai-interactions/phase2.md`](ai-interactions/phase2.md), entry 8) | `aivis/phase2/dashboard.py`, `aivis/phase2/dashboard.js` (views, colours from a theme), `dashboard_course.html` and `.css`, `dashboard_home.html` and `.css` (dark version for matthiasnagl.dev, `--target homepage`), `aivis/phase2/dashboard_minutes.py` (the three models on the example minutes, needs the server) | `python -m aivis.phase2.dashboard` (reads `outputs/`, in a fresh clone the copy in `results/phase2/dashboard/`; `ffmpeg` for the sound) |

Shared Phase II probing and pipeline infrastructure under `aivis/phase2/`: `adapters.py`, `events.py`, `evidence.py`,
`attribution.py`, `masking.py`, `represent.py`, `span.py`, `specific.py`, `epochs.py`, `weights.py`, `lstm.py`,
`check.py`, `synthetic.py`, and `run_all.py` (alongside `common.py`, `dynamics.py`, and `animate.py`).

`python -m aivis.phase2.run_all --device cuda` runs most Phase II steps in order (`--test`: the same on a small
synthetic data tree, CPU only). `cue`, `train_band`, `shortcut`, `fix`, `thraudit`, `gallery`, the figure scripts and
Abhirup's scripts run on their own as listed. `scripts/phase2_runs.sh` is how we ran Phase II on the CP servers.

Not everything runs outside our setup: the tests that use our own NAVE seeds, epoch checkpoints or variants (Phase I
seeds, ablations and decoders, Phase II epochs, retraining and the five-seed runs) need those checkpoints, which are
not public. Everything that uses the three released models runs on any machine after the setup, a GPU is optional.

## Setup

Needs conda and git, works on Windows, macOS and Linux.

```bash
git clone https://github.com/TheFruitGuy/The_20_Hz_Club.git
cd The_20_Hz_Club
conda env create -f environment.yml
conda activate aivis
python scripts/aivis_setup.py all
```

The setup clones the task repo, Whale-VAD and NAVE-SED into `external/` (commits pinned in
`config/external.toml`), installs the packages, downloads the data from Zenodo (about 7 GB) and the
weights, and runs all three models on a short synthetic recording as a test. It can be run again and only
does what is missing. Useful options: `--data-dir PATH` to keep the data on another disk, `--torch cpu`
without a GPU. `python scripts/aivis_setup.py check` shows what is in place.

## Running

```bash
python -m aivis.predict nave --split validation        # also yolo, whalevad; --split evaluation
python -m aivis.evaluate outputs/nave/validation       # official leaderboard scorer
python -m aivis.tune outputs/nave/validation           # thresholds, in-sample and leave-one-site-out
python -m aivis.phase1.run_all                         # everything for Phase I, then notebooks/02_phase1.ipynb
python -m aivis.phase2.run_all --device cuda           # most of Phase II, the rest as listed in the code map
python -m aivis.phase2.run_all --test                  # the same on a small synthetic data tree, CPU only
```

Outputs go to `outputs/` and are not in git. Not in this repo either: our own NAVE checkpoints (seeds and
variants) and the audio of the listening check. The released NAVE checkpoint comes with the setup.

## Data

[Dev set](https://zenodo.org/records/18832958) and [eval set](https://zenodo.org/records/20485251) on
Zenodo, both CC BY 4.0. The YOLO baseline and the scorer come from the task repo, Whale-VAD and NAVE-SED
from their own repos.
