# The 20 Hz Club

Group project for JKU 364.036 AI and Visualization, WS 2026.

## Team

| name | Phase I | Phase II |
|---|---|---|
| Matthias Nagl | AI-aided | Pair B |
| Klaus Lex | AI-aided | Pair B |
| Abhirup Mitra | human-only | Pair A |
| Gaurav Parajuli | human-only | Pair A |

The pairs switched roles for Phase II, and both pairs then used AI (see [Phase II](#phase-ii)).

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

After switching roles, both pairs used AI (Claude) to run the explanation tests faster: multi-seed retraining,
saliency maps and surrogate trees. The hypotheses were written down before each test, and the 344 copied
2014 → 2015 labels were traced by hand and confirmed with the organisers. More results in [`suppl.md`](suppl.md).

The Phase II explanation code behind the findings below (`aivis/phase2/`: ICE, neurons, saliency, band removal,
retraining, saliency on misses, surrogate tree, label audit; all except Pair A's drift fix and threshold rule) was
implemented and run by Matthias Nagl for both pairs' questions, so the commits are his. Every test is pre-registered in
[`ai-interactions/preregistration.md`](ai-interactions/preregistration.md) (W rows).

### Pair A (Abhirup Mitra, Gaurav Parajuli): what makes a model say whale (Q1), and what context it uses (Q2)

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

We tested how NAVE copes with the Z-call pitch drift. We shifted the dev audio down 0.5 Hz, about the size of the drift, and tried to recover it by also running the audio shifted up and taking the frame-wise maximum ("shift+max"). Five seeds, dev sites, thresholds tuned leave-one-site-out.

| dev audio | BMABZ recall | BMABZ F1 | macro B |
|---|---|---|---|
| as is | 0.58 | 0.51 | 0.50 |
| shifted down 0.5 Hz | 0.25 | 0.36 | 0.43 |
| shifted down 0.5 Hz, shift+max | 0.59 | 0.52 | 0.46 |

- Shift+max costs nothing without drift (macro B +0.003).
- The 0.59 is an upper bound, because the maximum contains the undrifted audio. With the shifts applied to the drifted audio instead (seed 666), recall goes 0.27 → 0.56 at −0.5 Hz and 0.09 → 0.55 at −0.75 Hz, a drift that is not in the shift set. In four more seeds (registered as W84) it helps less: 0.24 → 0.49 and 0.08 → 0.48 on average, and our expected recall of at least 0.50 held only in seed 42.
- The shift adds false alarms: its DC offset becomes a slow wobble that D and BP react to. Removing the file mean before shifting brings BP F1 back to its undrifted value (seed 666).
- A label-free threshold rule, which sets a site's threshold so that its detections per hour match the other sites, raises BMABZ F1 from 0.519 to 0.594 and macro B from 0.501 to 0.526 (+0.025, all five seeds), mostly at kerguelen2014. It only works for BMABZ: applied to all three classes, macro B falls to 0.454 (worse in all five seeds), mainly because BP F1 drops from 0.518 to 0.327 (D from 0.435 to 0.410). The rule assumes a similar call rate at every site. That holds for BMABZ (labels per hour differ by 1.7 times between the three sites) but not for BP (12 times). It is tested on three site-years, two of them at the same place, so it is exploratory.

### Pair B (Matthias Nagl, Klaus Lex): why the models miss calls (Q3)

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
                    deck.py for the slide figures) and Pair A's drift fix and threshold rule (drift_*.py, shift_max_dev.py,
                    label_free_threshold_rule.py, run as scripts)
results/phase2/     Phase II tables (csvs/) and the figures of suppl.md (suppl/)
suppl.md            further Phase II results that did not fit into the talk
ai-interactions/    record of the AI-aided pair's GenAI use, preregistration.md (every test, written before the run)
config/ scripts/    pinned versions, the setup script and the Phase II server runs (scripts/phase2_runs.sh)
```

Midpoint files: [`ai_reflection_midpoint.md`](ai_reflection_midpoint.md),
[`ai-interactions/`](ai-interactions/), [`team-info.json`](team-info.json), [`workload.json`](workload.json).
Progress-update video: [Google Drive](https://drive.google.com/file/d/1PwkOyK-NHCzf-FPXbLSSO_JqnWnKydOG/view?usp=sharing).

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
```

Outputs go to `outputs/` and are not in git. Not in this repo either: our own NAVE checkpoints (seeds and
variants) and the audio of the listening check. The released NAVE checkpoint comes with the setup.

## Data

[Dev set](https://zenodo.org/records/18832958) and [eval set](https://zenodo.org/records/20485251) on
Zenodo, both CC BY 4.0. The YOLO baseline and the scorer come from the task repo, Whale-VAD and NAVE-SED
from their own repos.
