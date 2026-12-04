#!/usr/bin/env bash
# Phase II runs on sxrk11: one tmux session per job, GPUs 0 to 2. Needs the frozen event set
# (python -m aivis.phase2.events build, then freeze) and the epoch runs in checkpoints/nave_epochs.
# Start from the repo folder with the aivis environment active:
#     bash scripts/phase2_runs.sh                  # every job
#     bash scripts/phase2_runs.sh p2main ep42      # only these jobs
# Logs go to outputs/phase2/logs/<session>.log; every job resumes where it stopped if started again.
#   p2main  GPU 0  evidence maps, listening span, model-specific tests, training neighbours
#   ep0_1   GPU 1  NAVE epochs through the dev sites: seeds 0 and 1
#   ep42    GPU 1  seed 42
#   ep666   GPU 2  seed 666
#   ep1337  GPU 2  seed 1337
#   probes  GPU 2  probe clips for every epoch (base and AUG runs), then the layer analysis, then the training pitch
#   w24     CPU    shared misses against the SNR probe curves (W24, a few seconds)
#   w25     GPU 1  readout gap (W25), then the training embeddings and neighbours of the dev labels (W27)
#   w26     GPU 2  pure tones and time-reversed calls (W26)
#   w28     CPU    weight norms of every NAVE checkpoint and epoch (W28)
#   w29     CPU    Whale-VAD's BiLSTM: weights, memory of its units, readout (W29, W30)
#   w31     CPU    Whale-VAD unit ablation (W31), misses and false alarms without context (W32)
#   w33     GPU 1  call neighbours next to a faint call (W33), then the context level (W34)
#   w35     GPU 1  the context level with frozen normalisation (W35), then fin whale pulse trains (W36)
#   w38     GPU 1  a loud stretch at a distance, with shorter tiles (W38, W39 a)
#   w39     GPU 2  the context level of the dev labels (W37, CPU), then the frame models with shorter tiles on the dev audio (W39 b)
#   w40     GPU 0  training paths, call types across layers, unit atlas, false-alarm atlas (W40 to W43), slides 8 to 12
#   w44     CPU    hits, false alarms and random stretches averaged per class (W44), slide 8_fa_average
#   w45     GPU 0  animations: context level, loud stretch moving in, pitch sweep (illustrations, no new test)
#   w46     GPU 0  neurons in real recordings (W46) and what outputs and neurons want to hear (W47), slides 16 17
#   w47     GPU 0  only the feature visualisation (W47) and its slides, when w46 stopped after the cells
#   w48     GPU 0  lecture techniques W48 to W52 (saliency, TCAV, tree, neighbours, depth), slides 18 to 22, depth video
#   w53     GPU 0  YOLO in the lecture techniques (W53, W54), the fixed TCAV (W49), slides 17 to 23, depth video
#   w55     GPU 0  saliency on missed D-calls, agreement between the models, front-end Grad-CAM (W55), slides 24 25
#   hero    GPU 0  input-output example of the talk: all three models on one 60 s recording, slide 0_hero
#   w56     GPU 0  SpRAy strategies, snippet mosaic, units with their top snippets (W56, W57)
#   w58     GPU 0  the 26 Hz cue: drift, training data, seeds and epochs, cost, reach (W58 to W62)
#   w63     GPU 0  the cue hidden at test time on the dev sites (W63)
#   w64     GPU AIVIS_GPU (default 0)  the call's own energy, Z-tone channels off, the F2 D puzzle (W64 to W66)
#   band    GPU AIVIS_GPU  NAVE retrained without the cue, five seeds in five sessions band0 to band1337 (W67)
#   w67     GPU AIVIS_GPU  evaluation of the retrained seeds against the base seeds (W67), after band
#   w68     GPU AIVIS_GPU  the F2 puzzle by band: below 15 Hz, leave one band out (W68)
#   w69     GPU AIVIS_GPU  sub-2 Hz energy on the dev sites: hits or false alarms (W69), DC offset per site
#   w70     GPU AIVIS_GPU  everything below 2 Hz, or only the mean, removed before prediction (W70)
#   w71     GPU AIVIS_GPU  mean removal in the four other NAVE seeds (W71)
#   w72     GPU AIVIS_GPU  the F2 puzzle by band for Whale-VAD and YOLO (W72)
#   w73     GPU AIVIS_GPU  the DC offset set to 130, 550 and 1500 counts (W73)
#   audit   CPU            LOSO against per-site best thresholds for every saved Phase I dev run
#   w78     GPU AIVIS_GPU  does a flattened band alone raise the D output of the W67 seeds (W78)
#   trans   GPU AIVIS_GPUS NAVE retrained with the band transplanted, five sessions trans0 to trans1337 (W79);
#                          AIVIS_GPUS="a b c d e" puts one seed on each GPU, otherwise all on AIVIS_GPU
#   w79     GPU AIVIS_GPU  evaluation of the transplant seeds against the base seeds (W79), after trans
#   w80     CPU            per site D F1 and what the extra D false alarms are, from the saved dev probabilities (W80, W81)
#   w82     CPU            chorus and D labels per minute, dev and the 8 training sites (W82)
#   w83     CPU            D labels reaching into the 24 to 28 Hz band against the rest, base and retrained seeds (W83)
#   fine    CPU            scoring of the five-output NAVE against AUG, centre stitching, base and caps (F1 to F4)
#   drift   GPU AIVIS_GPUS Pair A's Z-call drift fix (shift+max) in four more NAVE seeds, sessions drift0 to
#                          drift1337 (W84, aivis/phase2/drift); AIVIS_GPUS="a b c d" puts one seed on each GPU
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
# the python of the aivis environment, also when the shell that starts this has another one active
if [ -n "${AIVIS_PYTHON:-}" ]; then
    PY=$AIVIS_PYTHON
elif [ "${CONDA_DEFAULT_ENV:-}" = "aivis" ] && [ -x "${CONDA_PREFIX:-}/bin/python" ]; then
    PY=$CONDA_PREFIX/bin/python
else
    PY=$HOME/.conda/envs/aivis/bin/python
fi
if ! "$PY" -c "import torch, ultralytics, aivis" 2>/dev/null; then
    echo "$PY cannot import torch, ultralytics and aivis: run 'source ~/.bashrc && conda activate aivis' first"
    echo "or set AIVIS_PYTHON to the python of the aivis environment"
    exit 1
fi
echo "python: $PY"
LOGS=$REPO/outputs/phase2/logs
mkdir -p "$LOGS"
E=checkpoints/nave_epochs
S0=$E/nave_s0_pcen1_fdy1_k153_20260630_100419
S1=$E/nave_s1_pcen1_fdy1_k153_20260630_100503
S42=$E/nave_s42_pcen1_fdy1_k153_20260701_140703
S666=$E/nave_s666_pcen1_fdy1_k153_20260629_144701
S1337=$E/nave_s1337_pcen1_fdy1_k153_20260701_140755
WANT=" $* "

launch() {
    local name=$1 gpu=$2
    shift 2
    if [ "$WANT" != "  " ] && [[ "$WANT" != *" $name "* ]]; then
        return
    fi
    if [ -n "$gpu" ] && ! [[ "$gpu" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "$name not started: GPU $gpu is not a GPU number"
        return
    fi
    if tmux has-session -t "$name" 2>/dev/null; then
        echo "$name is already running"
        return
    fi
    tmux new-session -d -s "$name" "cd $REPO && export CUDA_VISIBLE_DEVICES=$gpu && ( $* ) 2>&1 | tee -a $LOGS/$name.log"
    echo "$name started on GPU $gpu"
}

if [ -f results/phase2/event_set.csv ]; then
    launch p2main 0 "$PY -m aivis.phase2.run_all --device cuda --steps evidence span specific neighbours"
else
    echo "p2main not started: no frozen event set (python -m aivis.phase2.events build, then freeze)"
fi
LABELS="$PY -m aivis.phase2.epochs labels --epochs all --device cuda --runs"
launch ep0_1 1 "$LABELS $S0 $S1"
launch ep42 1 "$LABELS $S42"
launch ep666 2 "$LABELS $S666"
launch ep1337 2 "$LABELS $S1337"
launch probes 2 "$PY -m aivis.phase2.epochs probes --device cuda && $PY -m aivis.phase2.represent all --device cuda && $PY -m aivis.phase2.pitch"
launch w24 "" "$PY -m aivis.phase2.faint && $PY -m aivis.phase2.figures --only 13a"
R="$PY -m aivis.phase2.readout"
NB="$PY -m aivis.phase2.neighbours"
launch w25 1 "$R items && $R extract --device cuda && $R report && $PY -m aivis.phase2.figures --only 13b && $NB items && $NB extract --device cuda && $R knn && $R sheet && $PY -m aivis.phase2.figures --only 13d"
launch w26 2 "$PY -m aivis.phase2.stimuli all --device cuda && $PY -m aivis.phase2.figures --only 13c"
launch w28 "" "$PY -m aivis.phase2.weights && $PY -m aivis.phase2.figures --only 14a"
launch w29 "" "$PY -m aivis.phase2.lstm all && $PY -m aivis.phase2.figures --only 14b"
launch w31 "" "$PY -m aivis.phase2.lstm ablate && $PY -m aivis.phase2.context misses"
CX="$PY -m aivis.phase2.context"
launch w33 1 "$CX make && $CX run --device cuda && $CX report && $CX level --device cuda && $PY -m aivis.phase2.figures --only 14c"
NM="$PY -m aivis.phase2.norm"
launch w35 1 "$NM trains && $NM freeze --device cuda && $NM depth --device cuda && $NM example --device cuda && $NM make && $NM run --device cuda && $NM report && $PY -m aivis.phase2.figures --only 15a 15b 15c"
LV="$PY -m aivis.phase2.level"
launch w38 1 "$LV distance --device cuda && $PY -m aivis.phase2.figures --only 16b"
launch w39 2 "$LV dev && $LV tiles --device cuda && $LV report && $PY -m aivis.phase2.figures --only 16a 16c"
AT="$PY -m aivis.phase2.atlas"
launch w40 0 "$AT paths && $AT heat && $AT units && $AT fa --device cuda && $PY -m aivis.phase2.slides --only 8 9 10 11 12"
launch w44 "" "$AT avg && $PY -m aivis.phase2.slides --only 13"
launch w45 0 "$PY -m aivis.phase2.animate compute --device cuda && $PY -m aivis.phase2.animate render"
launch w46 0 "$PY -m aivis.phase2.neurons all --device cuda && $PY -m aivis.phase2.slides --only 16 17 && $PY -m aivis.phase2.animate render --only neurons"
launch w47 0 "$PY -m aivis.phase2.neurons dream --device cuda && $PY -m aivis.phase2.slides --only 16 17 && $PY -m aivis.phase2.animate render --only neurons"
launch w48 0 "$PY -m aivis.phase2.lecture saliency tcav neighbours depth --device cuda && $PY -m aivis.phase2.slides --only 18 19 21 22 && $PY -m aivis.phase2.animate render --only depth"
launch w53 0 "$PY -m aivis.phase2.lecture tcav yolo_saliency yolo_dream --device cuda && $PY -m aivis.phase2.slides --only 17 18 19 21 22 23 && $PY -m aivis.phase2.animate render --only depth"
launch w55 0 "$PY -m aivis.phase2.lecture misses --device cuda && $PY -m aivis.phase2.slides --only 24 25"
launch hero 0 "$PY -m aivis.phase2.lecture hero --device cuda && $PY -m aivis.phase2.slides --only 26"
launch w56 0 "$PY -m aivis.phase2.gallery spray mosaic units --device cuda && $PY -m aivis.phase2.gallery figures video"
launch w58 0 "$PY -m aivis.phase2.shortcut drift origin epochs cost reach --device cuda && $PY -m aivis.phase2.shortcut figures"
launch w63 0 "$PY -m aivis.phase2.fix run report figures --conditions original flat_24_28 flat_100_104 --device cuda"
G=${AIVIS_GPU:-0}
launch w64 "$G" "$PY -m aivis.phase2.cue tail ablate puzzle --device cuda && $PY -m aivis.phase2.cue figures"
for s in 0 1 42 666 1337; do
    if [[ "$WANT" == *" band "* ]]; then
        KEEP=$WANT; WANT=" band$s "
        launch "band$s" "$G" "$PY -m aivis.phase2.train_band --seed $s --workers 6"
        WANT=$KEEP
    else
        launch "band$s" "$G" "$PY -m aivis.phase2.train_band --seed $s --workers 6"
    fi
done
launch w67 "$G" "$PY -m aivis.phase2.cue retrained --device cuda && $PY -m aivis.phase2.cue figures"
launch w68 "$G" "$PY -m aivis.phase2.cue puzzle2 --device cuda && $PY -m aivis.phase2.cue figures"
launch w69 "$G" "$PY -m aivis.phase2.fix dc run report figures --conditions original osc_0p6 shift_0_2 --device cuda"
launch w70 "$G" "$PY -m aivis.phase2.fix run report figures --conditions original hp_2 demean --device cuda"
launch w71 "$G" "$PY -m aivis.phase2.fix run report figures --conditions original demean --models nave_s0 nave_s1 nave_s42 nave_s1337 --device cuda"
launch w72 "$G" "$PY -m aivis.phase2.cue puzzle2 --models whalevad yolo --device cuda && $PY -m aivis.phase2.cue figures"
launch w73 "$G" "$PY -m aivis.phase2.fix run report figures --conditions dc_130 dc_550 dc_1500 --device cuda"
launch audit "" "$PY -m aivis.phase2.thraudit local run --workers 8"
launch w78 "$G" "$PY -m aivis.phase2.cue artefact --device cuda && $PY -m aivis.phase2.cue figures"
TG=(${AIVIS_GPUS:-$G $G $G $G $G})
for g in "${TG[@]}"; do
    if ! [[ "$g" =~ ^[0-9]+$ ]]; then
        echo "AIVIS_GPUS and AIVIS_GPU must be GPU numbers, got: ${AIVIS_GPUS:-$G}"
        exit 1
    fi
done
i=0
for s in 0 1 42 666 1337; do
    tg=${TG[$i]:-$G}
    i=$((i + 1))
    if [[ "$WANT" == *" trans "* ]]; then
        KEEP=$WANT; WANT=" trans$s "
        launch "trans$s" "$tg" "$PY -m aivis.phase2.train_band --seed $s --mode transplant --workers 6"
        WANT=$KEEP
    else
        launch "trans$s" "$tg" "$PY -m aivis.phase2.train_band --seed $s --mode transplant --workers 6"
    fi
done
launch w79 "$G" "$PY -m aivis.phase2.cue retrained --variant trans --device cuda && $PY -m aivis.phase2.cue artefact --rungs trans --device cuda && $PY -m aivis.phase2.cue figures"
launch w80 "" "$PY -m aivis.phase2.cue sites"
launch w82 "" "$PY -m aivis.phase2.cue cooccur --train"
launch w83 "" "$PY -m aivis.phase2.cue lowtail"
launch fine "" "$PY -m aivis.phase1.decode run --models AUG FINE --pipelines centre --decoders base caps --tag fine --workers 10"
DG=(${AIVIS_GPUS:-$G $G $G $G})
DR="PYTHONPATH=$REPO $PY aivis/phase2/drift"
i=0
for s in 0 1 42 1337; do
    dg=${DG[$i]:-$G}
    i=$((i + 1))
    cmd="$DR/drift_recovery.py --seeds $s --device cuda --workers 6 && $DR/drift_dc_offset_chained_shift.py --seed $s --pre mean --device cuda --workers 6"
    if [[ "$WANT" == *" drift "* ]]; then
        KEEP=$WANT; WANT=" drift$s "
        launch "drift$s" "$dg" "$cmd"
        WANT=$KEEP
    else
        launch "drift$s" "$dg" "$cmd"
    fi
done
tmux ls 2>/dev/null || true
