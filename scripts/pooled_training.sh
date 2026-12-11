#!/usr/bin/env bash
# Usage: bash scripts/pooled_training.sh <device>
# PLACE trained on the pooled internal scope of the five leagues (configs/training/pooled_internal.json) and scored on
# the England internal games (runs/internal/place_pooled/<seed>/). When pooled training is retained
# (work/design/results/pooled_training/pooled/), three layers are trained on the same scope (runs/internal/place_three_layers_pooled/)
# and the nine event forms (runs/internal/<form>_pooled/).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
device=$1
place() {
    local name=$1
    shift
    for seed in 20260715 20260716 20260717; do
        out=runs/internal/$name/$seed
        mkdir -p "$out"
        python -B src/train_place.py --task configs/task.json --model configs/place.json "$@" --leagues configs/leagues \
            --data data/blocks --scope configs/training/pooled_internal.json --seed "$seed" --device "$device" --out "$out" \
            > "$out/train.log"
        python -B src/forecast_place.py --task configs/task.json --model configs/place.json "$@" \
            --league configs/leagues/England.json --blocks data/blocks/England/queries --games internal --run "$out" \
            --outputs forecast full --seed "$seed" --device "$device" --out "$out"
    done
}
report() {
    python -B src/report.py --report "configs/reports/$1.json" --league configs/leagues/England.json --runs runs \
        --blocks data/blocks/England --out "work/design/results/pooled_training/$2"
}
place place_pooled
report pooled_training pooled
retained=$(python -c "import json; print(json.load(open('work/design/results/pooled_training/pooled/summary.json'))['retained']['place_pooled'])")
if [ "$retained" = True ]; then
    place place_three_layers_pooled --variant configs/model_checks/three_layers.json
    report pooled_training_three_layers three_layers
    for seed in 20260715 20260716 20260717; do
        for model in seq2event nmstpp lem; do
            for player in "" --player; do
                python -B src/train_event_baseline.py --baselines configs/event_baselines.json \
                    --encoders configs/baseline_encoders/england.json --model "$model" $player --leagues configs/leagues \
                    --data data/blocks --scope configs/training/pooled_internal.json --league configs/leagues/England.json \
                    --games internal --runs runs/internal --suffix _pooled --seed "$seed" --device "$device"
            done
        done
    done
    report event_selection_pooled event_selection
fi
