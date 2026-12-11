#!/usr/bin/env bash
# Usage: bash scripts/train_event_baselines.sh <device>
# Internal split: the original, tuned and player-informed forms of Seq2Event, NMSTPP and LEM, with the selection on the
# last fifth of the training games (runs/internal/<form>/<seed>/). Development split: the strongest event model
# (player-informed LEM), refit on the development training games with the recipe chosen on the internal split.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
device=$1
models=(--baselines configs/event_baselines.json --encoders configs/baseline_encoders/england.json)
for seed in 20260715 20260716 20260717; do
    for model in seq2event nmstpp lem; do
        for player in "" --player; do
            python -B src/train_event_baseline.py "${models[@]}" --model "$model" $player --leagues configs/leagues \
                --data data/blocks --scope configs/training/england_internal.json --league configs/leagues/England.json \
                --games internal --runs runs/internal --seed "$seed" --device "$device"
        done
    done
    out=runs/development/lem_player/$seed
    python -B src/train_event_baseline.py "${models[@]}" --model lem --player --leagues configs/leagues --data data/blocks \
        --scope configs/training/england_development.json --selection "runs/internal/lem_player/$seed" --form player \
        --out "$out" --seed "$seed" --device "$device"
    python -B src/forecast_event_baseline.py "${models[@]}" --model lem --player --league configs/leagues/England.json \
        --games development --blocks data/blocks/England/native --run "$out" --seed "$seed" --device "$device" --out "$out"
done
