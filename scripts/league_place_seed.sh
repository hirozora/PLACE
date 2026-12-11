#!/usr/bin/env bash
# Fit one pooled two-layer PLACE seed and forecast the five development splits.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:?device}
seed=${2:?seed}
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=runs/leagues/pooled/place/$seed
mkdir -p "$out"
model=(--task configs/task.json --model configs/place.json)
python -B src/train_place.py "${model[@]}" --leagues configs/leagues --data data/blocks \
    --scope configs/training/pooled_development.json --seed "$seed" --device "$device" --out "$out" > "$out/train.log"
for league in England France Germany Italy Spain; do
    python -B src/forecast_place.py "${model[@]}" --league "configs/leagues/$league.json" \
        --blocks "data/blocks/$league/queries" --games development --run "$out" --outputs forecast \
        --seed "$seed" --device "$device" --out "$out/${league}_development"
done
