#!/usr/bin/env bash
# Usage: bash scripts/train_place.sh <internal|development> <device> [settings]
# Trains PLACE with the three seeds on the England training games of the split and writes runs/<split>/<name>/<seed>/
# (model.pt, audit.json, train.log, forecast.npz and full.npz for the evaluation games). With settings (a model check
# in configs/model_checks/ or an ablation in configs/ablations/), the run is named place_<settings file name>.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
split=$1
device=$2
name=place
variant=()
if [ $# -eq 3 ]; then
    name=place_$(basename "$3" .json)
    variant=(--variant "$3")
fi
model=(--task configs/task.json --model configs/place.json "${variant[@]}")
for seed in 20260715 20260716 20260717; do
    out=runs/$split/$name/$seed
    mkdir -p "$out"
    python -B src/train_place.py "${model[@]}" --leagues configs/leagues --data data/blocks \
        --scope "configs/training/england_$split.json" --seed "$seed" --device "$device" --out "$out" > "$out/train.log"
    python -B src/forecast_place.py "${model[@]}" --league configs/leagues/England.json --blocks data/blocks/England/queries \
        --games "$split" --run "$out" --outputs forecast full --seed "$seed" --device "$device" --out "$out"
done
