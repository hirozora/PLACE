#!/usr/bin/env bash
# Usage: bash scripts/crossfit.sh <device>
# Cross-fitting on the Premier League games 88-322 (configs/crossfit/England_folds.json): PLACE and the reference model
# (position group only) are trained on four folds and score the fifth, with the three seeds
# (runs/crossfit/<model>/<fold>/<seed>/: forecast.npz and cells.npz of the scored games).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
device=$1
folds=configs/crossfit/England_folds.json
for model in place place_group_only; do
    variant=()
    [ "$model" = place_group_only ] && variant=(--variant configs/ablations/group_only.json)
    for fold in 0 1 2 3 4; do
        for seed in 20260715 20260716 20260717; do
            out=runs/crossfit/$model/$fold/$seed
            mkdir -p "$out"
            python -B src/train_place.py --task configs/task.json --model configs/place.json "${variant[@]}" \
                --leagues configs/leagues --data data/blocks --folds "$folds" --fold "$fold" --seed "$seed" \
                --device "$device" --out "$out" > "$out/train.log"
            python -B src/forecast_place.py --task configs/task.json --model configs/place.json "${variant[@]}" \
                --league configs/leagues/England.json --blocks data/blocks/England/queries --folds "$folds" --fold "$fold" \
                --run "$out" --outputs forecast cells --seed "$seed" --device "$device" --out "$out"
        done
    done
done
