#!/usr/bin/env bash
# Fit the full model and the five ablations on the English internal training matches.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
device=${1:?PyTorch device}
for variant in place group_only anchor_only no_actor_action_coupling no_time_coupling uncoupled_decoder; do
    name=place
    args=(--task configs/task.json --model configs/place.json)
    if [[ "$variant" != place ]]; then
        name=place_$variant
        args+=(--variant "configs/ablations/$variant.json")
    fi
    for seed in 20260715 20260716 20260717; do
        run=runs/internal/$name/$seed
        mkdir -p "$run"
        python -B src/train_place.py "${args[@]}" --leagues configs/leagues --data data/blocks \
            --scope configs/training/england_internal.json --seed "$seed" --device "$device" --out "$run" > "$run/train.log"
        python -B src/forecast_place.py "${args[@]}" --league configs/leagues/England.json --blocks data/blocks/England/queries \
            --games internal --run "$run" --outputs forecast full --seed "$seed" --device "$device" --out "$run"
    done
done
