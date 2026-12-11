#!/usr/bin/env bash
# Fit the pooled two-layer PLACE, event and actor models used for five-league forecasts.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
device=${1:?PyTorch device}
root=runs/leagues/pooled
scope=configs/training/pooled_development.json
for seed in 20260715 20260716 20260717; do
    run=$root/place/$seed
    mkdir -p "$run"
    python -B src/train_place.py --task configs/task.json --model configs/place.json --leagues configs/leagues \
        --data data/blocks --scope "$scope" --seed "$seed" --device "$device" --out "$run" > "$run/train.log"
    run=$root/lem_player/$seed
    mkdir -p "$run"
    python -B src/train_event_baseline.py --baselines configs/event_baselines.json --encoders configs/baseline_encoders/england.json \
        --model lem --player --leagues configs/leagues --data data/blocks --scope "$scope" --selection "runs/internal/lem_player_pooled/$seed" \
        --form player --out "$run" --seed "$seed" --device "$device"
    for model in feature_gbdt feature_gbdt_given_action; do
        run=$root/$model/$seed
        mkdir -p "$run"
        python -B src/fit_actor_baseline.py --baselines configs/actor_baselines.json --leagues configs/leagues --data data/blocks \
            --scope "$scope" --model "$model" --seed "$seed" --out "$run"
    done
done
python -B src/fit_actor_baseline.py --baselines configs/actor_baselines.json --leagues configs/leagues --data data/blocks \
    --scope "$scope" --model role_prior --out "$root/role_prior"
