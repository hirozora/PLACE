#!/usr/bin/env bash
# Fit the specified event baseline for the player-information and encoder comparisons on the pooled training scope and forecast development only.
set -euo pipefail
cd "$(dirname "$0")/.."
family=${1:?family}
form=${2:?original, tuned or player}
seed=${3:?seed}
device=${4:?device}
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
args=(--baselines configs/event_baselines.json --encoders configs/baseline_encoders/england.json --model "$family" --seed "$seed" --device "$device")
case "$form" in
    original) name=$family ;;
    tuned) name=${family}_tuned ;;
    player) name=${family}_player; args+=(--player) ;;
    *) exit 2 ;;
esac
out=runs/leagues/pooled/$name/$seed
mkdir -p "$out"
python -Bu src/train_event_baseline.py "${args[@]}" --leagues configs/leagues --data data/blocks --scope configs/training/pooled_development.json \
    --form "$form" --selection "runs/internal/${name}_pooled/$seed" --out "$out" > "$out/train.log"
for league in England France Germany Italy Spain; do
    python -B src/forecast_event_baseline.py "${args[@]}" --run "$out" --league "configs/leagues/$league.json" --games development \
        --blocks "data/blocks/$league/native" --out "$out/${league}_development"
done
