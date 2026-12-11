#!/usr/bin/env bash
# One native encoder with the full PLACE head, one pooled fit and five development forecasts.
set -euo pipefail
cd "$(dirname "$0")/.."
family=${1:?family}
seed=${2:?seed}
device=${3:?device}
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=runs/leagues/pooled/${family}_place/$seed
mkdir -p "$out"
args=(--family "$family" --model configs/place.json --seed "$seed" --device "$device" --task configs/task.json --data data/blocks
      --encoders configs/baseline_encoders/england.json --baselines configs/event_baselines.json)
warm=()
if [[ "$family" == lem ]]; then warm=(--warm-selection "runs/internal/lem_tuned_pooled/$seed/warm_selection.json"); fi
python -Bu src/encoder_place.py train "${args[@]}" --scope configs/training/pooled_development.json --leagues configs/leagues \
    "${warm[@]}" --out "$out" > "$out/train.log"
for league in England France Germany Italy Spain; do
    python -B src/encoder_place.py forecast "${args[@]}" --run "$out" --league "configs/leagues/$league.json" --out "$out/${league}_development"
done
