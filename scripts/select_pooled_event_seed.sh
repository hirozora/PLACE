#!/usr/bin/env bash
# Reproduce the internal pooled recipe and LEM warm-start selections used by the league-stage native refits.
set -euo pipefail
cd "$(dirname "$0")/.."
seed=${1:?seed}
device=${2:?device}
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
for family in seq2event nmstpp lem; do
    for form in plain player; do
        flags=()
        if [[ "$form" == player ]]; then flags=(--player); fi
        python -B src/train_event_baseline.py --baselines configs/event_baselines.json --encoders configs/baseline_encoders/england.json \
            --model "$family" "${flags[@]}" --leagues configs/leagues --data data/blocks --scope configs/training/pooled_internal.json \
            --league configs/leagues/England.json --games internal --runs runs/internal --suffix _pooled --seed "$seed" --device "$device"
    done
done
