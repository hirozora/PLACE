#!/usr/bin/env bash
# Fit the four additional actor controls for the baseline tables. The role prior and the GBDT are supplied by the pooled forecast models.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for name in recency logit_distance logit_transition logit_features; do
    out=runs/leagues/pooled/$name
    python -B src/fit_actor_baseline.py --baselines configs/actor_baselines.json --leagues configs/leagues --data data/blocks \
        --scope configs/training/pooled_development.json --model "$name" --out "$out"
    for league in England France Germany Italy Spain; do
        python -B src/forecast_actor_baseline.py --baselines configs/actor_baselines.json --model "$name" --run "$out" \
            --league "configs/leagues/$league.json" --games development --blocks "data/blocks/$league/actor" --out "$out/${league}_development"
    done
done
