#!/usr/bin/env bash
# Usage: bash scripts/fit_actor_baselines.sh
# Internal split: role prior, recency, the three logit models and the two gradient-boosted models. Development split:
# role prior and the two gradient-boosted models. Each model is fitted on the England training games of the split and
# scores the evaluation games (runs/<split>/<model>[/<seed>]/).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run() {
    local split=$1 model=$2 out=$3
    shift 3
    python -B src/fit_actor_baseline.py --baselines configs/actor_baselines.json --leagues configs/leagues --data data/blocks \
        --scope "configs/training/england_$split.json" --model "$model" --out "$out" "$@"
    python -B src/forecast_actor_baseline.py --baselines configs/actor_baselines.json --league configs/leagues/England.json \
        --games "$split" --blocks data/blocks/England/actor --run "$out" --model "$model" --out "$out"
}
for model in role_prior recency logit_distance logit_transition logit_features; do
    run internal "$model" "runs/internal/$model"
done
run development role_prior runs/development/role_prior
for split in internal development; do
    for seed in 20260715 20260716 20260717; do
        for model in feature_gbdt feature_gbdt_given_action; do
            run "$split" "$model" "runs/$split/$model/$seed" --seed "$seed"
        done
    done
done
