#!/usr/bin/env bash
# Reproduce the five development forecast comparisons from the fitted pooled models.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
device=${1:?PyTorch device}
root=runs/leagues/pooled
for league in England France Germany Italy Spain; do
    cfg=configs/leagues/$league.json
    blocks=data/blocks/$league
    split=${league}_development
    for seed in 20260715 20260716 20260717; do
        run=$root/place/$seed
        python -B src/forecast_place.py --task configs/task.json --model configs/place.json \
            --league "$cfg" --blocks "$blocks/queries" --games development --run "$run" \
            --outputs forecast --seed "$seed" --device "$device" --out "$run/$split"
        run=$root/lem_player/$seed
        python -B src/forecast_event_baseline.py --baselines configs/event_baselines.json \
            --encoders configs/baseline_encoders/england.json --model lem --player \
            --league "$cfg" --blocks "$blocks/native" --games development --run "$run" \
            --seed "$seed" --device "$device" --out "$run/$split"
        for model in feature_gbdt feature_gbdt_given_action; do
            run=$root/$model/$seed
            python -B src/forecast_actor_baseline.py --baselines configs/actor_baselines.json \
                --model "$model" --league "$cfg" --blocks "$blocks/actor" --games development \
                --run "$run" --out "$run/$split"
        done
    done
    python -B src/forecast_actor_baseline.py --baselines configs/actor_baselines.json \
        --model role_prior --league "$cfg" --blocks "$blocks/actor" --games development \
        --run "$root/role_prior" --out "$root/role_prior/$split"
    python -B src/report.py --report configs/reports/leagues_development.json --league "$cfg" \
        --runs "$root" --blocks "$blocks" --place place --event lem_player \
        --decomposition-out "work/diagnostics/league_coupling/development/$league.json" \
        --out "results/five_leagues/development/$league"
done
python -B src/paper_league_table.py --split development --folder results/five_leagues/development
python -B src/experiment_tables.py forecast --split development --results results
