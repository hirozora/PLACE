#!/usr/bin/env bash
# Refit the three action-conditioned boosters and produce the five league forecast and baseline reports.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=runs/leagues/pooled
model=feature_gbdt_given_action

wait_for_children() {
    local child failed=0
    for child in "$@"; do wait "$child" || failed=1; done
    return "$failed"
}

forecast_leagues() {
    local run=$1 league
    shift
    for league in "$@"; do
        echo "$(date -Is) forecasting $run $league"
        python -B src/forecast_actor_baseline.py --baselines configs/actor_baselines.json \
            --league "configs/leagues/$league.json" --games development --blocks "data/blocks/$league/actor" \
            --run "$run" --model "$model" --out "$run/${league}_development"
    done
}

fit_seed() {
    local seed=$1 run=$root/$model/$1 first second
    echo "$(date -Is) fitting $model $seed"
    python -B src/fit_actor_baseline.py --baselines configs/actor_baselines.json --leagues configs/leagues \
        --data data/blocks --scope configs/training/pooled_development.json --model "$model" --seed "$seed" --out "$run"
    forecast_leagues "$run" England Germany Spain & first=$!
    forecast_leagues "$run" France Italy & second=$!
    wait_for_children "$first" "$second"
}

seeds=()
for seed in 20260715 20260716 20260717; do
    out=$root/$model/$seed
    mkdir -p "$out"
    fit_seed "$seed" > "$out/train.log" 2>&1 & seeds+=("$!")
done
wait_for_children "${seeds[@]}"

for league in England France Germany Italy Spain; do
    python -B src/report.py --report configs/reports/leagues_development.json --league "configs/leagues/$league.json" \
        --runs "$root" --blocks "data/blocks/$league" --place place --event lem_player \
        --decomposition-out "work/diagnostics/league_coupling/development/$league.json" \
        --out "results/five_leagues/development/$league"
done
python -B src/paper_league_table.py --split development --folder results/five_leagues/development
bash scripts/report_paper_development.sh baseline_inventory
