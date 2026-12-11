#!/usr/bin/env bash
# Usage: bash scripts/league_stage.sh <device> <development|sealed>
# One pooled two-layer PLACE and the fixed event and actor comparators.
# Run development from scratch, or score saved models on sealed data only after authorization.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
device=$1
split=$2
leagues=(England France Germany Italy Spain)
case "$split" in development|sealed) ;; *) echo "Expected development or sealed" >&2; exit 2;; esac
place=place
event=lem_player
family=lem
form=player
player=(--player)
scope=pooled
cfg=configs/training/pooled_development.json
root=runs/leagues/pooled
members=("${leagues[@]}")
blocks() { if [ "$split" = sealed ]; then echo "data/blocks/${1}_sealed"; else echo "data/blocks/$1"; fi; }
league_cfg() { if [ "$split" = sealed ]; then echo "configs/leagues/${1}_season.json"; else echo "configs/leagues/$1.json"; fi; }
forecast_league_actor() {
    local model=$1 league=$2 seed=$3
    python -B src/forecast_actor_baseline.py --baselines configs/actor_baselines.json --league "$(league_cfg "$league")" \
        --games "$split" --blocks "$(blocks "$league")/actor" --run "$root/$model/$seed" --model "$model" \
        --out "$root/$model/$seed/${league}_$split"
}
if [ "$split" = sealed ]; then
    python -B src/sealed_inputs.py start
fi
for seed in 20260715 20260716 20260717; do
    conditional_pids=()
    out=$root/$place/$seed
    if [ "$split" = development ]; then
        mkdir -p "$out"
        python -B src/train_place.py --task configs/task.json --model configs/place.json --leagues configs/leagues \
            --data data/blocks --scope "$cfg" --seed "$seed" --device "$device" --out "$out" > "$out/train.log"
        selection=runs/internal/${event}_pooled/$seed
        mkdir -p "$root/$event/$seed"
        python -B src/train_event_baseline.py --baselines configs/event_baselines.json --encoders configs/baseline_encoders/england.json \
            --model "$family" "${player[@]}" --leagues configs/leagues --data data/blocks --scope "$cfg" \
            --selection "$selection" --form "$form" --out "$root/$event/$seed" --seed "$seed" --device "$device"
        for model in feature_gbdt feature_gbdt_given_action; do
            mkdir -p "$root/$model/$seed"
            python -B src/fit_actor_baseline.py --baselines configs/actor_baselines.json --leagues configs/leagues --data data/blocks \
                --scope "$cfg" --model "$model" --seed "$seed" --out "$root/$model/$seed"
        done
    fi
    for L in "${members[@]}"; do
        echo "$(date -Is) forecasting $split $L seed $seed"
        python -B src/forecast_place.py --task configs/task.json --model configs/place.json --league "$(league_cfg "$L")" \
            --blocks "$(blocks "$L")/queries" --games "$split" --run "$out" --outputs forecast --seed "$seed" --device "$device" \
            --out "$out/${L}_$split"
        python -B src/forecast_event_baseline.py --baselines configs/event_baselines.json --encoders configs/baseline_encoders/england.json \
            --model "$family" "${player[@]}" --league "$(league_cfg "$L")" --games "$split" --blocks "$(blocks "$L")/native" \
            --run "$root/$event/$seed" --seed "$seed" --device "$device" --out "$root/$event/$seed/${L}_$split"
        for model in feature_gbdt feature_gbdt_given_action; do
            if [[ "$split" == sealed && "$model" == feature_gbdt_given_action ]]; then
                # Distinct league outputs use the same native six-thread LightGBM exporter.
                forecast_league_actor "$model" "$L" "$seed" &
                conditional_pids+=("$!")
            else
                forecast_league_actor "$model" "$L" "$seed"
            fi
        done
    done
    for pid in "${conditional_pids[@]}"; do wait "$pid"; done
done
if [ "$split" = development ]; then
    python -B src/fit_actor_baseline.py --baselines configs/actor_baselines.json --leagues configs/leagues --data data/blocks \
        --scope "$cfg" --model role_prior --out "$root/role_prior"
fi
for L in "${members[@]}"; do
    python -B src/forecast_actor_baseline.py --baselines configs/actor_baselines.json --league "$(league_cfg "$L")" \
        --games "$split" --blocks "$(blocks "$L")/actor" --run "$root/role_prior" --model role_prior --out "$root/role_prior/${L}_$split"
done
for L in "${members[@]}"; do
    echo "$(date -Is) scoring $split $L"
    python -B src/report.py --report "configs/reports/leagues_$split.json" --league "$(league_cfg "$L")" --runs "$root" \
        --blocks "$(blocks "$L")" --out "results/five_leagues/$split/$L" --decomposition-out "work/diagnostics/league_coupling/$split/$L.json" --place "$place" --event "$event"
done
python -B src/paper_league_table.py --split "$split" --folder "results/five_leagues/$split"
