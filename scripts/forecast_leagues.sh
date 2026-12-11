#!/usr/bin/env bash
# Forecast and score each league with the fitted pooled weights.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
device=${1:?PyTorch device}
split=${2:?development or sealed}
case "$split" in
    development) config_suffix=; block_suffix= ;;
    sealed) config_suffix=_season; block_suffix=_sealed; python -B src/sealed_inputs.py start ;;
    *) echo "Expected development or sealed" >&2; exit 2 ;;
esac
root=runs/leagues/pooled
leagues=(England France Germany Italy Spain)
for seed in 20260715 20260716 20260717; do
    workers=()
    for league in "${leagues[@]}"; do
        cfg=configs/leagues/${league}${config_suffix}.json
        blocks=data/blocks/${league}${block_suffix}
        output=${league}_${split}
        run=$root/place/$seed
        python -B src/forecast_place.py --task configs/task.json --model configs/place.json --league "$cfg" --blocks "$blocks/queries" \
            --games "$split" --run "$run" --outputs forecast --seed "$seed" --device "$device" --out "$run/$output"
        run=$root/lem_player/$seed
        python -B src/forecast_event_baseline.py --baselines configs/event_baselines.json --encoders configs/baseline_encoders/england.json \
            --model lem --player --league "$cfg" --blocks "$blocks/native" --games "$split" --run "$run" \
            --seed "$seed" --device "$device" --out "$run/$output"
        for model in feature_gbdt feature_gbdt_given_action; do
            run=$root/$model/$seed
            actor_forecast=(python -B src/forecast_actor_baseline.py --baselines configs/actor_baselines.json --model "$model"
                           --league "$cfg" --blocks "$blocks/actor" --games "$split" --run "$run" --out "$run/$output")
            if [[ "$split" == sealed && "$model" == feature_gbdt_given_action ]]; then
                "${actor_forecast[@]}" & workers+=("$!")
            else
                "${actor_forecast[@]}"
            fi
        done
    done
    for pid in "${workers[@]}"; do wait "$pid"; done
done
for league in "${leagues[@]}"; do
    cfg=configs/leagues/${league}${config_suffix}.json
    blocks=data/blocks/${league}${block_suffix}
    python -B src/forecast_actor_baseline.py --baselines configs/actor_baselines.json --model role_prior \
        --league "$cfg" --blocks "$blocks/actor" --games "$split" --run "$root/role_prior" --out "$root/role_prior/${league}_${split}"
    python -B src/report.py --report "configs/reports/leagues_$split.json" --league "$cfg" --runs "$root" \
        --blocks "$blocks" --place place --event lem_player --out "results/five_leagues/$split/$league"
done
python -B src/paper_league_table.py --split "$split" --folder "results/five_leagues/$split"
python -B src/experiment_tables.py forecast --split "$split" --results results
