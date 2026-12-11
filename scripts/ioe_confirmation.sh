#!/usr/bin/env bash
# Prepare the England query blocks, forecast with three pre-cutoff references, then score once.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?build, forecast or score}
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
root=runs/ioe_confirmation
blocks=data/blocks/England_m5_confirmation
processed=data/processed/England_m5_confirmation
league=configs/leagues/England_season.json
registration=configs/registrations/2026-12-10_ioe_edges.json
test -s "$root/frozen/frozen_lists.csv"
test -s "$root/frozen/historical_scores.parquet"
case "$stage" in
  build)
    python -B src/build_tables.py --data configs/data/England.json --manifest configs/manifests/England_season.json --raw data/raw --out "$processed"
    mapfile -t games < <(seq 323 379)
    python -B src/build_blocks.py --league "$league" --task configs/task.json --processed "$processed" --raw data/raw \
        --out "$blocks" --workers 4 --games "${games[@]}"
    ;;
  forecast)
    device=${2:?device}
    for seed in 20260715 20260716 20260717; do
        python -B src/forecast_place.py --task configs/task.json --model configs/place.json --variant configs/ablations/group_only.json \
            --league "$league" --blocks "$blocks/queries" --games sealed --run "$root/reference/$seed" --outputs forecast \
            --seed "$seed" --device "$device" --out "$root/reference/$seed/England_sealed"
    done
    ;;
  score)
    development=${2:?path to the prepared development sufficient statistics}
    workers=${3:?workers}
    python -Bu -m evaluation.ioe_confirmation score --registration "$registration" --league "$league" \
        --development "$development" --frozen "$root/frozen" --forecasts "$root/reference" --blocks "$blocks" \
        --processed "$processed" --raw data/raw --workers "$workers" --out results/ioe_edges/confirmation
    ;;
  *) exit 2 ;;
esac
