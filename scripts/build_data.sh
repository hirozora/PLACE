#!/usr/bin/env bash
# Usage: bash scripts/build_data.sh England
# Raw Wyscout files in data/raw/ -> tables in data/processed/<league>/ -> event table, player banks, query blocks,
# native inputs of the event models and candidate features of the actor baselines in data/blocks/<league>/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
league=$1
blocks=data/blocks/$league
python -B src/build_tables.py --data "configs/data/$league.json" --manifest "configs/manifests/$league.json" \
    --raw data/raw --out "data/processed/$league"
python -B src/build_blocks.py --league "configs/leagues/$league.json" --task configs/task.json \
    --processed "data/processed/$league" --raw data/raw --out "$blocks" --workers 6
python -B src/build_native.py --blocks "$blocks" --out "$blocks/native" --workers 6
python -B src/build_actor_features.py --league "configs/leagues/$league.json" --baselines configs/actor_baselines.json \
    --blocks "$blocks" --processed "data/processed/$league" --out "$blocks/actor" --workers 6
