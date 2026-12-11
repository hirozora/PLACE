#!/usr/bin/env bash
# Recompute the registered directed-connection experiment from saved England forecasts.
# Usage: bash scripts/report_ioe_edges.sh [workers]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in prepare analyse report; do
    python -B -u -m evaluation.ioe_edges "$stage" --registration configs/registrations/2026-12-10_ioe_edges.json \
        --league configs/leagues/England.json --runs runs/crossfit --blocks data/blocks/England \
        --processed data/processed/England --raw data/raw --player-ioe results/ioe/players.csv --out results/ioe_edges \
        --workers "${1:-8}"
done
