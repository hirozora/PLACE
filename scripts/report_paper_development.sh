#!/usr/bin/env bash
# Usage: bash scripts/report_paper_development.sh <baseline_inventory|encoder_transfer>
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.deps:src
stage=${1:?baseline_inventory or encoder_transfer}
case "$stage" in
  baseline_inventory) out=results/five_leagues/baselines/development ;;
  encoder_transfer) out=results/encoder_place/development ;;
  *) exit 2 ;;
esac
for league in England France Germany Italy Spain; do
    python -B src/report_paper_development.py "$stage" --report configs/reports/leagues_development.json \
        --registration configs/registrations/2026-12-10_encoder_place.json --league "configs/leagues/$league.json" \
        --runs runs/leagues/pooled --blocks "data/blocks/$league" --out "$out/$league"
done
