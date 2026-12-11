#!/usr/bin/env bash
# Usage: bash scripts/report_all.sh
# Recomputes the reports in results/ from the saved forecasts in runs/ (the league reports are written by
# scripts/forecast_leagues.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
league=configs/leagues/England.json
report() {
    python -B src/report.py --report "configs/reports/$1.json" --league "$league" --runs runs --blocks data/blocks/England --out "$2"
}
report ablations results/ablations
python -B src/report.py --report configs/reports/ioe.json --league "$league" --runs runs/crossfit --blocks data/blocks/England \
    --processed data/processed/England --raw data/raw --out results/ioe
bash scripts/report_ioe_edges.sh
