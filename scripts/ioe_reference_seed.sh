#!/usr/bin/env bash
# Fit the prospective teammate reference using only the 235 pre-cutoff matches.
set -euo pipefail
cd "$(dirname "$0")/.."
seed=${1:?seed}
device=${2:?device}
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=runs/ioe_confirmation/reference/$seed
mkdir -p "$out"
python -B src/train_place.py --task configs/task.json --model configs/place.json --variant configs/ablations/group_only.json \
    --leagues configs/leagues --data data/blocks --scope configs/training/england_ioe_refit.json \
    --device "$device" --seed "$seed" --out "$out" > "$out/train.log"
