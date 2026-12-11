#!/usr/bin/env bash
# Usage: bash scripts/build_sealed.sh <league>
# Sealed games of a league, built after the development check (configs/registrations/2026-12-10_leagues.json): tables of
# the whole season (data/processed/<league>_season/), the bank of the league's first development game over all players of
# the season, and the query blocks, native inputs and actor features of the sealed games (data/blocks/<league>_sealed/).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
league=$1
season=configs/leagues/${league}_season.json
blocks=data/blocks/${league}_sealed
processed=data/processed/${league}_season
games=$(python -c "import json; a, b = json.load(open('$season'))['games']['sealed']; print(*range(a, b))")
python -B src/build_tables.py --data "configs/data/$league.json" --manifest "configs/manifests/${league}_season.json" \
    --raw data/raw --out "$processed"
python -B src/build_blocks.py --league "$season" --task configs/task.json --processed "$processed" --raw data/raw \
    --out "$blocks" --workers 6 --games $games
python -B src/build_native.py --blocks "$blocks" --out "$blocks/native" --workers 6 --games $games
python -B src/build_actor_features.py --league "$season" --baselines configs/actor_baselines.json --blocks "$blocks" \
    --processed "$processed" --out "$blocks/actor" --workers 6 --games $games
