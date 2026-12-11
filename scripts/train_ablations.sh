#!/usr/bin/env bash
# Usage: bash scripts/train_ablations.sh <device>
# The five ablations of configs/ablations/ on the internal split (runs/internal/place_<ablation>/<seed>/).
set -euo pipefail
cd "$(dirname "$0")/.."
device=$1
for ablation in group_only anchor_only no_actor_action_coupling no_time_coupling uncoupled_decoder; do
    bash scripts/train_place.sh internal "$device" "configs/ablations/$ablation.json"
done
