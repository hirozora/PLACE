"""Forecasts of a trained PLACE model (model.pt in --run) for a set of games of a league.

--outputs selects the files written to --out:
- forecast: forecast.npz, the candidate-action pairs, marginal actions, probability of the true cell and action,
  probability of no on-ball record before the half end, and waiting-time loss of every query;
- full: full.npz, the negative log-likelihood of the next on-ball record of every query;
- cells: cells.npz, the joint probabilities of the action classes in the true cell (actor, zone).
"""

import argparse
import json
from pathlib import Path

import torch

from train_place import build, fold_games, model_config
from training.blocks import MODEL_INPUT, Block, league_part
from training.fitting import deterministic, export_cells, export_forecast, export_full


def run(a):
    task = json.loads(a.task.read_text())
    league = json.loads(a.league.read_text())
    cfg = model_config(a.model, a.variant)
    deterministic(a.seed)
    device = torch.device(a.device)
    model = build(cfg, task).to(device)
    model.load_state_dict(torch.load(a.run / "model.pt", map_location=device, weights_only=True))
    if a.games:
        games = list(range(*league["games"][a.games]))
    else:
        games = fold_games(json.loads(a.folds.read_text()), a.fold, "scored")
    val = Block([league_part(league, a.blocks, games, 0)], MODEL_INPUT, include_profiles=cfg["profile"])
    for name in a.outputs:
        if name == "forecast":
            export_forecast(model, val, device, a.out)
        elif name == "full":
            export_full(model, val, device, a.out)
        else:
            export_cells(model, val, device, a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("task", "model", "league", "blocks", "run", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--variant", type=Path, help="settings that replace those of --model (model checks, ablations)")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--games", help="game range of the league configuration, such as internal or development")
    which.add_argument("--folds", type=Path, help="cross-fitting split; scores the games of --fold")
    p.add_argument("--fold", type=int)
    p.add_argument("--outputs", nargs="+", required=True, choices=["forecast", "full", "cells"])
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--device", required=True)
    args = p.parse_args()
    if (args.folds is None) != (args.fold is None):
        p.error("--fold goes with --folds")
    run(args)
