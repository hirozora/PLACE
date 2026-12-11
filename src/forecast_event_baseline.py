"""Forecasts of a refit event model (model.pt and fit.json in --run) for a set of games of a league: the action
distribution of every query with a unique target, with the temperature of the fit (forecast.npz)."""

import argparse
import json
from pathlib import Path

import torch

from train_event_baseline import arguments, new_model, pred, setup, write_forecast
from training.blocks import Block, league_part
from training.fitting import deterministic


def run(a):
    keys = setup(a)
    league = json.loads(a.league.read_text())
    fit = json.loads((a.run / "fit.json").read_text())
    deterministic(a.seed)
    model = new_model(a)
    model.load_state_dict(torch.load(a.run / "model.pt", map_location=a.device, weights_only=True))
    test = Block([league_part(league, a.blocks, list(range(*league["games"][a.games])), 0)], keys)
    rows, lp = pred(model, test, a.device, fit["temperature"])
    write_forecast(test, rows, lp, a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    for key in ("league", "blocks", "run", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--games", required=True, help="game range of the league configuration")
    run(p.parse_args())
