"""Candidate features of the actor baselines for the games from the training start on; every game reads the bank
and the long-term statistics of the latest cut before it. Writes actor/<game>.npz."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from blocks.actor_features import actor_game, edges, historical

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("league", "baselines", "blocks", "processed", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--games", type=int, nargs="*", help="build these games only")
    a = p.parse_args()
    league = json.loads(a.league.read_text())
    shrink = json.loads(a.baselines.read_text())["features"]["shrinkage"]
    cuts = [c for c in league["profile_cuts"] if c >= league["games"]["internal_training"][0]] + [league["matches"]]
    e = pd.read_parquet(a.blocks / "events.parquet")
    move = edges(e)
    pitch = pd.read_parquet(a.processed / "onpitch.parquet").groupby(["match_id", "team_id"])
    for start, end in zip(cuts[:-1], cuts[1:]):
        games = [g for g in range(start, end) if not a.games or g in a.games]
        if not games:
            continue
        with np.load(a.blocks / f"bank{start}.npz") as f:
            ids, group = f["ids"], f["group"]
        stats = historical(e[e.game < start], move[move.game < start], pitch, ids, group, shrink)
        tasks = ((g, a.blocks / "queries", a.out, h, move[move.game == g], ids, group, *stats, shrink)
                 for g, h in e.loc[e.game.isin(games)].groupby("game"))
        with ProcessPoolExecutor(a.workers) as pool:
            for game in pool.map(actor_game, tasks):
                if game % 30 == 0:
                    print("actor", game, flush=True)
