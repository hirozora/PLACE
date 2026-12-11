"""Native inputs of Seq2Event, NMSTPP and LEM for the query blocks of a league; writes native/<game>.npz."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from blocks.native import native_game

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blocks", type=Path, required=True, help="folder with events.parquet and queries/")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--games", type=int, nargs="*", help="build these games only")
    a = p.parse_args()
    e = pd.read_parquet(a.blocks / "events.parquet")
    if a.games:
        e = e.loc[e.game.isin(a.games)]
    with ProcessPoolExecutor(a.workers) as pool:
        for g in pool.map(native_game, ((g, h, a.blocks / "queries", a.out) for g, h in e.groupby("game"))):
            if g % 40 == 0:
                print("native", g, flush=True)
