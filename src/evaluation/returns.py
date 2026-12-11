"""Return opportunities: queries whose two latest on-ball times each hold one record of two different named
teammates A then B, with A still a candidate. The scored event is whether the next record is A's."""

import numpy as np
import pandas as pd


def return_slots(game, meta, blocks, half_end=2700):
    """Slot of A at every opportunity, -1 elsewhere; uses only what is known at the query."""
    frames = pd.read_parquet(blocks / "events.parquet",
                             filters=[("game", ">=", int(game.min())), ("game", "<=", int(game.max()))],
                             columns=["game", "period", "sec", "team_id", "player_id", "action"])
    out = []
    for g, e in frames.groupby("game", sort=True):
        on = e[(e.action >= 0) & (e.sec < half_end)]
        groups = (on.groupby(["period", "sec"], sort=True)
                  .agg(n=("player_id", "size"), pid=("player_id", "first"), team=("team_id", "first")).reset_index())
        mask = game == g
        for key in ("period", "sec"):
            np.testing.assert_array_equal(groups[key], meta[key][mask])
        with np.load(blocks / "queries" / f"{g:03}.npz") as f:
            roster = f["roster"]
        pid = groups.pid.to_numpy()
        named = (pid > 0) & (roster == pid[:, None]).any(1)
        a, b = pid[:-1], pid[1:]
        hit = roster[1:] == a[:, None]
        ok = (named[1:] & named[:-1] & hit.any(1) & (a != b) & (groups.n.to_numpy()[1:] == 1)
              & (groups.n.to_numpy()[:-1] == 1) & (np.diff(groups.period) == 0) & (np.diff(groups.team) == 0))
        out.append(np.r_[-1, np.where(ok, hit.argmax(1), -1)])
    return np.concatenate(out)
