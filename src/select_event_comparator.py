"""Compare the nine pooled native event predictors on the English internal matches."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import KEYS, align, nll
from eventdata.schema import ACTIONS
from training.io import write_csv


def selection_scores(runs, seeds, games):
    rows = []
    keys = None
    for family in ("seq2event", "nmstpp", "lem"):
        for suffix in ("", "_tuned", "_player"):
            name = family + suffix
            losses = []
            for seed in seeds:
                path = runs / (name + "_pooled") / str(seed) / "forecast.npz"
                with np.load(path) as f:
                    if keys is None:
                        keys = {k: f[k] for k in (*KEYS, "action", "zone", "slot")}
                        np.testing.assert_array_equal(np.unique(keys["game"]), np.arange(*games))
                    else:
                        align(f, keys, slice(None))
                    action = keys["action"]
                    probs = np.exp(f["logp"])
                    assert (action >= 0).all() and probs.shape == (len(action), len(ACTIONS))
                    np.testing.assert_allclose(probs.sum(1), 1, atol=2e-6)
                    losses.append(nll(probs[np.arange(len(action)), action]).mean())
            rows.append(dict(model=name, matches=games[1] - games[0], queries=len(action),
                             action_nll=float(np.mean(losses))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "baselines", "league", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    league = json.loads(args.league.read_text())
    if league["name"] != "England":
        parser.error("Comparator selection uses the English internal matches")
    seeds = json.loads(args.baselines.read_text())["seeds"]
    scores = selection_scores(args.runs, seeds, league["games"]["internal"])
    write_csv(args.out, scores, index=False)
    print(scores.loc[scores.action_nll.idxmin(), "model"])
