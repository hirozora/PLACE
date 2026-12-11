"""Descriptive conditional actor scores for shots, crosses and through balls on development matches."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import KEYS, align, nll
from eventdata.schema import ACTIONS
from training.io import write_csv

ACTIONS_TO_SCORE = ("shot", "cross", "through_ball")
LEAGUES = ("England", "France", "Germany", "Italy", "Spain")


def seed_rows(place_path, event_path, conditional_dir):
    with np.load(place_path) as f:
        meta = {k: f[k] for k in (*KEYS, "action", "slot", "zone")}
        pair = f["pair"]
    unique = meta["action"] >= 0
    with np.load(conditional_dir / "keys.npz") as keys, np.load(event_path) as event:
        align(keys, meta, unique)
        align(event, meta, unique)
        event_prob = np.exp(event["logp"])
    conditional = np.load(conditional_dir / "forecast.npy", mmap_mode="r")
    assert conditional.shape == (int(unique.sum()), len(ACTIONS), 24)
    out = []
    for name in ACTIONS_TO_SCORE:
        a = ACTIONS.index(name)
        keep = (meta["action"] == a) & (meta["zone"] >= 0) & ~np.isin(meta["slot"], [11, 23])
        y = meta["slot"][keep]
        # Match the published two-stage product, including the precision of its stored probabilities.
        stage = conditional[keep[unique], a, :] * event_prob[keep[unique], a, None]
        for model, scores in (("place", pair[keep, :, a]), ("two_stage", stage)):
            probs = scores / scores.sum(axis=1, keepdims=True)
            np.testing.assert_allclose(probs.sum(1), 1, atol=2e-6)
            out.append(dict(action=name, model=model, queries=len(y), matches=len(np.unique(meta["game"][keep])),
                            conditional_actor_nll=nll(probs[np.arange(len(y)), y]).mean(),
                            actor_top1=(probs.argmax(1) == y).mean()))
    return out


def league_rows(runs, results, league):
    s = json.loads((results / league / "summary.json").read_text())
    if (s["scope"], s["split"], s["league"], s["place"], s["event"]) != (
            "pooled", "development", league, "place", "lem_player"):
        raise ValueError(f"Expected the pooled development report for {league}")
    rows = []
    for seed in s["seeds"]:
        tail = Path(str(seed)) / f"{league}_development"
        rows.extend(seed_rows(runs / "place" / tail / "forecast.npz", runs / "lem_player" / tail / "forecast.npz",
                              runs / "feature_gbdt_given_action" / tail))
    frame = pd.DataFrame(rows)
    by = frame.groupby(["action", "model"], sort=False)
    if (by[["queries", "matches"]].nunique() != 1).any().any():
        raise ValueError(f"Unequal seed populations in {league}")
    means = by[["conditional_actor_nll", "actor_top1"]].mean().join(by[["queries", "matches"]].first()).reset_index()
    for model, group in means.groupby("model"):
        weights = group.queries
        ref = s["descriptive"]["given"][model]
        assert weights.sum() == ref["queries"]
        for row in group.itertuples():
            assert row.queries == s["denominators"]["by_action"][row.action]
        for column, field in [("conditional_actor_nll", "nll"), ("actor_top1", "top1")]:
            np.testing.assert_allclose(np.average(group[column], weights=weights), ref[field], rtol=0, atol=2e-7)
    means.insert(0, "league", league)
    return means


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("runs", "results", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.out, pd.concat([league_rows(args.runs, args.results, league) for league in LEAGUES]), index=False)
