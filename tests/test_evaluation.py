import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from baselines.actors import grid_choice
from evaluation.metrics import pair_endpoint
from evaluation.player_action import decomposition
from evaluation.returns import return_slots
from training.io import save_npz


def test_pipeline_uses_the_whole_action_distribution():
    event = np.array([[0.4, 0.6]])
    given = np.array([[[0.1, 0.9], [0.8, 0.2]]])
    pair = event[:, None, :] * given.transpose(0, 2, 1)
    joint, conditional = pair_endpoint(pair, np.array([0]), np.array([1]))
    np.testing.assert_allclose(np.exp(-joint), [0.36])
    np.testing.assert_allclose(np.exp(-conditional), [0.9])


def test_tree_plateau_prefers_fewer_trees():
    curve = [(2.1, 800, 1.0), (2.0, 1600, 0.9), (2.0 - 1e-13, 3200, 1.1)]
    assert grid_choice(curve, 1e-12) == curve[1]
    curve[-1] = (1.99, 3200, 1.0)
    assert grid_choice(curve, 1e-12) == curve[-1]


def test_decomposition_identity_and_paired_matches():
    rows = []
    for seed in (1, 2, 3):
        for game, n in ((0, 2), (1, 5)):
            for model, loss in [("J", 1), ("own_marginals", 1.3 + game / 10), ("two_stage", 1.4 + game / 10),
                                ("independent", 1.5 + game / 10)]:
                for metric in ("pair", "given"):
                    rows.append(dict(seed=seed, game=game, model=model, metric=metric, count=n, sum=n * (loss + seed / 100)))
    frame = pd.DataFrame(rows)
    point = decomposition(frame, "J")["pair"]
    assert point["marginal_difference"]["point"] == pytest.approx(0.2)
    np.testing.assert_allclose(point["marginal_difference"]["ci"], [0.2, 0.2])
    assert point["coupling_difference"]["point"] == pytest.approx(0.2 + 0.1 * 5 / 7)
    frame.loc[0, "count"] += 1
    with pytest.raises(ValueError):
        decomposition(frame, "J")


def test_return_opportunities_follow_ties_teams_halves_and_roster():
    t = [1, 2, 3, 4, 4, 5, 6, 7, 8, 1, 2]
    team = [7, 7, 7, 7, 7, 7, 9, 7, 7, 7, 7]
    pid = [15, 16, 15, 15, 16, 15, 22, 15, 16, 15, 16]
    periods = [0] * 9 + [1, 1]
    frame = pd.DataFrame(dict(game=0, period=periods, sec=t, team_id=team, player_id=pid, action=9))
    groups = frame[["period", "sec"]].drop_duplicates()
    roster = np.zeros((len(groups), 24), int)
    roster[:, 0:2] = [15, 16]
    roster[:, 12] = 22
    roster[7, 0] = 17  # A is no longer a candidate at the last query of the first half
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        save_npz(path / "queries/000.npz", roster=roster)
        frame.to_parquet(path / "events.parquet")
        meta = dict(period=groups.period.to_numpy(), sec=groups.sec.to_numpy())
        slots = return_slots(np.zeros(len(groups), int), meta, path)
    np.testing.assert_array_equal(slots, [-1, 0, 1, -1, -1, -1, -1, -1, -1, 0])


def test_writes_replace_a_hard_linked_file_without_changing_the_other_copy():
    with tempfile.TemporaryDirectory() as tmp:
        source, link = Path(tmp) / "source.npz", Path(tmp) / "link.npz"
        np.savez(source, a=np.arange(3))
        os.link(source, link)
        save_npz(link, a=np.arange(5))
        np.testing.assert_array_equal(np.load(source)["a"], np.arange(3))
        np.testing.assert_array_equal(np.load(link)["a"], np.arange(5))
        assert os.stat(source).st_ino != os.stat(link).st_ino
