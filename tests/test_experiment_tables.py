import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conditional_actor_by_action import ACTIONS_TO_SCORE, seed_rows
from eventdata.schema import ACTIONS
from evaluation.ioe_confirmation import confirmation_markdown
from experiment_tables import forecast_rows, native_rows

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def check_published_scores(study, split, frame, per_league):
    saved = pd.read_csv(RESULTS / study / split / "scores.csv")
    pd.testing.assert_frame_equal(frame, saved, rtol=1e-12, atol=1e-12)
    assert len(frame) == 5 * per_league
    assert (frame.groupby("league").size() == per_league).all()
    np.testing.assert_allclose(frame.gain, frame.comparator_nll - frame.model_nll, atol=1e-8)


def test_native_development_tables_match_the_league_summaries():
    native, encoders = native_rows(RESULTS)
    check_published_scores("player_information", "development", native, 3)
    check_published_scores("encoder_place", "development", encoders, 6)
    assert "lower" not in native


@pytest.mark.parametrize("split", ["development", "sealed"])
def test_forecast_tables_match_the_league_summaries(split):
    marginal, joint = forecast_rows(RESULTS, split)
    check_published_scores("next_actor_action", split, marginal, 2)
    check_published_scores("player_action", split, joint, 6)
    assert "model_macro_f1" not in joint


def test_actor_given_each_action_uses_the_named_known_zone_queries(tmp_path):
    # Two shot queries, one cross and one through ball are eligible.
    actions = np.array([7, 7, 2, 3, 7, 2, 3, -1, 0])
    slots = np.array([1, 3, 12, 2, 11, 23, 4, -1, 5])
    n, classes = len(slots), len(ACTIONS)
    meta = dict(game=np.array([0, 1, 1, 1, 1, 1, 1, 1, 1]), period=np.zeros(n, int),
                sec=np.arange(n), target_id=np.arange(2, n+2), action=actions, slot=slots,
                zone=np.array([1, 0, 3, 4, 2, 2, -1, -1, 1]))
    unique = actions >= 0
    keys = {k: v[unique] for k, v in meta.items()}
    pair = np.full((n, 24, classes), 1/(24*classes))
    stage = np.full((unique.sum(), classes, 24), 1/24)
    p = np.array([0.75, 0.25, 0.8, 0.9])
    q = np.array([0.5, 0.8, 0.4, 0.3])
    for r in range(4):
        a, s = actions[r], slots[r]
        pair[r, :, a] = 0
        pair[r, [s, 0], a] = np.array([p[r], 1-p[r]]) / classes
        stage[r, a, :] = 0
        stage[r, a, [s, 0]] = [q[r], 1-q[r]]
    np.savez(tmp_path / "place.npz", **meta, pair=pair)
    np.savez(tmp_path / "event.npz", **keys, logp=np.full((unique.sum(), classes), -np.log(classes)))
    np.savez(tmp_path / "keys.npz", **keys)
    np.save(tmp_path / "forecast.npy", stage)
    df = pd.DataFrame(seed_rows(tmp_path / "place.npz", tmp_path / "event.npz", tmp_path)).set_index(["action", "model"])
    for name, ix in zip(ACTIONS_TO_SCORE, ([0, 1], [2], [3]), strict=True):
        for model, prob in [("place", p), ("two_stage", q)]:
            row = df.loc[(name, model)]
            assert (row.queries, row.matches) == (len(ix), len(np.unique(meta["game"][ix])))
            assert row.conditional_actor_nll == pytest.approx(-np.log(prob[ix]).mean())
            assert row.actor_top1 == pytest.approx((prob[ix] > .5).mean())
    np.savez(tmp_path / "keys.npz", **(keys | {"target_id": keys["target_id"][::-1]}))
    with pytest.raises(AssertionError, match="target_id"):
        seed_rows(tmp_path / "place.npz", tmp_path / "event.npz", tmp_path)


def test_class_scores_recombine_to_both_published_given_action_endpoints():
    scores = pd.read_csv(RESULTS / "player_action/by_action/scores.csv")
    assert len(scores) == 30
    for (league, model), rows in scores.groupby(["league", "model"]):
        report = json.loads((RESULTS / "five_leagues/development" / league / "summary.json").read_text())
        given = report["descriptive"]["given"][model]
        assert set(rows.action) == set(ACTIONS_TO_SCORE)
        assert rows.queries.sum() == given["queries"]
        assert all(r.queries == report["denominators"]["by_action"][r.action] for r in rows.itertuples())
        for metric, key in (("conditional_actor_nll", "nll"), ("actor_top1", "top1")):
            assert np.average(rows[metric], weights=rows.queries) == pytest.approx(given[key], abs=2e-7, rel=0)


def test_confirmation_report_formats_the_completed_analysis_without_scoring():
    cfg = json.loads((ROOT / "configs/reports/ioe_edges.json").read_text())
    path = RESULTS / "ioe_edges/confirmation"
    summary = json.loads((path / "summary.json").read_text())
    selected = pd.read_csv(path / "primary_shortlist.csv")
    text = confirmation_markdown(dict(windows=cfg["confirmation"]), summary, selected)
    assert text == (path / "RESULTS.md").read_text()
    assert "2.674 [1.808, 3.659]" in text and "31 routes" in text
