import numpy as np

from eventdata.schema import ACTIONS
from evaluation.ioe import null_dispersion, query_terms, ratio_ci, scoring_rows


def test_scoring_rows_require_one_named_actor():
    named = np.zeros((7, 24), dtype=bool)
    named[:, [2, 14]] = True
    action = np.array([0, 1, -1, 1, 1, 1, 1])
    slot = np.array([2, 14, 2, -1, 11, 23, 3])
    np.testing.assert_array_equal(scoring_rows(action, slot, named), [0, 1])


def test_unknown_zone_and_expectation_on_named_candidates():
    shot, cross = (ACTIONS.index(s) for s in ("shot", "cross"))
    pair = np.zeros((2, 24, len(ACTIONS)))
    pair[:, 2, [shot, cross]] = [0.15, 0.05]
    pair[:, 14, [shot, cross]] = [0.12, 0.48]
    pair[:, 11, cross] = 0.2
    cell = np.zeros((2, len(ACTIONS)))
    cell[0, [shot, cross]] = [0.1, 0.1]
    query = dict(pair=pair, cell=cell, slot=np.array([2, 14]), action=np.array([shot, cross]),
                 zone=np.array([4, -1]))
    named = np.zeros((2, 24), dtype=bool)
    named[:, [2, 14]] = True
    rows = scoring_rows(query["action"], query["slot"], named)
    np.testing.assert_array_equal(rows, [0, 1])
    q, i = np.nonzero(named)
    with np.errstate(divide="raise", invalid="raise"):
        t = query_terms(query, q, i, ["shot", "cross"])
    np.testing.assert_allclose(t["all_pi"].sum(1), 1)
    np.testing.assert_array_equal(t["all_pi"][~named], 0)
    np.testing.assert_allclose(t["pi"], [0.25, 0.75, 0.25, 0.75])
    np.testing.assert_allclose(t["expected"][:2], [[0.1875, 0.0625], [0.15, 0.6]])
    np.testing.assert_allclose(t["location"], [[-0.25, 0.25], [0, 0]])
    np.testing.assert_allclose(t["decision"], [[0.5, -0.5], [-0.2, 0.2]])
    for j in rows:
        np.testing.assert_allclose(t["did"][j] - t["expected"][q == j].sum(0),
                                   t["participation"][q == j].sum(0) + t["location"][j] + t["decision"][j])


def test_null_draws_one_named_actor_on_every_query():
    probs = np.zeros((2, 24))
    probs[:, [2, 14]] = [0.25, 0.75]
    q, i = np.nonzero(probs)
    pair_index = np.full(probs.shape, -1)
    pair_index[q, i] = np.arange(len(q))
    players = np.array([0, 1, 0, 1])
    xinv = dict(total=np.array([0.5, 1.5]))
    var = dict(total=np.array([0.375, 0.375]))
    draws = null_dispersion(probs, pair_index, players, np.zeros(4, int), np.ones(2, bool),
                            xinv, var, 32, 13)
    counts = (np.random.default_rng(13).random((32, 2)) < 0.25).sum(1)
    np.testing.assert_allclose(draws[:, 0], (counts - 0.5) ** 2 / 0.375)


def test_empty_match_resample_has_no_ratio_interval():
    weights = np.array([[1, 1], [2, 0], [0, 2]])
    assert ratio_ci(weights, np.array([1, 0]), np.array([2, 0])) == dict(point=0.5, ci=None)
