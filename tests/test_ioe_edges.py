import numpy as np
import pandas as pd
from scipy.optimize import linprog

from evaluation.ioe_edge_data import KEY, match_tables
from evaluation.ioe_edge_stats import (
    bootstrap_list,
    feasible,
    freeze_lists,
    identifiable,
    identification,
    layout,
    period_stats,
    pool,
    rake,
    rates,
    shrink,
    team_metrics,
    weighted_corr,
)
from evaluation.ioe_edge_report import arsenal_case, poisson_deviance


def test_named_opportunities_include_other_outcomes_and_conserve_sources():
    roster = np.zeros((6, 24), dtype=int)
    roster[:, [0, 1, 2, 12]] = [1, 2, 3, 4]
    member = np.zeros_like(roster, dtype=bool)
    member[:, 0] = True
    member[3, 1] = True
    member[4, 11] = True  # named actor plus an unknown member cannot identify a source
    b = dict(
        roster=roster,
        member=member,
        slot=np.array([1, 0, 12, 2, 1, 11]),
        action=np.zeros(6, int),
        zone=np.full(6, -1),
        unique_team=np.ones(6, bool),
        reference=np.ones(6, int),
        home=np.ones(6, int),
    )
    mass = np.ones((6, 24))
    bank = np.arange(5), np.array([7, 2, 0, 3, 1])
    e, ledger, n, unique = match_tables(b, mass, bank, (np.ones((8, 24)), np.ones((8, 96))), np.zeros(5, int), 100)
    assert (n, unique) == (5, 3)
    for j, expected_y in [(2, 1), (3, 0)]:
        row = e.set_index("j").loc[j]
        assert row.n == 3 and row.actual == expected_y and row.expected == 0.75
        assert row.variance == 3 * 0.25 * 0.75 and row.position == 0.75
    assert not (e.h == e.j).any()
    assert ledger.actual.sum() == ledger.expected.sum() == 5
    assert ledger.loc[ledger.h == 0, "actual"].sum() == 2
    assert set(ledger.part) == {0, 1, 2}


def test_margin_fit_and_feasible_support_match_linear_programs():
    # Two cycles connected by a margin-forced zero; two source rows belong to the same person.
    r = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4])
    c = np.array([0, 1, 0, 1, 2, 2, 3, 2, 3, 4, 4])
    h = np.array([10, 10, 10, 10, 10, 12, 12, 13, 13, 13, 14])
    obs = np.array([2, 0, 0, 2, 0, 3, 1, 1, 2, 0, 3.0], float)
    base = np.arange(1.0, len(r) + 1)
    e = pd.factorize(pd.MultiIndex.from_arrays([h, c]))[0]
    m = rake(base, obs, r, c)
    A = np.vstack([(r == i) for i in np.unique(r)] + [(c == j) for j in np.unique(c)]).astype(float)
    np.testing.assert_allclose(A @ m, A @ obs, rtol=0, atol=1e-7)
    support = feasible(base, obs, r, c)
    flex = identifiable(base, obs, r, c, h, e)

    def limits(vector):
        kw = dict(A_eq=A, b_eq=A @ obs, bounds=(0, None), method="highs")
        return linprog(vector, **kw).fun, -linprog(-vector, **kw).fun

    for k in range(len(r)):
        v = np.eye(len(r))[k]
        assert support[k] == (limits(v)[1] > 1e-6)
    for k in np.unique(e):
        lo, hi = limits((e == k).astype(float))
        assert flex[k] == (hi - lo > 1e-6)
    # The two rows of h=10 can trade cell counts but cannot change its aggregate to j=0.
    assert not flex[e[0]] and flex[e[5]]


def test_pure_margins_and_a_planted_pair_interaction():
    r = np.array([0, 0, 1, 1])
    c = np.array([0, 1, 0, 1])
    reference = np.array([10.0, 10.0, 10.0, 10.0])
    y = np.array([20.0, 10.0, 40.0, 20.0])
    np.testing.assert_allclose(rake(reference, y, r, c), y, atol=1e-7)
    cycle = np.array([2.0, -2.0, -2.0, 2.0])
    np.testing.assert_allclose(y + cycle - rake(reference, y + cycle, r, c), cycle, atol=1e-7)
    assert poisson_deviance([0, 2], [0, 2]) == 0


def toy_ledger():
    rows = []
    for g in range(12):
        for team, shift in [(4, 0), (9, 40)]:
            for h in range(3):
                for j in range(3, 6):
                    excess = 4 if h + 3 == j else -2
                    rows.append(
                        (
                            g,
                            team,
                            h + shift,
                            j + shift,
                            1,
                            2,
                            100,
                            12 + excess + (g + h) % 3,
                            12.0,
                            10.0,
                            11.0,
                            11.5,
                        )
                    )
    return pd.DataFrame(
        rows,
        columns=["game", *KEY, "role", "side", "n", "actual", "expected", "variance", "position", "position_side"],
    )


def test_whole_match_draws_reproduce_and_do_not_change_frozen_lists():
    ed = toy_ledger()
    tab = layout(ed, 0, 6, 12)
    point = [pool(*x, np.ones(6, int), len(tab.cells)) for x in tab.periods]
    id0, id1 = [identification(c, tab) for c in point]
    a, b = [period_stats(c, tab.bounds, tab.index, True) for c in point]
    # One match contributes all directed edges on both teams together.
    one = pool(*tab.periods[0], np.array([0, 2, 0, 0, 0, 0]), len(tab.cells))
    np.testing.assert_allclose(one[:, 1], 2 * ed[ed.game == 1].actual)
    cohort = a[:, 0] >= 100
    eb, prior = shrink(rates(a), a, cohort, id0)
    picks, per90 = freeze_lists(tab.edges, a, eb, id0, 100, 3, np.full(len(a), 450.0))
    frozen = picks.loc[picks.method == "interaction", "edge"].to_numpy()
    chosen = np.isin(np.arange(len(a)), frozen)
    assert len(frozen) == 6 and prior[0, 1] > 0
    np.testing.assert_allclose(per90, 0.9 * eb[:, 0] * a[:, 0] / 450)
    s = team_metrics(a, b, id0, id1, cohort, cohort, tab.ebounds, chosen)
    assert np.all(s[:, 0] > 0.95) and np.all(s[:, 1] > 0.95) and np.all(s[:, -1] > 0)
    # Destroy all observations of a frozen future line. Selection remains early-only, with no replacement.
    b[frozen[0], :] = 0
    s2 = team_metrics(a, b, id0, id1, cohort, cohort, tab.ebounds, chosen)
    other = frozen[1:3]
    np.testing.assert_allclose(s2[0, -1], 100 * (b[other, 1] - b[other, 5]).sum() / b[other, 0].sum())
    unchanged, _ = freeze_lists(tab.edges, a, eb, id0, 100, 3, np.full(len(a), 450.0))
    pd.testing.assert_frame_equal(unchanged, picks)
    cfg = dict(seed=26, replicates=37)
    draws = bootstrap_list(tab, chosen, cfg, 6, 2)
    repeat = bootstrap_list(tab, chosen, cfg, 6, 1)
    np.testing.assert_array_equal(draws, repeat)
    assert draws.shape == (37,)
    x, w = np.array([1.0, 2.0, 3.0]), np.array([1.0, 40.0, 1.0])
    assert np.isnan(weighted_corr(np.ones(3), x, w))
    np.testing.assert_allclose(weighted_corr(x, x[::-1], w), -1)


def test_case_keeps_transfer_without_post_exposure_as_missing():
    dat = toy_ledger().rename(columns={"position": "unused"})
    dat["minutes"] = 90.0
    ledger = dat[["game", *KEY, "n", "actual", "expected", "minutes"]]
    dates = ["2017-12-10", "2018-01-15", "2018-02-05"] * 4
    manifest = [{"kickoff": pd.Timestamp(t, tz="UTC").timestamp()} for t in dates]
    # Team 4's partner 3 has no late exposure with the case player 0.
    mask = (ledger.team == 4) & (ledger.game % 3 == 2) & (ledger.j == 3)
    ledger = ledger[~mask]
    pitch = pd.DataFrame(
        [(g, 4, h) for g in range(12) for h in (0, 3, 4) if h != 3 or g % 3 != 2], columns=["game", "team", "h"]
    )
    case = arsenal_case(
        ledger,
        manifest,
        pitch,
        {"team": 4, "player": 0, "transition_start": "2018-01-01", "transition_end": "2018-02-01"},
    )
    absent = case[(case.j == 3) & (case.phase == "February onward")].iloc[0]
    assert absent.n == 0 and np.isnan(absent.per100) and absent.partner_appearances == "before only"


def test_early_scores_do_not_depend_on_future_roster_or_targets():
    original = toy_ledger()
    modified = original.copy()
    modified.loc[modified.game >= 6, "actual"] = 0
    debut = modified[modified.game >= 6].copy()
    debut.h += 999
    modified = pd.concat([modified, debut], ignore_index=True)

    def select(ed):
        tab = layout(ed, 0, 6, 12)
        cells = pool(*tab.periods[0], np.ones(6, int), len(tab.cells))
        early = period_stats(cells, tab.bounds, tab.index, True)
        ident = identification(cells, tab)
        eb, _ = shrink(rates(early), early, early[:, 0] >= 100, ident)
        lists, _ = freeze_lists(tab.edges, early, eb, ident, 100, 3, np.full(len(early), 450.0))
        return lists.drop(columns="edge").reset_index(drop=True)

    pd.testing.assert_frame_equal(select(original), select(modified))


def test_known_starting_eleven_demo_excludes_bench_players():
    from evaluation.ioe_edge_report import lineup_demonstration

    pitch = pd.DataFrame({"match_id": 1, "game": 7, "team": 4, "h": range(1, 13), "start": [0.0] * 12})
    # The player-in record disambiguates a substitution recorded at minute zero.
    subs = pd.DataFrame({"match_id": [1], "player_in": [12]})
    e = pd.DataFrame(
        {
            "team": 4,
            "h": [12, 1, 1, 2, 3],
            "j": [1, 12, 2, 3, 4],
            "early_n": 200,
            "early_eb_per90": [17.0, 16.0, 3.0, 2.0, 1.0],
        }
    )
    cfg = {"minimum_opportunities": 100, "top_k": 3}
    result = lineup_demonstration(e, pitch, subs, 7, 8, cfg)
    assert list(zip(result.h, result.j)) == [(1, 2), (2, 3), (3, 4)]


def test_flank_rules_and_prefix(tmp_path):
    from evaluation.ioe_edge_data import sides_at, side_relation, stratum_table
    from eventdata.tables import GROUPS

    frame = pd.DataFrame(
        [(11, 1, 0, 25, 2), (12, 1, 0, 100, 200), (11, 2, 0, 42, 1), (11, 3, 0, 58, 1), (11, 4, 0, 75, 1)],
        columns=["match_id", "player_id", "dx", "mean_y", "n_events"],
    )
    frame.to_parquet(tmp_path / "player_match.parquet")
    bank = (np.arange(7), np.array([7, 2, 2, 2, 2, GROUPS.index("GK"), 7]))
    side = sides_at(tmp_path, [{"match_id": 11}, {"match_id": 12}], 1, bank, dict(lower=42, upper=58))
    np.testing.assert_array_equal(side, [2, -1, 0, 0, 1, 0, 2])
    np.testing.assert_array_equal(side_relation(np.array([-1, -1, 0, 2]), np.array([-1, 1, 1, 0])), [0, 1, 2, 3])
    assert stratum_table(pd.DataFrame(dict(team=[1], h=[1], j=[99])), bank, side).iloc[0].cutoff_side == 3


def test_stratified_permutation_and_jackknife():
    from evaluation.ioe_edge_inference import corr_intervals, permute_component

    x = np.tile(np.arange(8.0), 2)
    y = x.copy()
    w = np.ones_like(x)
    sim, n = permute_component(x, y, w, np.zeros(len(x)), np.repeat([0, 1], 8), w > 0, 2000, 31)
    assert n == 16 and abs(sim.mean()) < 0.03 and np.count_nonzero(sim >= 1) == 0
    same, n = permute_component(x, y, w, np.zeros(len(x)), np.arange(len(x)), w > 0, 17, 2)
    np.testing.assert_allclose(same, 1)
    assert n == 0
    point = np.array([0.6, 0.4])
    deletes = [np.tile(point, (g, 1)) for g in (6, 8)]
    m, d = corr_intervals(point, deletes, ["eb_total", "eb_raw"])
    np.testing.assert_allclose(m["eb_total"]["ci"], 0.6)
    np.testing.assert_allclose(d["eb_total_minus_eb_raw"]["ci"], 0.2)


def test_flank_refinement_separates_previously_identifiable_lines():
    e = toy_ledger()

    def fit(frame):
        t = layout(frame, 0, 6, 12)
        cells = pool(*t.periods[0], np.ones(6, int), len(t.cells))
        return t, identification(cells, t)

    t, old = fit(e)
    # Position groups are shared. Giving every destination a distinct flank makes each sender row a singleton.
    e["side"] = e.j % 3
    t, new = fit(e)
    assert old.all() and not new.any()


def test_poorly_conditioned_margin_fit_preserves_multiplicative_offsets():
    r = np.array([0, 0, 1, 1])
    c = np.array([0, 1, 0, 1])
    o = np.array([210.0, 1.0, 1.0, 211.0])
    base = np.array([100.0, 0.003, 0.007, 100.0])
    x = rake(base, o, r, c)
    for index in (r, c):
        np.testing.assert_allclose(np.bincount(index, weights=x), np.bincount(index, weights=o), atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.log(x / base) @ np.array([1.0, -1.0, -1.0, 1.0]), 0, atol=1e-9)
