"""Prepare sufficient statistics, run the registered match bootstrap, or write its report."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.ioe_edge_data import KEY, prepare
from evaluation.ioe_edge_stats import (
    METHODS,
    bootstrap_list,
    list_draws,
    freeze_lists,
    identification,
    layout,
    period_stats,
    pool,
    rates,
    shrink,
    team_metrics,
)
from evaluation.ioe_edge_inference import corr_intervals, jackknife, stratified_tests
from evaluation.ioe_edge_data import stratum_table
from training.io import write_csv, write_json, write_parquet


def finite(x):
    return float(x) if np.isfinite(x) else None


def evaluate(cfg, out, workers, cutoff, frozen=None):
    start, cut = cfg["windows"]["early"]
    _, stop = cfg["windows"]["late"]
    ed = pd.read_parquet(out / "match_cells.parquet")
    ledger = pd.read_parquet(out / "match_edges.parquet")
    tab = layout(ed, start, cut, stop)
    sizes = (cut - start, stop - cut)
    cs = [pool(*p, np.ones(m, np.int64), len(tab.cells)) for p, m in zip(tab.periods, sizes)]
    a, b = [period_stats(x, tab.bounds, tab.index, True) for x in cs]
    ids = [identification(x, tab) for x in cs]
    mins = cfg["minimum_opportunities"]
    cohorts = [x[:, 0] >= mins for x in (a, b)]
    ep, lp = rates(a), rates(b)
    eb, prior = shrink(ep, a, cohorts[0], ids[0])
    with np.load(cutoff) as f:
        edge = stratum_table(tab.edges, (f["ids"], f["group"]), f["side"])
    strata = 4 * edge.cutoff_role.to_numpy() + edge.cutoff_side.to_numpy()
    for tag, x, rr, ident, take in zip(
        ("early", "late"), (a, b), (ep, lp), ids, (ledger.game < cut, ledger.game >= cut)
    ):
        m = ledger[take].groupby(KEY).minutes.sum().reindex(pd.MultiIndex.from_frame(tab.edges)).fillna(0)
        for k, name in enumerate(
            ("n", "actual", "expected", "variance", "position", "margin", "strength", "position_side")
        ):
            edge[tag + "_" + name] = x[:, k]
        edge[tag + "_minutes"] = m.to_numpy()
        edge[tag + "_identifiable"] = ident
        for k, name in enumerate(METHODS):
            edge[tag + "_rate_" + name] = np.where(x[:, 0] > 0, rr[:, k], np.nan)
        edge.loc[~ident, tag + "_rate_interaction"] = np.nan
        np.testing.assert_allclose(x[:, 1] - x[:, 2], (x[:, 5] - x[:, 2]) + (x[:, 1] - x[:, 5]), atol=1e-9)
    for k, name in enumerate(METHODS):
        ok = cohorts[0] & (ids[0] if name == "interaction" else True)
        edge["early_eb_" + name] = np.where(ok, eb[:, k], np.nan)
    lists, per90 = freeze_lists(tab.edges, a, eb, ids[0], mins, cfg["top_k"], edge.early_minutes.to_numpy())
    edge["early_eb_per90"] = np.where(cohorts[0], per90, np.nan)
    picked = np.zeros(len(a), bool)
    if frozen is not None:
        expected = pd.read_csv(frozen / "frozen_lists.csv")
        same = ["method", *KEY, "rank"]
        pd.testing.assert_frame_equal(
            lists[same].reset_index(drop=True), expected[same], check_dtype=False, check_exact=True
        )
        np.testing.assert_allclose(lists.ranking_score, expected.ranking_score, atol=1e-10)
        early = pd.read_parquet(frozen / "historical_scores.parquet")
        actual = edge.loc[edge.early_n > 0, early.columns]
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), early, atol=1e-9, rtol=1e-10)
    picked[lists.loc[lists.method == "interaction", "edge"].to_numpy()] = True
    point = team_metrics(a, b, *ids, *cohorts, tab.ebounds, picked)
    cols = [s + "_" + m for s in ("eb", "unshrunk") for m in METHODS] + ["top3"]
    teams = pd.DataFrame(point, columns=cols)
    teams.insert(0, "team", tab.edges.team.unique())
    write_parquet(out / "period_edges.parquet", edge, index=False)
    write_csv(out / "frozen_lists.csv", lists.drop(columns="edge"), index=False)
    write_csv(out / "team_statistics.csv", teams, index=False)
    means = teams[cols].mean().to_numpy()
    test = stratified_tests(
        a, b, ids, cohorts, edge.team.to_numpy(), strata, cfg["permutation"], dict(zip(cols, means))
    )
    deletes = jackknife(tab, cs, [a, b], ids, cohorts, picked, sizes)
    metrics, diffs = corr_intervals(means[:-1], deletes, cols[:-1])
    jack = pd.DataFrame(np.vstack(deletes), columns=cols[:-1])
    jack.insert(0, "game", np.arange(start, stop))
    write_parquet(out / "jackknife.parquet", jack, index=False)
    point_list = list_draws(np.ones((1, sizes[1]), np.int64), tab.periods[1], tab.bounds, tab.index, picked)[0]
    np.testing.assert_allclose(point_list, means[-1], rtol=0, atol=1e-8, equal_nan=True)
    draws = bootstrap_list(tab, picked, cfg["bootstrap"], sizes[1], workers)
    write_parquet(out / "bootstrap.parquet", pd.DataFrame({"top3": draws}), index=False)
    good = np.isfinite(draws)
    ci = np.quantile(draws, cfg["bootstrap"]["quantiles"]).tolist() if good.all() else None
    metrics["top3"] = dict(point=finite(means[-1]), ci=ci, undefined_draws=int((~good).sum()))

    coverage = dict(
        early_edges=int(cohorts[0].sum()),
        late_edges=int(cohorts[1].sum()),
        both=int((cohorts[0] & cohorts[1]).sum()),
        interaction_both=int((cohorts[0] & cohorts[1] & ids[0] & ids[1]).sum()),
        early_identifiable=int((cohorts[0] & ids[0]).sum()),
        late_identifiable=int((cohorts[1] & ids[1]).sum()),
        primary_list=int(picked.sum()),
        primary_list_no_exposure=int((picked & (b[:, 0] == 0)).sum()),
        primary_list_low_exposure=int((picked & (b[:, 0] > 0) & (b[:, 0] < mins)).sum()),
        primary_list_unidentifiable_with_exposure=int((picked & (b[:, 0] > 0) & ~ids[1]).sum()),
        primary_teams=int(teams.top3.notna().sum()),
        unevaluable_teams=teams.loc[teams.top3.isna(), "team"].astype(int).tolist(),
        correlation_teams={k: int(teams[k].notna().sum()) for k in cols[:-1]},
    )
    summary = dict(
        windows=cfg["windows"],
        bootstrap=cfg["bootstrap"],
        minimum_opportunities=mins,
        coverage=coverage,
        early_priors={k: {"center": float(v[0]), "variance": float(v[1])} for k, v in zip(METHODS, prior)},
        metrics=metrics,
        paired_differences=diffs,
        permutation=test,
        primary={
            "persistence": all(
                metrics[k]["point"] is not None
                and metrics[k]["point"] > 0
                and test[k]["p_one_sided"] is not None
                and test[k]["p_one_sided"] < 0.025
                for k in test
            ),
            "shortlist": ci is not None and bool(ci[0] > 0),
        },
    )
    write_json(out / "summary.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "analyse", "report"))
    for k in ("registration", "league", "runs", "blocks", "processed", "raw", "player-ioe", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    a = p.parse_args()
    cfg = json.loads(a.registration.read_text())
    league = json.loads(a.league.read_text())
    if a.workers < 1:
        p.error("workers must be positive")
    if a.stage == "prepare":
        *_, audit = prepare(cfg, league, a.runs, a.blocks, a.processed, a.player_ioe, a.out)
        write_json(a.out / "audit.json", audit)
    elif a.stage == "analyse":
        evaluate(cfg, a.out, a.workers, a.out / "cutoff_development.npz")
    else:
        from evaluation.ioe_edge_report import report

        report(cfg, league, a.processed, a.raw, a.out)


if __name__ == "__main__":
    main()
