"""Freeze the historical teammate connection scores before the sealed forecast, then apply the fixed England protocol once."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.ioe import KEYS
from evaluation.ioe_edge_data import KEY, bank_at, match_tables, read_game, sides_at, write_match_edges
from evaluation.ioe_edge_stats import (
    METHODS,
    freeze_lists,
    identification,
    layout,
    period_stats,
    pool,
    rates,
    shrink,
)
from evaluation.ioe_edges import evaluate
from training.io import write_csv, write_json, write_parquet, write_text


def freeze(cfg, development, out):
    early = cfg["confirmation"]["early"]
    start, cut = early
    cells = pd.read_parquet(development / "match_cells.parquet")
    np.testing.assert_array_equal(np.unique(cells.game), np.arange(start, cut))
    tab = layout(cells, start, cut, cut)
    points = pool(*tab.periods[0], np.ones(cut - start, int), len(tab.cells))
    a = period_stats(points, tab.bounds, tab.index, True)
    ids = identification(points, tab)
    eligible = a[:, 0] >= cfg["minimum_opportunities"]
    eb, _ = shrink(rates(a), a, eligible, ids)
    ledger = pd.read_parquet(development / "match_edges.parquet")
    minutes = ledger.groupby(KEY).minutes.sum().reindex(pd.MultiIndex.from_frame(tab.edges)).to_numpy()
    picks, _ = freeze_lists(tab.edges, a, eb, ids, cfg["minimum_opportunities"], cfg["top_k"], minutes)
    history = tab.edges.assign(early_n=a[:, 0], early_identifiable=ids)
    for i, k in enumerate(METHODS):
        history["early_eb_" + k] = np.where(eligible & (ids if k == "interaction" else True), eb[:, i], np.nan)
    write_parquet(out / "historical_scores.parquet", history, index=False)
    write_csv(out / "frozen_lists.csv", picks.drop(columns="edge"), index=False)


def sealed_cells(cfg, league, development, forecasts, blocks, processed, out):
    start, cut = cfg["confirmation"]["early"]
    later, stop = cfg["confirmation"]["late"]
    assert cut == later and [later, stop] == league["games"]["sealed"]
    manifest = json.loads(Path(league["manifest"]).read_text())
    assert manifest[cut - 1]["kickoff"] < manifest[cut]["kickoff"]
    bank = bank_at(blocks, cfg["confirmation"]["bank_cut"])
    sides = sides_at(processed, manifest, cfg["confirmation"]["bank_cut"], bank, cfg["side"])
    with np.load(development / "position_weights.npz") as f:
        weights = (f["position"], f["position_side"])
    meta, mass = None, None
    for seed in cfg["seeds"]:
        with np.load(forecasts / str(seed) / "England_sealed" / "forecast.npz") as f:
            if meta is None:
                meta = {k: f[k] for k in KEYS}
                mass = f["pair"].sum(2, dtype=float)
            else:
                for k in KEYS:
                    np.testing.assert_array_equal(f[k], meta[k])
                mass += f["pair"].sum(2, dtype=float)
    mass /= len(cfg["seeds"])
    np.testing.assert_array_equal(np.unique(meta["game"]), np.arange(later, stop))
    rows = []
    for game in range(later, stop):
        b = read_game(blocks, game)
        keep = meta["game"] == game
        for k in KEYS:
            if k != "game":
                np.testing.assert_array_equal(meta[k][keep], b[k])
        edge, _, _, _ = match_tables(b, mass[keep], bank, weights, sides, game)
        rows.append(edge)
    late = pd.concat(rows, ignore_index=True)
    write_match_edges(late, processed, manifest, later, stop, out)
    combined = pd.concat(
        [pd.read_parquet(development / "match_edges.parquet"), pd.read_parquet(out / "match_edges.parquet")],
        ignore_index=True,
    )
    write_parquet(out / "match_edges.parquet", combined, index=False)
    write_parquet(
        out / "match_cells.parquet",
        pd.concat([pd.read_parquet(development / "match_cells.parquet"), late], ignore_index=True),
        index=False,
    )


def confirmation_report(cfg, out, raw):
    from evaluation.ioe_edge_report import entity_names, label, list_outcomes

    s = json.loads((out / "summary.json").read_text())
    lists = pd.read_csv(out / "frozen_lists.csv")
    later, teams = list_outcomes(
        lists, pd.read_parquet(out / "period_edges.parquet"), cfg["minimum_opportunities"]
    )
    names, clubs = entity_names(raw)
    selected = label(later[later.method == "interaction"], names, clubs)
    write_csv(out / "primary_shortlist.csv", selected, index=False)
    write_csv(out / "primary_teams.csv", label(teams[teams.method == "interaction"], names, clubs), index=False)
    write_text(out / "RESULTS.md", confirmation_markdown(cfg, s, selected))


def confirmation_markdown(cfg, s, selected):
    from evaluation.ioe_edge_report import estimate, fnum

    m = s["metrics"]
    t = s["permutation"]
    c = s["coverage"]
    start, cut = cfg["windows"]["early"]
    later, stop = cfg["windows"]["late"]
    lines = [
        "# Prospective recurrence of directed teammate connections in England",
        "", "## Configuration", "",
        f"Games {start}–{cut-1} supplied the historical scores. The fitted reference and the lists were frozen before scoring games {later}–{stop-1}. Each club contributes equal weight.",
        "",
        "## Results", "",
        "| Registered endpoint | Estimate and 95% interval | One-sided permutation p |",
        "|---|---:|---:|",
        f"| Total persistence | {estimate(m['eb_total'])} | {fnum(t['eb_total']['p_one_sided'],5)} |",
        f"| Interaction persistence after adjustment for position and flank | {estimate(m['eb_interaction'])} | {fnum(t['eb_interaction']['p_one_sided'],5)} |",
        f"| Frozen interaction list, later excess per 100 | {estimate(m['top3'])} | — |",
        "",
        f"Of {c['primary_list']} nominated routes, {c['primary_list_no_exposure']} had no later opportunity and {c['primary_list_unidentifiable_with_exposure']} were exposed but unidentifiable. {c['primary_teams']} clubs contributed.",
        f"{int(selected.positive_interaction.count())} routes had identifiable later interactions. "
        f"{int(selected.positive_interaction.sum())} of these were positive. These proportions are descriptive.",
        "Correlation intervals use the two-period match jackknife. The shortlist interval uses 10,000 whole-match resamples. Both directional tests use 0.025.",
        "",
        "[Frozen list and its outcomes](primary_shortlist.csv) · [Coverage by club](primary_teams.csv) · [Numerical report](summary.json)",
    ]
    lines += ["", "## Conclusions", "",
              f"The persistence test {'passed' if s['primary']['persistence'] else 'did not pass'}. "
              f"The frozen-list test {'passed' if s['primary']['shortlist'] else 'did not pass'}.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    f, s = subs.add_parser("freeze"), subs.add_parser("score")
    for p in (f, s):
        for name in ("registration", "development", "out"):
            p.add_argument("--" + name, type=Path, required=True)
    for name in ("frozen", "league", "forecasts", "blocks", "processed", "raw"):
        s.add_argument("--" + name, type=Path, required=True)
    s.add_argument("--workers", type=int, required=True)
    a = parser.parse_args()
    cfg = json.loads(a.registration.read_text())
    if a.stage == "freeze":
        if (a.out / "frozen_lists.csv").exists() or (a.out / "historical_scores.parquet").exists():
            raise FileExistsError(
                "The prospective historical scores and lists are already frozen in this directory"
            )
        freeze(cfg, a.development, a.out)
    else:
        if not (a.frozen / "historical_scores.parquet").is_file() or not (a.frozen / "frozen_lists.csv").is_file():
            raise FileNotFoundError("Both historical scores and nominated lists must already be frozen")
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError(f"Prospective confirmation requires an empty output directory: {a.out}")
        a.out.mkdir(parents=True, exist_ok=True)
        with (a.out / "SCORING_STARTED").open("x") as log:
            log.write("Prospective England teammate confirmation, games 323–379.\n")
        sealed_cells(
            cfg, json.loads(a.league.read_text()), a.development, a.forecasts, a.blocks, a.processed, a.out
        )
        cfg = dict(cfg, windows={k: cfg["confirmation"][k] for k in ("early", "late")})
        evaluate(cfg, a.out, a.workers, a.development / "cutoff_confirmation.npz", a.frozen)
        confirmation_report(cfg, a.out, a.raw)
