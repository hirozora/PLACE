"""Descriptive reconstruction, frozen lists, lineup demonstrations and the Arsenal case."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.ioe import unescape
from evaluation.ioe_edge_data import KEY, SIDE_LABELS, exposures
from evaluation.ioe_edge_stats import METHODS
from training.io import write_csv, write_json, write_text


def poisson_deviance(o, e):
    o, e = np.asarray(o), np.asarray(e)
    pos = o > 0
    if np.any(e[pos] <= 0):
        raise ValueError("Positive observations have zero expected count")
    return 2 * (e.sum() - o.sum() + np.sum(o[pos] * np.log(o[pos] / e[pos])))


def reconstruction(edges):
    rows = []
    for tag in ("early", "late"):
        for team, all_f in edges.groupby("team"):
            f = all_f[all_f[tag + "_n"] > 0]
            n, o = f[tag + "_n"], f[tag + "_actual"]
            base = n * (o.sum() / n.sum())
            null = poisson_deviance(o, base)
            for method in ("strength", "position", "position_side", "expected"):
                e = f[tag + "_" + method]
                dev = poisson_deviance(o, e)
                rows.append(
                    dict(
                        period=tag,
                        team=team,
                        reference=method,
                        opportunity_edges=len(f),
                        observed_zero=int((o == 0).sum()),
                        actual=int(o.sum()),
                        expected=e.sum(),
                        deviance=dev,
                        null_deviance=null,
                        explained=1 - dev / null if null else np.nan,
                    )
                )
    return pd.DataFrame(rows)


def entity_names(raw):
    names = {
        p["wyId"]: unescape(p["shortName"]) for p in json.loads((raw / "entities" / "players.json").read_text())
    }
    teams = {p["wyId"]: unescape(p["name"]) for p in json.loads((raw / "entities" / "teams.json").read_text())}
    return names, teams


def label(f, names, teams):
    f = f.copy()
    for k in ("h", "j"):
        if k in f:
            f[k + "_name"] = f[k].map(names)
            if f[k + "_name"].isna().any():
                raise ValueError("Player identifier missing from entity table")
    if "team" in f:
        f["team_name"] = f.team.map(teams)
        if f.team_name.isna().any():
            raise ValueError("Team identifier missing from entity table")
    return f


def list_outcomes(lists, edges, minimum):
    f = lists.merge(edges, on=KEY, validate="m:1")
    f["late_excess"] = f.late_actual - f.late_expected
    f["late_interaction"] = f.late_actual - f.late_margin
    f["late_status"] = np.select(
        [f.late_n == 0, f.late_n < minimum], ["no opportunity", "low exposure"], default="evaluable"
    )
    f["interaction_status"] = np.select(
        [f.late_n == 0, ~f.late_identifiable, f.late_n < minimum],
        ["no opportunity", "not identifiable", "identifiable with low exposure"],
        default="identifiable",
    )
    f["positive_total"] = (f.late_excess > 0).where(f.late_n > 0)
    f["positive_interaction"] = (f.late_interaction > 0).where((f.late_n > 0) & f.late_identifiable)
    team_rows = []
    for (method, team), z in f.groupby(["method", "team"]):
        obs = z[z.late_n > 0]
        identifiable = obs[obs.late_identifiable]
        n = obs.late_n.sum()
        excess = obs.late_excess.sum()
        team_rows.append(
            dict(
                method=method,
                team=int(team),
                selected=len(z),
                evaluable=len(obs),
                low_exposure=int((obs.late_n < minimum).sum()),
                actual=int(obs.late_actual.sum()),
                expected=obs.late_expected.sum(),
                late_n=int(n),
                excess=excess,
                total_rate=100 * excess / n if n else np.nan,
                positive_edges=int((obs.late_excess > 0).sum()),
                identifiable_edges=len(identifiable),
                positive_interactions=int((identifiable.late_interaction > 0).sum()),
                interaction_rate=(
                    100 * identifiable.late_interaction.sum() / identifiable.late_n.sum()
                    if len(identifiable)
                    else np.nan
                ),
            )
        )
    return f, pd.DataFrame(team_rows)


def lineup_demonstration(edges, pitch, subs, later, stop, cfg):
    """Only the named starters and frozen early scores enter the selection for a game."""
    ix = pd.MultiIndex.from_frame(pitch[["match_id", "h"]])
    incoming = pd.MultiIndex.from_frame(subs[["match_id", "player_in"]])
    start = pitch[(pitch.start == 0) & ~ix.isin(incoming) & pitch.game.between(later, stop - 1)]
    cols = [*KEY, "early_n", "early_eb_per90"]
    rank = edges.loc[
        (edges.early_n >= cfg["minimum_opportunities"]) & edges.early_eb_per90.notna(), cols
    ].sort_values(["team", "early_eb_per90", "early_n", "h", "j"], ascending=[True, False, False, True, True])
    out = []
    for (game, team), side in start.groupby(["game", "team"]):
        players = side.h.unique()
        if len(players) != 11:
            raise ValueError(f"Starting XI {game}/{team}: {len(players)}")
        use = rank[(rank.team == team) & rank.h.isin(players) & rank.j.isin(players)].head(cfg["top_k"]).copy()
        use.insert(0, "game", game)
        use["rank"] = np.arange(1, len(use) + 1)
        out.append(use)
    return pd.concat(out, ignore_index=True)


def arsenal_case(ledger, manifest, pitch, cfg):
    team, p = cfg["team"], cfg["player"]
    cutoff = pd.to_datetime([cfg["transition_start"], cfg["transition_end"]], utc=True)
    dates = pd.to_datetime([m["kickoff"] for m in manifest], unit="s", utc=True)
    periods = np.array(["before January", "January", "February onward"])
    window = np.searchsorted(cutoff.asi8, dates.asi8, side="right")
    club = pitch[pitch.team == team].copy()
    club["phase"] = window[club.game.to_numpy()]
    partners = sorted(set(club.h) - {p})
    appeared = club.groupby(["phase", "h"]).size()
    part = ledger[(ledger.team == team) & ((ledger.h == p) | (ledger.j == p))].copy()
    part["phase"] = window[part.game.to_numpy()]
    by = part.groupby(["phase", "h", "j"])[["n", "actual", "expected", "minutes"]].sum()
    rows = []
    for j in partners:
        before, after = (0, j) in appeared, (2, j) in appeared
        status = (
            "both windows"
            if before and after
            else "before only" if before else "after only" if after else "January only"
        )
        for a, b in [(p, j), (j, p)]:
            for k, period in enumerate(periods):
                key = (k, a, b)
                n, o, e, m = by.loc[key].to_numpy() if key in by.index else np.zeros(4)
                rows.append(
                    dict(
                        phase=period,
                        team=team,
                        h=a,
                        j=b,
                        partner=j,
                        partner_appearances=status,
                        minutes=m,
                        n=int(n),
                        actual=int(o),
                        expected=e,
                        excess=o - e if n else np.nan,
                        per100=100 * (o - e) / n if n else np.nan,
                    )
                )
    return pd.DataFrame(rows)


def fnum(value, digits=3):
    return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def estimate(d):
    return fnum(d["point"]) + (" [" + ", ".join(fnum(v) for v in d["ci"]) + "]" if d["ci"] else " [undefined]")


def markdown(cfg, s, net, list_teams, case, names):
    m, c, primary = s["metrics"], s["coverage"], s["primary"]
    result = lambda v: "passed" if v else "did not pass"
    t = s["permutation"]
    lines = [
        "# Directed teammate connections over expected",
        "", "## Configuration", "",
        "A connection occurs when a named teammate performs the next recorded on-ball action after a unique named source. "
        "The source may have completed any on-ball action. The reference assigns probability across all named players on both teams.",
        "",
        f"England games 88–205 were used to score and freeze the lines. Games 206–322 measured their recurrence. "
        f"{c['both']:,} directed club–player pairs had at least {cfg['minimum_opportunities']} opportunities in each period. "
        f"{c['interaction_both']:,} of them had identifiable interactions in both periods.",
        "",
        "## Results", "", "### Primary tests",
        "",
        "| Endpoint | Estimate [95% interval] | One-sided permutation p |",
        "|---|---:|---:|",
        f"| Persistence of total excess | {estimate(m['eb_total'])} | {fnum(t['eb_total']['p_one_sided'],5)} |",
        f"| Persistence of flank-adjusted interaction | {estimate(m['eb_interaction'])} | {fnum(t['eb_interaction']['p_one_sided'],5)} |",
        f"| Frozen interaction list, later excess per 100 | {estimate(m['top3'])} | — |",
        "",
        "Both correlations must be positive and pass a one-sided permutation test at 0.025 within club, cutoff receiver group and relative flank. "
        "The second test requires the 2.5th percentile of the whole-match bootstrap for later interaction on the early top three to exceed zero. Clubs receive equal weight.",
        "",
        f"The cutoff supplied {c['early_edges']:,} eligible pairs and {c['primary_list']} nominated lines. "
        f"In the evaluation period {c['primary_list_no_exposure']} nominated lines had no opportunity and "
        f"{c['primary_list_low_exposure']} had 1–{cfg['minimum_opportunities']-1} opportunities. "
        f"{c['primary_list_unidentifiable_with_exposure']} exposed lines lacked identifiable later interactions. "
        f"{c['primary_teams']} clubs contributed to the frozen-list estimate.",
        "",
        "The interaction compares observed counts with contextual expectations adjusted to reproduce each source's counts to each "
        "destination position group and relative flank, and each recipient's total. The two periods use their own margins. Cells fixed by these margins "
        "supply no identifiable pair interaction. Correlation intervals use the stratified delete-one-match jackknife on Fisher z. "
        "The list interval uses 10,000 later match resamples with nominations fixed and marginal expectations refitted.",
        "",
        "### Which historical score predicts the same later contextual excess?",
        "",
        "| Early score | Shrunken correlation | Without shrinkage | Paired difference, shrunken PLACE minus score |",
        "|---|---:|---:|---:|",
    ]
    for key, title in [
        ("total", "Contextual excess (PLACE)"),
        ("raw", "Observed frequency"),
        ("strength", "Strength residual"),
        ("position", "Position residual"),
        ("position_side", "Position and flank residual"),
    ]:
        delta = "—" if key == "total" else estimate(s["paired_differences"]["eb_total_minus_eb_" + key])
        lines.append(f"| {title} | {estimate(m['eb_'+key])} | {estimate(m['unshrunk_'+key])} | {delta} |")
    lines += [
        "",
        "The common later target is the observed contextual excess per 100 opportunities. The interaction test above uses its own "
        "margin-adjusted target. Comparator differences and all comparator lists are descriptive.",
        "",
        "### Reconstruction of the observed networks",
        "",
        "| Period | Directed strengths | Position groups | Position and flank | PLACE |",
        "|---|---:|---:|---:|---:|",
    ]
    for period, z in net.groupby("period", sort=False):
        avg = z.groupby("reference").explained.mean()
        lines.append(
            f"| {period.capitalize()} | {avg.strength:.3f} | {avg.position:.3f} | {avg.position_side:.3f} | {avg.expected:.3f} |"
        )
    lines += [
        "",
        "Entries are mean team fractions of Poisson deviance explained relative to a constant rate per opportunity. "
        "The strength reference conditions on realized outgoing and incoming counts in the same period. The position prior "
        "was fitted on games 0–87. Every exposed zero-count line enters the calculation.",
        "",
        "### What the lists captured",
        "",
        "| Frozen ranking | Lines with exposure | Positive total lines | Clubs with a positive total | Actual later connections | Mean team excess per 100 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, z in list_teams.groupby("method"):
        valid = z.total_rate.notna()
        lines.append(
            f"| {method} | {z.evaluable.sum()}/{z.selected.sum()} | {z.positive_edges.sum()}/{z.evaluable.sum()} | "
            f"{(z.total_rate>0).sum()}/{valid.sum()} | {z.actual.sum():,} | {fnum(z.total_rate.mean())} |"
        )
    inter = list_teams[list_teams.method == "interaction"]
    lines += [
        "",
        f"On the interaction-ranked list {inter.positive_interactions.sum()}/{inter.identifiable_edges.sum()} identifiable lines "
        f"had positive later interaction. The equal-team interaction rate was {fnum(inter.interaction_rate.mean())} per 100 opportunities.",
        "",
        f"Of the {s['total_list_side']['lines']} lines ranked highest by total excess, {s['total_list_side']['same']} linked two players on the same flank at the cutoff.",
        "",
        "### Arsenal and Mesut Özil",
        "",
        "Both directions are recorded separately. January is the transition month. The examples cover three partners involved "
        "in winter transfers and the two continuing partners with the most pre-January opportunities across both directions. Each cell gives observed / expected and the excess per 100 source opportunities. "
        "The full table includes the remaining partners, opportunities and shared minutes.",
        "",
        "| Line | Before January | January | February through game 322 |",
        "|---|---:|---:|---:|",
    ]
    continuing = (
        case[(case.phase == "before January") & (case.partner_appearances == "both windows")]
        .groupby("partner")
        .n.sum()
        .nlargest(2)
        .index
    )
    for partner in [3361, 105338, 25867, *continuing]:
        for src, dst in [(cfg["case"]["player"], partner), (partner, cfg["case"]["player"])]:
            sub = case[(case.h == src) & (case.j == dst)].set_index("phase")
            vals = []
            for ph in ("before January", "January", "February onward"):
                row = sub.loc[ph]
                vals.append(
                    f"{int(row.actual)} / {row.expected:.1f} ({row.per100:+.2f}, {row.flank})"
                    if row.n > 0
                    else "no opportunity"
                )
            lines.append("| " + names[src] + " → " + names[dst] + " | " + " | ".join(vals) + " |")
    lines += [
        "",
        "A route with zero source opportunities has an undefined rate. "
        "Exposure and rates are reported separately for each direction.",
        "",
        "### Numerical files", "",
        "- [Connection protocol](../../docs/PROTOCOL.md#teammate-connections) and [report settings](../../configs/reports/ioe_edges.json)",
        "- [Period counts, opportunities, margins and scores](period_edges.parquet) and [match-level lines](match_edges.parquet)",
        "- [Frozen lists with later outcomes](shortlists.csv), [team summaries](list_teams.csv) and [starting-XI examples](starting_xi.csv)",
        "- [Arsenal routes](arsenal_ozil.csv), [team reconstructions](network_reconstruction.csv) and [within-team statistics](team_statistics.csv)",
        "- [Numerical results](summary.json), [whole-match draws](bootstrap.parquet) and [source conservation](audit.json)",
        "",
    ]
    lines += ["## Conclusions", "",
              f"The persistence test {result(primary['persistence'])}. The frozen-list test {result(primary['shortlist'])}. "
              f"The later equal-club mean interaction excess was {estimate(m['top3'])} per 100 source opportunities.", ""]
    return "\n".join(lines)


def report(cfg, league, processed, raw, out):
    s = json.loads((out / "summary.json").read_text())
    edges = pd.read_parquet(out / "period_edges.parquet")
    lists = pd.read_csv(out / "frozen_lists.csv")
    ledger = pd.read_parquet(out / "match_edges.parquet")
    net = reconstruction(edges)
    start, cut = cfg["windows"]["early"]
    _, stop = cfg["windows"]["late"]
    manifest = json.loads(Path(league["manifest"]).read_text())
    _, pitch = exposures(processed, manifest, start, stop)
    subs = pd.read_parquet(processed / "substitutions.parquet", columns=["match_id", "player_in"])
    names, teams = entity_names(raw)
    outcomes, by_team = list_outcomes(lists, edges, cfg["minimum_opportunities"])
    np.testing.assert_allclose(
        by_team.loc[by_team.method == "interaction", "interaction_rate"].mean(), s["metrics"]["top3"]["point"]
    )
    lineup = lineup_demonstration(edges, pitch, subs, cut, stop, cfg)
    lineup = lineup.merge(
        ledger[["game", *KEY, "minutes", "n", "actual", "expected"]], on=["game", *KEY], how="left", validate="1:1"
    )
    if lineup.minutes.isna().any():
        raise ValueError("Starting players missing match exposure")
    case = arsenal_case(ledger, manifest, pitch, cfg["case"])
    cells = pd.read_parquet(out / "match_cells.parquet", columns=["game", *KEY, "side", "n"])
    dates = pd.to_datetime([m["kickoff"] for m in manifest], unit="s", utc=True)
    bounds = pd.to_datetime([cfg["case"]["transition_start"], cfg["case"]["transition_end"]], utc=True)
    cells["phase"] = np.array(["before January", "January", "February onward"])[
        np.searchsorted(bounds.asi8, dates.asi8, side="right")[cells.game]
    ]
    flank = cells.groupby(["phase", *KEY]).side.agg(lambda x: " / ".join(SIDE_LABELS[np.unique(x)]))
    case = case.merge(flank.rename("flank"), on=["phase", *KEY], how="left", validate="1:1")
    s["total_list_side"] = {
        "lines": int((outcomes.method == "total").sum()),
        "same": int(((outcomes.method == "total") & (outcomes.cutoff_side == 0)).sum()),
    }
    write_json(out / "summary.json", s)
    for n, d in [
        ("network_reconstruction", net),
        ("shortlists", outcomes),
        ("list_teams", by_team),
        ("starting_xi", lineup),
        ("arsenal_ozil", case),
    ]:
        write_csv(out / (n + ".csv"), label(d, names, teams), index=False)
    write_text(out / "RESULTS.md", markdown(cfg, s, net, by_team, case, names))
