"""Event table, player banks and query blocks of a league, with the checks of the written inputs.

Writes to --out: events.parquet, bank<cut>.npz, queries/<game>.npz and checks/ (coverage, interruptions before
restarts, subtype counts, input and bank checks).
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from blocks.banks import player_ids, position_groups, write_bank
from blocks.candidates import rosters
from blocks.chain import query_groups, read_events
from blocks.checks import bank_checks, check_blocks
from blocks.inputs import query_inputs
from blocks.time_bins import pairing_threshold, waiting_bounds
from blocks.visibility import confirmed_times, release, windows
from eventdata.tables import VOCAB
from training.io import save_npz, write_csv, write_json, write_parquet

# Inputs compared in the prefix and suffix checks.
INPUTS = ["roster", "valid", "member", "actor", "token", "strict", "area", "offset", "age", "rank", "context",
          "reference", "unique_team", "mem_action", "mem_zone", "mem_age", "mem_earlier", "window", "mem_event"]

COVERAGE = ["match", "period", "records", "first", "unique", "tied_records", "queries", "tied_queries", "censored",
            "ambiguous", "known_team_queries", "turnovers", "exposures"]


def materialize(events, pitch, subs, home, epsilon, half_end):
    """Query arrays of one match, its coverage rows and the interruptions before restart targets."""
    halves, reports, interrupt = [], [], []
    for p, h in events.groupby("period", sort=True):
        q, ref, unique, target, observed, wait, on, starts, counts = query_groups(h, home, half_end)
        t = h.sec.to_numpy()
        released, peer = release(h, epsilon)
        w = windows(t, q, released)
        ids = h.event_id.to_numpy()
        j = target.clip(min=0)
        other = peer[j]
        exposed = (target >= 0) & (other >= 0) & (np.abs(t[j] - t[other]) <= 2) & ((w == other[:, None]).any(1))
        if exposed.any():
            raise ValueError(f"Exposed target partners: {ids[j[exposed]]}")
        if ((w >= 0) & (released[w] > q[:, None])).any():
            raise ValueError("Visible before release")
        key = h.match_id.iloc[0], int(p)
        a = h.action.to_numpy()
        tm = h.team_id.to_numpy()
        disruptions = h.event_name.isin(["Foul", "Offside"]) | h.sub_event_name.eq("Ball out of the field")
        for row in np.flatnonzero((target >= 0) & np.isin(a[j], [13, 14, 15, 16])):
            for k in np.flatnonzero(disruptions & (t >= q[row]) & (t <= t[j[row]])):
                interrupt.append((*key, int(ids[k]), int(ids[j[row]]), q[row], t[k], t[j[row]], bool((w[row] == k).any())))
        first, unique_n = int(counts[0]), int((counts[1:] == 1).sum())
        tied_n = int(counts[1:][counts[1:] > 1].sum())
        assert first + unique_n + tied_n == len(on) and len(q) == unique_n + int((counts[1:] > 1).sum()) + 1
        assert len(np.unique(ids[target[target >= 0]])) == unique_n
        eligible = unique & (target >= 0)
        reports.append((*key, len(on), first, unique_n, tied_n, len(q), int((counts[1:] > 1).sum()), 1,
                        int((~unique).sum()), eligible.sum(), ((tm[j] != ref) & eligible).sum(), int(exposed.sum())))
        origin = h.index[0]
        halves.append(dict(sec=q, period=np.full(len(q), p), reference=ref, unique_team=unique,
                           target=np.where(target >= 0, target + origin, -1), wait=wait, observed=observed,
                           window=np.where(w >= 0, w + origin, -1), release=released,
                           confirmation=confirmed_times(h) + 10000 * p))
    cat = {k: np.concatenate([h[k] for h in halves]) for k in halves[0]}
    roster = rosters(events, cat["sec"], cat["period"], cat["release"], pitch, subs, home)
    x = query_inputs(events, cat["sec"], cat["period"], cat["reference"], cat["unique_team"], cat["window"], roster,
                     cat["confirmation"], home)
    j = cat["target"].clip(min=0)
    good = cat["target"] >= 0
    who = events.player_id.to_numpy()[j]
    tm = events.team_id.to_numpy()[j]
    hit = (roster == who[:, None]) & (roster > 0)
    slot = np.where(hit.any(1), hit.argmax(1), np.where(tm == home, 11, 23))
    xy = events[["x", "y"]].to_numpy()[j]
    xy = np.where((tm == cat["reference"])[:, None], xy, 100 - xy)
    zone = np.where(events.xy_valid.to_numpy()[j], np.minimum(xy * 3 / 100, 2).astype(int) @ [3, 1], -1)
    x.update({k: cat[k] for k in ("sec", "period", "observed", "wait")})
    x.update(slot=np.where(good, slot, -1), zone=np.where(good, zone, -1),
             action=np.where(good, events.action.to_numpy()[j], -1),
             target_id=np.where(good, events.event_id.to_numpy()[j], -1),
             target_xy=np.where((good & (zone >= 0))[:, None], xy, -1),
             match=np.full(len(j), events.match_id.iloc[0]), home=np.full(len(j), home))
    return x, reports, interrupt


def prefix_suffix(events, x, pitch, subs, home, epsilon, half_end):
    """At the middle query of each half, the inputs equal those built from the records up to the query only, and
    those built after reversing the later records. Returns the number of checks."""
    checks = 0
    for p in (0, 1):
        rows = np.flatnonzero(x["period"] == p)
        row = rows[len(rows) // 2]
        q = x["sec"][row]
        pre = (events.period < p) | ((events.period == p) & (events.sec <= q))
        xp = materialize(events.loc[pre].copy(), pitch, subs, home, epsilon, half_end)[0]
        for k in INPUTS:
            np.testing.assert_array_equal(x[k][row], xp[k][-1], err_msg=f"prefix/{p}/{k}")
        scrambled = events.copy()
        after = ~pre
        for k in ("team_id", "player_id", "x", "y", "action", "sub_event_name", "event_name", "xy_valid"):
            scrambled.loc[after, k] = events.loc[after, k].to_numpy()[::-1]
        xs = materialize(scrambled, pitch, subs, home, epsilon, half_end)[0]
        for k in INPUTS:
            np.testing.assert_array_equal(x[k][row], xs[k][row], err_msg=f"suffix/{p}/{k}")
        checks += 2
    return checks


def build_game(task):
    g, events, pitch, subs, home, epsilon, half_end, out, probe = task
    events = events.reset_index(drop=True)
    x, coverage, interrupt = materialize(events, pitch, subs, home, epsilon, half_end)
    checks = prefix_suffix(events, x, pitch, subs, home, epsilon, half_end) if probe else 0
    save_npz(out / "queries" / f"{g:03}.npz", **x)
    return coverage, interrupt, checks


def main(args):
    league = json.loads(args.league.read_text())
    task = json.loads(args.task.read_text())
    half_end = task["half_end_seconds"]
    events, mids = read_events(args.processed, args.raw / league["events"], league["matches"])

    unknown = sorted(set(events.sub_event_name) - set(VOCAB["sub_event_name"]))
    if unknown or not set(events.event_name) <= set(VOCAB["event_name"]):
        raise ValueError(f"Records with unregistered types: {unknown}, {sorted(set(events.event_name))}")
    # The time bins and the pairing threshold are derived from the league named in the task configuration; the
    # other leagues use the registered values.
    bins, pairing = task["time_bins"], task["pairing"]
    bounds, waits = bins["bounds_seconds"], None
    if league["name"] == bins["league"]:
        derived, waits = waiting_bounds(events, bins["derived_from_games"], half_end, bins["quantiles"])
        if derived != bounds:
            raise ValueError(f"Waiting-time bounds {derived} differ from the configuration")
    epsilon = pairing["epsilon_seconds"]
    if league["name"] == pairing["league"]:
        derived = pairing_threshold(events, pairing["calibration_games"], pairing["quantile"])
        if derived != epsilon:
            raise ValueError(f"Pairing threshold {derived} differs from the configuration")

    out = args.out
    write_parquet(out / "events.parquet", events, index=False)
    onpitch = pd.read_parquet(args.processed / "onpitch.parquet")
    ids = player_ids(events, onpitch)
    for cut in league["profile_cuts"]:
        group = position_groups(args.processed, args.raw / "entities/players.json", mids[:cut].tolist(), ids)
        write_bank(out / f"bank{cut}.npz", events, cut, ids, group)

    pitch = onpitch.groupby("match_id")
    subs = pd.read_parquet(args.processed / "substitutions.parquet")
    homes = pd.read_parquet(args.processed / "matches.parquet").set_index("match_id").home_team_id
    games = args.games if args.games else range(len(mids))
    tasks = ((g, events.loc[events.game == g], pitch.get_group(mids[g]), subs[subs.match_id == mids[g]],
              int(homes.loc[mids[g]]), epsilon, half_end, out, g in league["prefix_suffix_games"]) for g in games)
    summary, interruptions, probes = [], [], 0
    with ProcessPoolExecutor(args.workers) as pool:
        for g, (rows, inter, n) in zip(games, pool.map(build_game, tasks, chunksize=1)):
            summary.extend([(g, *row) for row in rows])
            interruptions.extend([(g, *row) for row in inter])
            probes += n

    checks = out / "checks"
    coverage = pd.DataFrame(summary, columns=["game", *COVERAGE])
    write_csv(checks / "coverage.csv", coverage, index=False)
    inter = pd.DataFrame(interruptions, columns=["game", "match", "period", "interruption_id", "target_id",
                                                 "anchor_sec", "interruption_sec", "target_sec", "visible"])
    write_parquet(checks / "restart_interruptions.parquet", inter, index=False)
    on = events[events.action.ge(0) & events.sec.lt(half_end)]
    write_csv(checks / "subtype_counts.csv", on.groupby(["event_name", "sub_event_name", "action"]).size()
              .rename("records").reset_index(), index=False)
    write_csv(checks / "bank_counts.csv", bank_checks(events, out, league["profile_cuts"]), index=False)
    inputs = check_blocks(events, out / "queries", games)
    write_json(checks / "audit.json", dict(
        games=len(list(games)),
        waiting_bounds=dict(bounds=bounds, waits=waits, league=bins["league"]),
        pairing_threshold=dict(seconds=epsilon, league=pairing["league"]),
        prefix_and_suffix_checks=probes,
        totals={k: int(v) for k, v in coverage[COVERAGE[2:]].sum().items()},
        restart_interruptions=dict(records=len(inter), visible=int(inter.visible.sum())),
        inputs=inputs,
    ))
    print("Built", len(list(games)), "games", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("league", "task", "processed", "raw", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--games", type=int, nargs="*", help="build these games only")
    main(p.parse_args())
