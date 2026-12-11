"""The ball chain of a match: the on-ball records of both teams with their action classes and zones, and the
queries and targets of every half."""

import json
import mmap
import re

import numpy as np
import pandas as pd

from eventdata.schema import ACTION_OF, ACTIONS, DIRECTIONAL, on_ball


def study_matches(processed, n_matches):
    """Match identifiers numbered by kickoff (games 0, 1, ...)."""
    games = pd.read_parquet(processed / "matches.parquet").sort_values(["date", "kickoff", "match_id"])
    if len(games) != n_matches or not games.match_id.is_unique:
        raise ValueError(f"Expected {n_matches} matches, found {len(games)}")
    return games.match_id.to_numpy()


def pass_endpoints(raw_events, passes):
    """End points of the listed simple and hand passes, read from the raw event file."""
    wanted = dict(zip(passes.event_id, passes.match_id))
    ends = {}
    bad = []
    with raw_events.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for found in re.finditer(rb'"subEventId"\s*:\s*(?:81|85)\s*,\s*"id"\s*:\s*(\d+)\s*}', data):
            eid = int(found[1])
            if eid not in wanted:
                continue
            start = data.rfind(b'{"eventId"', 0, found.start())
            row = json.loads(data[start : found.end()])
            if row["matchId"] != wanted[eid] or row["id"] != eid or eid in ends:
                raise ValueError(f"Inconsistent source for pass {eid}")
            pos = row["positions"]
            if len(pos) != 2 or not all(k in pos[1] for k in ("x", "y")):
                bad.append((eid, row["matchId"], row["subEventName"], pos))
            else:
                ends[eid] = pos[1]["x"], pos[1]["y"]
    if bad or len(ends) != len(wanted):
        raise ValueError(f"Missing pass end points: {bad}; not found {sorted(wanted.keys() - ends.keys())}")
    return pd.DataFrame.from_dict(ends, orient="index", columns=["end_x", "end_y"])


def pass_direction(start, end):
    """Direction class of a pass from its displacement (u, v) in metres on a 105 x 68 m pitch, u towards the
    opponent's goal: stationary, forward, backward or lateral."""
    start = start.to_numpy(dtype=np.float64)
    end = end.to_numpy(dtype=np.float64)
    valid = ((start >= 0) & (start <= 100) & (end >= 0) & (end <= 100)).all(axis=1)
    if not valid.all():
        raise ValueError("Pass coordinates outside the pitch")
    u, v = ((end - start) * [105, 68]).T
    return np.select(
        [(u == 0) & (v == 0), u >= np.abs(v), -u >= np.abs(v)],
        [ACTIONS.index("simple_pass_stationary"), ACTIONS.index("simple_pass_forward"),
         ACTIONS.index("simple_pass_backward")],
        default=ACTIONS.index("simple_pass_lateral"),
    ).astype(np.int8)


def read_events(processed, raw_events, n_matches):
    """All records of the matches with game number, action class (-1 off the ball) and zone (-1 unknown)."""
    mids = study_matches(processed, n_matches)
    events = pd.read_parquet(processed / "events.parquet", filters=[("match_id", "in", mids.tolist())])
    events["game"] = events.match_id.map(dict(zip(mids, range(len(mids)))))
    events = events.sort_values(["game", "period", "sec", "event_id"]).reset_index(drop=True)
    events["player_id"] = events.player_id.fillna(0).astype(int)
    eligible = on_ball(events)
    keys = pd.MultiIndex.from_frame(events[["event_name", "sub_event_name"]])
    events["action"] = pd.Series(keys.map(ACTION_OF)).fillna(-1).astype(int)
    direct = events.event_name.eq("Pass") & events.sub_event_name.isin(DIRECTIONAL)
    passes = events.loc[direct]
    ends = pass_endpoints(raw_events, passes).loc[passes.event_id]
    events.loc[direct, "action"] = pass_direction(passes[["x", "y"]], ends[["end_x", "end_y"]])
    if not np.array_equal(eligible, events.action.ge(0)):
        raise ValueError(events.loc[eligible != events.action.ge(0), ["match_id", "event_id", "sub_event_name"]])
    xy = events[["x", "y"]].to_numpy()
    events["zone"] = np.where(events.xy_valid, np.minimum(xy * 3 / 100, 2).astype(int) @ [3, 1], -1)
    return events, mids


def query_groups(half, home, half_end):
    """Queries of a half: every distinct time of an on-ball record before half_end, with its reference team, the
    index of the unique next on-ball record (-1 when several share the next time or none follows), whether a next
    time is observed and the waiting time to it (or to half_end)."""
    on = np.flatnonzero((half.action.to_numpy() >= 0) & (half.sec.to_numpy() < half_end))
    times, starts, counts = np.unique(half.sec.to_numpy()[on], return_index=True, return_counts=True)
    if not len(times):
        raise ValueError("Half contains no on-ball records")
    teams = half.team_id.to_numpy()[on]
    low, high = np.minimum.reduceat(teams, starts), np.maximum.reduceat(teams, starts)
    reference = np.where(low == high, low, home)
    nxt = np.r_[on[starts[1:]], -1]
    observed = nxt >= 0
    unique = np.r_[counts[1:] == 1, False]
    target = np.where(unique, nxt, -1)
    waits = np.diff(np.r_[times, half_end])
    return times, reference, low == high, target, observed, waits, on, starts, counts
