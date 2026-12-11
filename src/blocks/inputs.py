"""Inputs of every query: the window records, the candidates and their own recent on-ball events."""

import numpy as np
import pandas as pd

from eventdata.tables import VOCAB

# Per-query keys and targets that every forecast file carries.
META = ("match", "period", "sec", "action", "slot", "zone", "target_id", "wait", "observed")


def query_inputs(events, q, periods, reference, unique_team, window, roster, confirmation, home):
    """Arrays of the queries of one match.

    Locations are mirrored for records of the team other than the reference team. A pass direction enters only
    after its confirmation. The own history of a candidate holds the candidate's last 32 on-ball records.
    """
    person, team, sec, per, act = [events[k].to_numpy() for k in ("player_id", "team_id", "sec", "period", "action")]
    stamp = sec + per * 10000
    query = q + periods * 10000
    w = window
    valid = w >= 0
    sub = pd.Index(VOCAB["sub_event_name"]).get_indexer(events.sub_event_name)
    if (sub < 0).any():
        raise ValueError(f"Unknown input subtype: {events.sub_event_name[sub < 0].unique()}")
    rel = team[w] != reference[:, None]
    xy = events[["x", "y"]].to_numpy()[w]
    xy = np.where(rel[..., None], 100 - xy, xy)
    xyok = events.xy_valid.to_numpy()[w] & valid
    area = np.where(xyok, np.minimum(xy * 3 / 100, 2).astype(int) @ [3, 1], 9)
    directed = np.isin(act, [0, 10, 11, 12])
    direction = np.select([act == 0, act == 10, act == 11, act == 12], [1, 2, 3, 4], default=0)
    strict = np.where(valid & (confirmation[w] <= query[:, None]), direction[w], 0)
    rank = valid & (np.arange(32) == 0)
    rank[:, 1:] |= valid[:, 1:] & (~valid[:, :-1] | (sec[w[:, 1:]] != sec[w[:, :-1]]))
    on = valid & (act[w] >= 0)
    latest = (sec[w] == q[:, None]) & on
    # Consecutive on-ball records of one team; a time group with both teams resets the run.
    prior_period = -1
    last_team = -1
    length = 0
    by_time = events.loc[events.action.ge(0)].groupby(["period", "sec"], sort=True).team_id
    grouped = by_time.agg(["min", "max", "size"])
    run_at = {}
    for (period, t), lo, hi, count in grouped.itertuples(name=None):
        length = 0 if lo != hi else (count + length if period == prior_period and lo == last_team else count)
        last_team = lo if lo == hi else -1
        prior_period = period
        run_at[period, t] = length
    run = np.array([run_at[p, t] for p, t in zip(periods, q)])
    rvalid = roster > 0
    rvalid[:, [11, 23]] = True
    actor = np.where(valid, person[w], 0)
    member = (latest[:, :, None] & (actor[:, :, None] == roster[:, None, :]) & (roster[:, None, :] > 0)).any(1)
    for side in range(2):
        positions = slice(12 * side, 12 * side + 11)
        known = (actor[:, :, None] == roster[:, None, positions]) & (actor[:, :, None] > 0)
        side_event = (team[w] == home) if side == 0 else (team[w] != home)
        member[:, 12 * side + 11] = (latest & side_event & ~known.any(-1)).any(1)
    # Query-local event indices; negative indices are masked before a value enters the model.
    mem = np.full((len(q), 24, 32), -1, np.int16)
    for pid in np.unique(roster[roster > 0]):
        rows, slots = np.where(roster == pid)
        ix = np.flatnonzero((person == pid) & (act >= 0))
        if len(ix):
            loc = np.searchsorted(stamp[ix], query[rows], side="right")[:, None] - np.arange(32, 0, -1)
            mem[rows, slots] = np.where(loc >= 0, ix[loc.clip(min=0)], -1)
    has = mem >= 0
    mx = events[["x", "y"]].to_numpy()[mem]
    mx = np.where((team[mem] != reference[:, None, None])[..., None], 100 - mx, mx)
    mz = np.where(has & events.xy_valid.to_numpy()[mem], np.minimum(mx * 3 / 100, 2).astype(int) @ [3, 1], -1)
    ma = np.where(has, act[mem], -1)
    ma = np.where(has & directed[mem] & (confirmation[mem] > query[:, None, None]), 18, ma)
    # Elapsed time across the half-time break uses the length of the completed first half.
    half_end = max(2700.0, float(sec[per == 0].max()))
    age = q[:, None, None] - sec[mem] + (periods[:, None, None] - per[mem]) * half_end
    return dict(
        roster=roster,
        valid=rvalid,
        member=member,
        window=w.astype(np.int16),
        actor=actor.astype(np.int32),
        token=np.where(valid, 1 + sub[w] + len(VOCAB["sub_event_name"]) * rel, 0).astype(np.uint8),
        area=area.astype(np.uint8),
        offset=np.where(xyok[..., None], xy * 3 / 100 - np.minimum((xy * 3 / 100).astype(int), 2) - 0.5, 0).astype(
            np.float16
        ),
        age=np.where(valid, q[:, None] - sec[w], 0).astype(np.float32),
        rank=rank.cumsum(1).astype(np.uint8),
        strict=strict.astype(np.uint8),
        context=np.column_stack([periods, (periods * 2700 + q) / 5400, run / 32, unique_team]).astype(np.float32),
        mem_action=ma.astype(np.int8),
        mem_zone=mz.astype(np.int8),
        mem_age=np.where(has, age, 0).astype(np.float16),
        mem_earlier=(has & (per[mem] != periods[:, None, None])),
        mem_event=mem,
        reference=reference,
        unique_team=unique_team,
    )
