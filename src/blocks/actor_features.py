"""Query-time features of every candidate for the actor baselines: position group, recency, distance to the ball,
transitions from the anchor players and zone shares, from the earlier matches and the match so far."""

import numpy as np
import pandas as pd

from eventdata.tables import VOCAB
from training.io import save_npz


def edges(events):
    """Consecutive pairs of single on-ball records in a half: the earlier record's player passes to the later one's."""
    b = events.loc[events.action.ge(0)].sort_values(["game", "period", "sec", "event_id"]).copy()
    g = b.groupby(["game", "period"])
    unique = b.groupby(["game", "period", "sec"]).event_id.transform("size").eq(1)
    b["prev"] = g.player_id.shift()
    last = unique.groupby([b.game, b.period]).shift().eq(True)
    return b.loc[unique & last & b.prev.gt(0) & b.player_id.gt(0)]


def historical(events, moves, pitch, ids, group, shrink):
    """Long-term statistics before a cut: mean location of every player, player-to-player transition log-rates,
    group-to-group transition log-rates and zone shares of the on-ball records while on the pitch."""
    early = events.loc[(events.action >= 0) & events.xy_valid]
    n = len(ids)

    def index(values):
        return np.searchsorted(ids, values)

    players = index(early.player_id)
    valid = early.player_id.to_numpy() > 0
    count = np.bincount(players[valid], minlength=n)
    xy = early[["x", "y"]].to_numpy() * [1.05, 0.68]
    sums = np.zeros((n, 2))
    np.add.at(sums, players[valid], xy[valid])
    by_group = np.zeros((8, 2))
    np.add.at(by_group, group, sums)
    gn = np.bincount(group, weights=count, minlength=8)
    means = np.divide(by_group, gn[:, None], out=np.tile(xy[valid].mean(0), (8, 1)), where=gn[:, None] > 0)
    mean = np.divide(sums, count[:, None], out=means[group].copy(), where=count[:, None] > 0)
    c = np.zeros((n, n))
    np.add.at(c, (index(moves.prev), index(moves.player_id)), 1)
    gc = np.ones((8, 8))
    src, dst = np.nonzero(c)
    np.add.at(gc, (group[src], group[dst]), c[src, dst])
    role = gc / gc.sum(1, keepdims=True)
    prior = role[group[:, None], group[None, :]]
    trans = np.log((c + shrink["transition"] * prior) / (c.sum(1, keepdims=True) + shrink["transition"]))
    num, den = np.zeros((n, 9)), np.zeros((n, 9))
    zone = np.minimum(early[["x", "y"]].to_numpy() * 3 / 100, 2).astype(int) @ [3, 1]
    np.add.at(num, (players[valid], zone[valid]), 1)
    for key, h in early.assign(z=zone).groupby(["match_id", "team_id"]):
        for p in pitch.get_group(key).itertuples():
            last = np.minimum(h.sec / 60, 45) + 45 * h.period
            on = (last >= p.start) & (last < p.end)
            den[index(p.player_id)] += np.bincount(h.z[on], minlength=9)
    gn, gd = np.zeros((8, 9)), np.zeros((8, 9))
    np.add.at(gn, group, num)
    np.add.at(gd, group, den)
    share = (num + shrink["zone_share"] * ((gn + 1) / (gd + 11))[group]) / (den + shrink["zone_share"])
    return mean, trans, np.log(role), share


def recency_categories(actor, roster):
    """Category 1-6 of every slot by the rank of its latest window record (6 for rank 6 or later), 7 without one."""
    hit = (actor[:, None, :] == roster[:, :, None]) & (roster[:, :, None] > 0)
    last = np.where(hit.any(2), 31 - np.argmax(hit[:, :, ::-1], axis=2), -1)
    order = np.argsort(-last, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(1, roster.shape[1] + 1)[None].repeat(len(roster), 0), axis=1)
    return np.where(last >= 0, np.minimum(rank, 6), 7)


QUERY_FIELDS = ["roster", "valid", "sec", "period", "reference", "home", "member", "window", "actor", "rank", "token",
                "area", "age", "context", "action", "slot", "zone", "target_id", "unique_team"]


def actor_game(task):
    game, folder, out, e, moves, ids, group, mean, trans, role, share, shrink = task
    e = e.reset_index(drop=True)
    with np.load(folder / f"{game:03}.npz") as f:
        d = {k: f[k] for k in QUERY_FIELDS}
    roster = d["roster"]
    r = np.searchsorted(ids, roster)
    t = e.sec.to_numpy()
    period = e.period.to_numpy()
    stamp = period * 10000 + t
    xy = e[["x", "y"]].to_numpy() * [1.05, 0.68]
    xy[~e.xy_valid.to_numpy()] = np.nan
    team = e.team_id.to_numpy()
    person = np.searchsorted(ids, e.player_id.to_numpy())
    code = pd.Index(VOCAB["sub_event_name"]).get_indexer(e.sub_event_name) + 1
    on = np.flatnonzero(e.action.to_numpy() >= 0)
    stamp_on = stamp[on]
    query = d["period"] * 10000 + d["sec"]
    start, stop = np.searchsorted(stamp_on, query, "left"), np.searchsorted(stamp_on, query, "right")
    opposite = (np.arange(24)[None, :] >= 12) ^ (d["reference"] != d["home"])[:, None]
    role_code = group[r].copy()
    role_code[:, [11, 23]] = 8
    hit = (roster[:, :, None] == d["actor"][:, None, :]) & (roster[:, :, None] > 0)
    loc = np.where(hit.any(2), 31 - np.argmax(hit[:, :, ::-1], axis=2), 0)
    row = np.arange(len(roster))[:, None]
    shape = roster.shape
    fields = dict(
        group=role_code + 9 * opposite,
        recency=recency_categories(d["actor"], roster),
        win_type=np.where(hit.any(2), d["token"][row, loc], 0),
        win_zone=np.where(hit.any(2), d["area"][row, loc], 9),
        win_age=np.where(hit.any(2), np.log1p(d["age"][row, loc]), 0),
        win_n=hit.sum(2),
        cont=d["member"],
        half=np.broadcast_to(d["period"][:, None], shape),
        clock=np.broadcast_to(d["context"][:, 1, None], shape),
        run=np.broadcast_to(d["context"][:, 2, None], shape),
        ambiguous=np.broadcast_to(~d["unique_team"][:, None], shape),
    )
    for z in range(9):
        fields[f"share{z}"] = share[r, np.where(opposite, 8 - z, z)]
    for key in ("dL", "dM", "dLast", "last_age", "seen", "move_count", "move_share", "move_long", "move_role",
                "anchor_type", "anchor_zone"):
        fields[key] = np.zeros(shape, np.float32)
    length = max(float(t[period == 0].max()), 2700.0)
    physical = t + length * period
    event_time = moves.period.to_numpy() * 10000 + moves.sec.to_numpy()
    edge_src = np.searchsorted(ids, moves.prev.to_numpy())
    edge_dst = np.searchsorted(ids, moves.player_id.to_numpy())
    sums = np.zeros((len(ids), 2))
    count = np.zeros(len(ids))
    latest = np.full((len(ids), 2), np.nan)
    when = np.zeros(len(ids))
    dyad = np.zeros((len(ids), len(ids)), np.int32)
    totals = np.zeros(len(ids), np.int32)
    iedge = 0
    pos = 0
    for n in range(len(query)):
        while pos < stop[n]:
            j = on[pos]
            p = person[j]
            if p and np.isfinite(xy[j]).all():
                sums[p] += xy[j]
                count[p] += 1
                latest[p] = xy[j]
                when[p] = physical[j]
            pos += 1
        while iedge < len(event_time) and event_time[iedge] <= query[n]:
            a, b = edge_src[iedge], edge_dst[iedge]
            dyad[a, b] += 1
            totals[a] += 1
            iedge += 1
        anchors = on[start[n] : stop[n]]
        players = np.unique(person[anchors])
        players = players[players > 0]
        ref = d["reference"][n]
        points = np.where((team[anchors] != ref)[:, None], [105, 68] - xy[anchors], xy[anchors])
        known = np.isfinite(points).all(1)
        ball = points[known].mean(0) if known.any() else np.full(2, np.nan)
        fields["anchor_type"][n] = (
            code[anchors[0]] if np.all(code[anchors] == code[anchors[0]]) else len(VOCAB["sub_event_name"]) + 1
        )
        fields["anchor_zone"][n] = int(np.minimum(ball / [105, 68] * 3, 2).astype(int) @ [3, 1]) if known.any() else 9
        ri = r[n]
        avg = (sums[ri] + shrink["mean_position"] * mean[ri]) / (count[ri, None] + shrink["mean_position"])
        for key, where in (("dL", mean[ri]), ("dM", avg), ("dLast", latest[ri])):
            rel = np.where(opposite[n, :, None], [105, 68] - where, where)
            fields[key][n] = np.where(ri > 0, np.linalg.norm(rel - ball, axis=1), np.nan)
        fields["seen"][n] = count[ri] > 0
        fields["last_age"][n] = np.where(
            count[ri] > 0, np.log1p(np.maximum(0, d["sec"][n] + length * d["period"][n] - when[ri])), 0
        )
        if len(players):
            pair = dyad[np.ix_(players, ri)]
            fields["move_count"][n] = np.log1p(pair).mean(0)
            fields["move_share"][n] = (pair / totals[players, None].clip(min=1)).mean(0)
            fields["move_long"][n] = trans[np.ix_(players, ri)].mean(0)
            fields["move_role"][n] = role[np.ix_(group[players], group[ri])].mean(0)
    save_npz(
        out / f"{game:03}.npz",
        **{k: v.astype(np.float32) for k, v in fields.items()},
        valid=d["valid"],
        team=d["reference"],
        other=np.isin(d["slot"], [11, 23]),
        **{k: d[k] for k in ["slot", "action", "zone", "period", "sec", "target_id"]},
    )
    return game
