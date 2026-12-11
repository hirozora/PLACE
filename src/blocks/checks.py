"""Checks of the written query blocks against the event table: pass directions, interruptions before restarts and
the counts of the player banks."""

from collections import Counter

import numpy as np
import pandas as pd


def direction_checks(e, d, check):
    """Every pass direction in the window and in the candidates' own records is visible only once confirmed."""
    t = e.sec.to_numpy()
    period = e.period.to_numpy()
    action = e.action.to_numpy()
    directional = e.sub_event_name.isin(["Hand pass", "Simple pass"]).to_numpy()
    confirm = e.event_name.isin(["Pass", "Shot"]) | e.sub_event_name.eq("Touch")
    q, pp, w, mem, ma, strict = (d[k] for k in ("sec", "period", "window", "mem_event", "mem_action", "strict"))
    latest = np.full(len(q), -np.inf)
    for half in (0, 1):
        earlier = pp > half
        stamps = np.r_[-np.inf, np.unique(t[(period == half) & confirm])]
        rows = pp == half
        latest[rows] = stamps[np.searchsorted(stamps, q[rows], side="right") - 1] + 10000 * half
        # A direction from an earlier half must have been confirmed within that half.
        mperiod = period[mem]
        lasttime = np.where(mperiod == pp[:, None, None], latest[:, None, None], stamps[-1] + 10000 * half)
        scope = (mem >= 0) & directional[mem] & (mperiod == half) & (rows | earlier)[:, None, None]
        visible = lasttime > (t[mem] + mperiod * 10000)
        expected = np.where(visible, action[mem], 18)
        np.testing.assert_array_equal(ma[scope], expected[scope])
    confirmed = (w >= 0) & directional[w] & (latest[:, None] > (t[w] + period[w] * 10000))
    direction = np.select([action == 0, action == 10, action == 11, action == 12], [1, 2, 3, 4], default=0)
    np.testing.assert_array_equal(strict, np.where(confirmed, direction[w], 0))
    check["queries"] += len(q)
    check["anchor_pass_records"] += int(((w >= 0) & directional[w] & (t[w] == q[:, None])).sum())
    check["memory_direction_records"] += int(((mem >= 0) & directional[mem]).sum())


def interruption_checks(game, e, check, cases):
    """Fouls, offsides and balls out of play between two on-ball records, and those visible at the earlier one."""
    for p, h in e.sort_values(["period", "sec", "seq"]).groupby("period"):
        ids = h.event_id.to_numpy()
        sec = h.sec.to_numpy()
        acts = h.action.to_numpy()
        on = np.flatnonzero(acts >= 0)
        interruption = h.event_name.isin(["Offside", "Foul"]) | h.sub_event_name.eq("Ball out of the field")
        ix = np.flatnonzero(interruption)
        j = np.searchsorted(on, ix)
        have = (j > 0) & (j < len(on))
        check["interruptions"] += len(ix)
        ix = ix[have]
        j = j[have]
        prev = on[j - 1]
        nxt = on[j]
        restart = np.isin(acts[nxt], [13, 14, 15, 16])
        check["between_two_on_ball_records"] += len(ix)
        check["followed_by_restart"] += int(restart.sum())
        check["visible_at_preceding_record"] += int((sec[ix] <= sec[prev]).sum())
        check["visible_at_preceding_record_before_restart"] += int((restart & (sec[ix] <= sec[prev])).sum())
        for k in np.flatnonzero(sec[ix] <= sec[prev]):
            cases.append(dict(game=int(game), match=int(h.match_id.iloc[0]), period=int(p),
                              anchor_id=int(ids[prev[k]]), anchor_sec=float(sec[prev[k]]),
                              interruption_id=int(ids[ix[k]]), interruption_sec=float(sec[ix[k]]),
                              next_id=int(ids[nxt[k]]), next_type=str(h.sub_event_name.iloc[nxt[k]])))


def bank_checks(events, out, cuts):
    """The counts of every bank equal a recount of the event table."""
    rows = []
    for cut in cuts:
        prior = events.loc[(events.game < cut) & events.action.ge(0)]
        known = prior.loc[prior.xy_valid & prior.player_id.gt(0)]
        groups = known.groupby(["player_id", "zone", "action"]).size().reset_index(name="n")
        with np.load(out / f"bank{cut}.npz") as bank:
            table = bank["counts"]
            index = np.searchsorted(bank["ids"], groups.player_id)
            np.testing.assert_array_equal(table[index, groups.zone, groups.action], groups.n)
            assert table.sum() == len(known)
            for action, name in enumerate(bank["action_names"]):
                source = prior.loc[prior.action.eq(action)]
                rows.append(dict(cut=cut, action=action, name=str(name), records=len(source),
                                 known_zone=int(source.xy_valid.sum()), player_zone_counts=int(table[..., action].sum())))
    return pd.DataFrame(rows)


def check_blocks(events, folder, games):
    check, cases = Counter(), []
    for game in games:
        e = events.loc[events.game == game].reset_index(drop=True)
        with np.load(folder / f"{game:03}.npz") as d:
            direction_checks(e, d, check)
        interruption_checks(game, e, check, cases)
    return dict(counts=dict(check), visible_interruptions=cases)
