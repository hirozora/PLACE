"""What is visible at a query: duel pairs, release times, the window of recent records and confirmed pass
directions. Indices are local to a match half sorted by time."""

import numpy as np

from eventdata.schema import DUEL_PAIRS, PAIRED_DUELS


def nearest(source, dest):
    """Index of the unique nearest destination timestamp; -1 when two destinations are equally near."""
    if not len(dest):
        return np.full(len(source), -1, int)
    k = np.searchsorted(dest, source)
    left, right = np.maximum(k - 1, 0), np.minimum(k, len(dest) - 1)
    dl, dr = np.abs(source - dest[left]), np.abs(source - dest[right])
    hit = np.where(dl < dr, left, right)
    duplicate = np.searchsorted(dest, dest[hit], "right") - np.searchsorted(dest, dest[hit]) > 1
    return np.where(duplicate | ((left != right) & (dl == dr)), -1, hit)


def partners(times, teams, sub):
    """Partner of every duel record: the unique reciprocal nearest compatible duel of the other team, or -1."""
    partner = np.full(len(times), -1, int)
    if len(np.unique(teams)) != 2:
        raise ValueError("A match half must contain both teams")
    home, away = np.unique(teams)
    for h, a in DUEL_PAIRS:
        i = np.flatnonzero((teams == home) & (sub == h))
        j = np.flatnonzero((teams == away) & (sub == a))
        if len(i) and len(j):
            ij, ji = nearest(times[i], times[j]), nearest(times[j], times[i])
            ok = (ij >= 0) & (ji[ij] == np.arange(len(i)))
            u, v = i[ok], j[ij[ok]]
            partner[u], partner[v] = v, u
    return partner


def pair_gaps(half):
    """Time between the two records of every duel pair of a half."""
    t, team, sub = [half[k].to_numpy() for k in ("sec", "team_id", "sub_event_name")]
    p = partners(t, team, sub)
    i = np.flatnonzero(p > np.arange(len(t)))
    return np.abs(t[i] - t[p[i]])


def release(half, epsilon):
    """Time from which every record of a half is visible, and the duel partners.

    On-ball records and other records are visible when they occur. An off-ball duel is visible from
    max(t, u) + |t - u| when it has a partner at time u within epsilon seconds, and never otherwise.
    """
    t, team, sub = [half[k].to_numpy() for k in ("sec", "team_id", "sub_event_name")]
    peer = partners(t, team, sub)
    restricted = np.isin(sub, PAIRED_DUELS)
    out = t.copy()
    out[restricted] = np.inf
    rows = np.flatnonzero(restricted & (peer >= 0))
    other = peer[rows]
    gap = np.abs(t[rows] - t[other])
    out[rows] = np.where(gap <= epsilon, np.maximum(t[rows], t[other]) + gap, np.inf)
    return out, peer


def windows(times, anchors, released, size=32):
    """The last size records at each anchor; a time group cut by the left edge is dropped and records not yet
    released are masked (-1)."""
    end = np.searchsorted(times, anchors, side="right")
    rows = end[:, None] + np.arange(-size, 0)
    first = rows[:, 0]
    partial = (first > 0) & (times[first.clip(min=0)] == times[(first - 1).clip(min=0)])
    valid = (rows >= 0) & (released[rows.clip(min=0)] <= anchors[:, None])
    valid &= ~(partial[:, None] & (times[rows.clip(min=0)] == times[first.clip(min=0), None]))
    return np.sort(np.where(valid, rows, -1), axis=1)


def confirmed_times(half):
    """Time of the first later pass, shot or touch of the half, which confirms the direction of a pass."""
    source = half.sec.to_numpy()
    touch = half.event_name.isin(["Pass", "Shot"]) | half.sub_event_name.eq("Touch")
    t = np.unique(source[touch])
    return np.r_[t, np.inf][np.searchsorted(t, source, side="right")]
