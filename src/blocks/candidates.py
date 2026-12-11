"""The 24 candidate slots of every query: the home team's players on the pitch in slots 0-10 and its other slot
11, the away team's in slots 12-22 and its other slot 23. Named slots are filled in player identifier order."""

import numpy as np


def rosters(events, q, periods, released, pitch, subs, home):
    """Player identifier of every named slot at every query (0 for an empty slot).

    A substitute replaces the outgoing player at the earlier of the minute after the substitution record and the
    substitute's first visible record; a sent-off player leaves at the time of the card.
    """
    rel = released + 10000 * events.period.to_numpy()
    query = q + 10000 * periods
    minute_clock = q + 2700 * periods
    roster = np.zeros((len(query), 24), np.int32)
    for side, team in enumerate([home, next(tm for tm in pitch.team_id.unique() if tm != home)]):
        offset = side * 12
        filled = np.zeros(len(query), int)
        incoming, outgoing = {}, {}
        own = events.team_id.to_numpy() == team
        for s in subs[subs.team_id == team].itertuples():
            appeared = rel[own & events.player_id.eq(s.player_in).to_numpy()]
            changed = (minute_clock >= (s.minute + 1) * 60) | (query >= appeared.min(initial=np.inf))
            incoming[s.player_in] = changed
            outgoing[s.player_out] = changed
        for p in pitch[pitch.team_id == team].sort_values("player_id").itertuples():
            active = np.full(len(query), p.start == 0, dtype=bool)
            if p.player_id in incoming:
                active = incoming[p.player_id].copy()
            if p.player_id in outgoing:
                active &= ~outgoing[p.player_id]
            if p.card_period >= 0:
                active &= query < 10000 * p.card_period + p.card_sec
            rows = np.flatnonzero(active)
            if np.any(filled[rows] >= 11):
                raise ValueError(f"More than eleven candidates: {p.match_id}, {team}")
            roster[rows, offset + filled[rows]] = p.player_id
            filled[rows] += 1
    return roster
