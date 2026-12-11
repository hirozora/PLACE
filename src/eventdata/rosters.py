"""Fine position roles of the players and their on-pitch intervals."""

import math

import numpy as np

from eventdata.schema import DEPTH, FINE_ROLES, LATERAL, PERIOD_ORDER, match_minute, tags_of

DEPTH_UP = np.array([u for u, _ in DEPTH])

LATERAL_UP = np.array([u for u, _ in LATERAL])


def role_index(dx, y, roles):
    """Fine-role index of depth dx and lateral position y, vectorized."""
    names = np.array([f"{d}/{l}" for _, d in DEPTH for _, l in LATERAL])
    code = np.searchsorted(DEPTH_UP, dx, side="right") * len(LATERAL) + np.searchsorted(LATERAL_UP, y, side="right")
    lookup = np.array([roles.index(n) for n in names])
    return lookup[code]


ROLES = sorted(set(FINE_ROLES) - {"unassigned"})

CARD_TAGS = {1701, 1703}  # red card, second yellow card


def onpitch_intervals(match, roles, events, card_overrides):
    """Start and end minute of every player who appeared; a sent-off player's interval ends at the card, whose
    period and second are kept."""
    card = {}
    for e in events:
        if (tags_of(e) & CARD_TAGS or e["id"] in card_overrides) and e["playerId"] not in card:
            card[e["playerId"]] = (PERIOD_ORDER[e["matchPeriod"]], float(e["eventSec"]), match_minute(e["matchPeriod"], e["eventSec"]))
    rows = []
    for team_key, data in match["teamsData"].items():
        formation = data["formation"]
        subs = formation["substitutions"]
        if subs == "null":
            subs = []
        sub_in = {s["playerIn"]: float(s["minute"]) for s in subs}
        sub_out = {s["playerOut"]: float(s["minute"]) for s in subs}
        for group, starter in ((formation["lineup"], True), (formation["bench"], False)):
            for p in group:
                pid = p["playerId"]
                if not starter and pid not in sub_in:
                    continue
                if p["redCards"] != "0" and pid not in card:
                    raise ValueError(f"match {match['wyId']}: red card of player {pid} without a card event")
                sub_end = sub_out.get(pid, math.inf)
                c = card.get(pid)
                rows.append({"match_id": match["wyId"], "team_id": int(team_key), "player_id": pid, "role": roles[pid],
                             "start": 0.0 if starter else sub_in[pid], "sub_end": sub_end,
                             "end": min(sub_end, c[2]) if c else sub_end,
                             "card_period": c[0] if c else -1, "card_sec": c[1] if c else float("nan")})
    return rows
