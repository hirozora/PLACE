"""Wyscout event definitions: on-ball events, the 18 action classes and the bands of the position groups."""

import json
import math

ON_BALL = {"Pass", "Others on the ball", "Shot", "Free Kick", "Save attempt", "Goalkeeper leaving line"}

ACTIONS = (
    "simple_pass_forward",
    "long_pass",
    "cross",
    "through_ball",
    "head_pass",
    "carry",
    "take_on",
    "shot",
    "clearance",
    "touch",
    "simple_pass_backward",
    "simple_pass_lateral",
    "simple_pass_stationary",
    "throw_in",
    "corner",
    "goal_kick",
    "other_free_kick",
    "goalkeeper",
)

# Simple passes and hand passes take one of the four direction classes from their start and end points.
DIRECTIONAL = ("Simple pass", "Hand pass")

ACTION_OF = {
    ("Pass", "High pass"): 1,
    ("Pass", "Launch"): 1,
    ("Pass", "Cross"): 2,
    ("Pass", "Smart pass"): 3,
    ("Pass", "Head pass"): 4,
    ("Others on the ball", "Acceleration"): 5,
    ("Duel", "Ground attacking duel"): 6,
    ("Shot", "Shot"): 7,
    ("Others on the ball", "Clearance"): 8,
    ("Others on the ball", "Touch"): 9,
    ("Free Kick", "Throw in"): 13,
    ("Free Kick", "Corner"): 14,
    ("Free Kick", "Goal kick"): 15,
    ("Free Kick", "Free Kick"): 16,
    ("Free Kick", "Free kick cross"): 16,
    ("Free Kick", "Free kick shot"): 16,
    ("Free Kick", "Penalty"): 16,
    ("Save attempt", "Reflexes"): 17,
    ("Save attempt", "Save attempt"): 17,
    ("Goalkeeper leaving line", "Goalkeeper leaving line"): 17,
}

# The two duels of a pair, by team: attacking with defending, air with air, loose ball with loose ball.
DUEL_PAIRS = [
    ("Ground attacking duel", "Ground defending duel"),
    ("Ground defending duel", "Ground attacking duel"),
    ("Air duel", "Air duel"),
    ("Ground loose ball duel", "Ground loose ball duel"),
]

# Off-ball duels; they become visible only through a pair.
PAIRED_DUELS = ["Ground defending duel", "Air duel", "Ground loose ball duel"]

PERIOD_ORDER = {"1H": 0, "2H": 1}

DEPTH = [(-10.0, "deep"), (-2.0, "backmid"), (8.0, "mid"), (math.inf, "front")]  # upper bounds of dx

LATERAL = [(22.0, "wideL"), (42.0, "halfL"), (58.0, "centre"), (78.0, "halfR"), (math.inf, "wideR")]

FINE_ROLES = ["GK"] + [f"{d}/{l}" for _, d in DEPTH for _, l in LATERAL] + ["unassigned"]

POSITION_EXCLUDED = {"Interruption", "Save attempt", "Goalkeeper leaving line"}


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tags_of(e):
    return {t["id"] for t in e["tags"]}


def match_minute(period, sec):
    if period == "1H":
        return min(sec / 60.0, 45.0)
    return 45.0 + sec / 60.0


def band(value, bands):
    return next(name for upper, name in bands if value < upper)


def on_ball(events):
    """On-ball records: the six on-ball event types and the attacking player's record of a ground duel."""
    return events.event_name.isin(ON_BALL) | events.sub_event_name.eq("Ground attacking duel")


def player_match_roles(events, roles, min_events):
    """Mean start location of every player's events in a match (goal kicks and goalkeeper events excluded), the
    depth relative to the mean of the team's outfield players with at least min_events events, and the fine role."""
    from collections import defaultdict

    import numpy as np

    pos = defaultdict(list)
    team_of = {}
    for e in events:
        if e["playerId"] and e["eventName"] not in POSITION_EXCLUDED and e["subEventName"] != "Goal kick":
            pos[e["playerId"]].append((e["positions"][0]["x"], e["positions"][0]["y"]))
            team_of[e["playerId"]] = e["teamId"]
    stats = {}
    for pid, xy in pos.items():
        a = np.asarray(xy, dtype=float)
        stats[pid] = {"team_id": team_of[pid], "n_events": len(a), "mean_x": a[:, 0].mean(), "mean_y": a[:, 1].mean()}
    outfield = {pid: s for pid, s in stats.items() if roles[pid] != "GK" and s["n_events"] >= min_events}
    team_x = defaultdict(list)
    for s in outfield.values():
        team_x[s["team_id"]].append(s["mean_x"])
    for pid, s in stats.items():
        if roles[pid] == "GK":
            s["fine_role"], s["dx"] = "GK", float("nan")
        elif pid in outfield:
            s["dx"] = s["mean_x"] - float(np.mean(team_x[s["team_id"]]))
            s["fine_role"] = f"{band(s['dx'], DEPTH)}/{band(s['mean_y'], LATERAL)}"
        else:
            s["fine_role"], s["dx"] = "unassigned", float("nan")
    return stats
