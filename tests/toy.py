"""A toy match of two teams (7 at home, 9 away): ties, a duel pair, a record at the half end and a second half."""
import numpy as np
import pandas as pd

from build_blocks import materialize

ROWS = [
    (0, 1.0, 7, 15, "Pass", "Simple pass", 0),
    (0, 2.0, 7, 16, "Pass", "Hand pass", 11),
    (0, 2.0, 9, 22, "Others on the ball", "Touch", 9),
    (0, 3.0, 9, 23, "Duel", "Ground defending duel", -1),
    (0, 3.5, 7, 16, "Duel", "Ground attacking duel", 6),
    (0, 4.0, 7, 16, "Shot", "Shot", 7),
    (0, 5.0, 9, 24, "Pass", "High pass", 1),
    (0, 2700.0, 7, 15, "Pass", "Simple pass", 10),
    (1, 2.0, 7, 15, "Pass", "Hand pass", 12),
    (1, 3.0, 9, 22, "Pass", "Head pass", 4),
]


def events():
    e = pd.DataFrame(ROWS, columns=["period", "sec", "team_id", "player_id", "event_name", "sub_event_name", "action"])
    return e.assign(match_id=123, event_id=np.arange(len(ROWS)) + 101, xy_valid=True, x=15.0, y=25.0, zone=0)


def pitch():
    return pd.DataFrame([(7, 15), (7, 16), (9, 22), (9, 23)], columns=["team_id", "player_id"]).assign(
        match_id=123, start=0, card_period=-1, card_sec=np.nan)


def subs():
    return pd.DataFrame(columns=["team_id", "player_in", "player_out", "minute"])


def block(e=None, p=None, s=None):
    return materialize(events() if e is None else e, pitch() if p is None else p, subs() if s is None else s, 7, 1.975,
                       2700)[0]
