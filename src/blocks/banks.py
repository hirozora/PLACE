"""Player banks at a cut: position groups and long-term profiles from the matches before the cut."""

import json

import numpy as np
import pandas as pd

from eventdata.rosters import ROLES, role_index
from eventdata.schema import ACTIONS
from eventdata.tables import GROUP_OF, GROUPS
from training.io import save_npz


def center_log(p):
    logp = np.log(p)
    return (logp - logp.mean(axis=-1, keepdims=True)).astype(np.float32)


def role_prior(counts):
    """Zone-by-action distribution of every group, shrunk towards the distribution of all players with 50
    pseudo-counts."""
    pooled = counts.sum(axis=0) + 1
    pooled = pooled / pooled.sum(axis=-1, keepdims=True)
    return (counts + 50 * pooled) / (counts.sum(axis=-1, keepdims=True) + 50)


def player_ids(events, onpitch):
    """All players of the records and of the on-pitch intervals, with 0 for an unknown player."""
    return np.unique(np.r_[0, events.player_id.to_numpy(), onpitch.player_id.to_numpy()])


def position_groups(processed, players, early, ids):
    """Position group of every player from the mean location of the player's events in the matches early.

    Depth relative to the team's outfield mean and lateral position, averaged over matches with the number of events
    as weights, give a fine role and its group; goalkeepers follow the role code of the data; players without
    position summaries get group 7.
    """
    pm = pd.read_parquet(processed / "player_match.parquet", filters=[("match_id", "in", early)],
                         columns=["player_id", "dx", "mean_y", "n_events"]).dropna(subset=["dx"])
    pm["xsum"], pm["ysum"] = pm.dx * pm.n_events, pm.mean_y * pm.n_events
    total = pm.groupby("player_id")[["n_events", "xsum", "ysum"]].sum()
    code = role_index(total.xsum / total.n_events, total.ysum / total.n_events, ROLES)
    group = np.full(len(ids), len(GROUPS), np.uint8)
    group[np.searchsorted(ids, total.index)] = [GROUPS.index(GROUP_OF[ROLES[j]]) for j in code]
    keepers = [p["wyId"] for p in json.loads(players.read_text()) if p["role"]["code2"] == "GK"]
    group[np.isin(ids, keepers)] = GROUPS.index("GK")
    return group


def write_bank(path, events, cut, ids, group):
    """Counts of every player's on-ball records by zone and action class before game cut, and the long-term
    profile: the player's distribution shrunk towards the group's with 50 pseudo-counts, as centred logarithms."""
    early = events.loc[(events.game < cut) & events.action.ge(0) & events.zone.ge(0) & events.player_id.gt(0)]
    person = np.searchsorted(ids, early.player_id)
    np.testing.assert_array_equal(ids[person], early.player_id)
    count = np.zeros((len(ids), 9, len(ACTIONS)), np.int32)
    np.add.at(count, (person, early.zone, early.action), 1)
    by_role = np.zeros((len(GROUPS) + 1, 9, len(ACTIONS)), np.int32)
    np.add.at(by_role, group, count)
    prior = role_prior(by_role)
    personal = (count + 50 * prior[group]) / (count.sum(-1, keepdims=True) + 50)
    save_npz(path, ids=ids, group=group, counts=count, profile=center_log(personal),
             role_profile=center_log(prior[group]), action_names=list(ACTIONS))
