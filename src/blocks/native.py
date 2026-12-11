"""Native inputs of the three event models, built from the visible window of every query: event tokens with team
boundaries for Seq2Event and NMSTPP, and the record table and state of LEM."""

import numpy as np

from blocks.inputs import META
from eventdata.tables import VOCAB
from training.io import save_npz

SEQ_ACTION = {"@": 0, "_": 1, "d": 2, "g": 3, "p": 4, "s": 5, "x": 6}

NM_ACTION = {"p": 0, "_": 1, "d": 2, "x": 3, "s": 4}

# Centres of the 20 NMSTPP zones.
CENTERS = np.array(list(zip(
    [8.5, 25.25, 41.75, 58.25, 74.75, 91.5] * 2 + [33.5, 66.5] * 3 + [8.5, 91.5],
    [89.45] * 6 + [10.55] * 6 + [71.05] * 2 + [50.] * 2 + [28.95] * 2 + [50.] * 2)))

FREE_KICK = {"Corner": "x", "Free kick cross": "x", "Free kick shot": "s", "Penalty": "s", "Goal kick": "p",
             "Throw in": "p", "Free Kick": "p"}


def native_type(name, sub):
    """Event type of the native vocabularies: pass p, cross x, shot s, dribble d; None leaves the record out."""
    if name in ("Foul", "Offside"):
        return "foul"
    if name == "Pass":
        return "x" if sub == "Cross" else "p"
    if name == "Shot":
        return "s"
    if name == "Free Kick":
        return FREE_KICK[sub]
    if sub == "Clearance":
        return "p"
    if sub in ("Acceleration", "Touch"):
        return "d"
    return None


def nmstpp_zones(xy):
    return ((xy[:, None] - CENTERS) ** 2).sum(-1).argmin(1)


def native_game(task):
    g, e, folder, dest = task
    with np.load(folder / f"{g:03}.npz") as f:
        d = {k: f[k] for k in (*META, "window", "roster", "valid", "member", "reference", "home", "context",
                               "target_xy", "strict", "actor", "area", "token", "age")}
    w = d.pop("window")
    good = w >= 0
    tm = e.team_id.to_numpy()
    t = e.sec.to_numpy()
    own = tm[w] == d["reference"][:, None]
    xy = e[["x", "y"]].to_numpy()
    known = e.xy_valid.to_numpy()
    # Goal geometry is in the acting team's coordinates; displacements use the query's frame.
    seq, nm = [], []
    for name, sub in zip(e.event_name, e.sub_event_name):
        uncertain = sub in ("Ground attacking duel", "Touch") or name in ("Save attempt", "Goalkeeper leaving line")
        typ = native_type(name, sub)
        seq.append(7 if uncertain else SEQ_ACTION.get(typ, -1))
        nm.append(5 if uncertain else NM_ACTION.get(typ, -1))
    seq = np.array(seq)
    nm = np.array(nm)
    zz = np.where(known, nmstpp_zones(xy), 20)
    mirrored = np.where(known, nmstpp_zones(100 - xy), 20)
    centres = np.vstack([CENTERS, [0.0, 0.0]])
    goal = (centres - [100, 50]) * [1.05, 0.68]
    goal = np.stack([np.linalg.norm(goal, axis=1), np.abs(np.arctan2(goal[:, 1], goal[:, 0]))], 1)
    goal[-1] = 0
    frame = np.where(own[..., None], xy[w], 100 - xy[w])
    frame = np.where(known[w, None], frame, 0)
    for family, codes, stride, ncont in (("seq", seq, 8, 10), ("nm", nm, 6, 6)):
        use = good & (codes[w] >= 0)
        col = np.arange(32)
        prior = np.maximum.accumulate(np.where(use, col, -1), axis=1)
        prior = np.column_stack([np.full(len(w), -1), prior[:, :-1]])
        row = np.arange(len(w))[:, None]
        back = prior.clip(min=0)
        last = w[row, back]
        ok = (prior >= 0) & use
        boundary = ok & (own != own[row, back]) & (t[w] > t[last])
        cat = np.zeros((len(w), 64), np.uint8)
        cont = np.zeros((len(w), 64, ncont), np.float32)
        area = np.zeros((len(w), 64), np.uint8)
        cmask = np.zeros((len(w), 64), bool)
        cmask[:, ::2] = boundary
        cmask[:, 1::2] = use
        cat[:, ::2] = 1 + stride * (~own[row, back])
        cat[:, 1::2] = np.maximum(0, codes[w]) + stride * (~own)
        if family == "seq":
            ownxy = xy[w] / 100
            off = (ownxy - [1, 0.5]) * [1.05, 0.68]
            off = np.where(known[w, None], off, 0)
            dx = np.where((ok & known[w] & known[last])[..., None], (frame - frame[row, back]) / 100, 0)
            features = np.stack([
                d["period"][:, None] * 3600 + np.floor(t[w]),
                frame[..., 0] / 100,
                frame[..., 1] / 100,
                np.linalg.norm(off, axis=-1),
                np.abs(np.arctan2(off[..., 1], off[..., 0])),
                np.zeros(w.shape),
                np.where(ok, np.floor(t[w]) - np.floor(t[last]), 0),
                dx[..., 0],
                dx[..., 1],
                np.linalg.norm(dx * [1.05, 0.68], axis=-1),
            ], -1)
            cont[:, 1::2] = features
            cont[:, ::2, :6] = features[row, back, :6]
            d["seq_query"] = np.column_stack([d["period"], d["sec"] / 3600]).astype(np.float32)
        else:
            az = np.where(own, zz[w], mirrored[w])
            pos = centres[az]
            delta = np.where((ok & known[w] & known[last])[..., None], pos - pos[row, back], 0)
            features = np.concatenate([
                np.where(ok, np.minimum(t[w] - t[last], 60), 0)[..., None],
                np.linalg.norm(delta * [1.05, 0.68], axis=-1)[..., None],
                delta,
                goal[zz[w]],
            ], -1)
            cont[:, 1::2] = features
            cont[:, ::2, -2:] = goal[zz[last]]
            area[:, 1::2] = az
            area[:, ::2] = az[row, back]
            end = np.max(np.where(use, col, -1), axis=1)
            tail = w[np.arange(len(w)), end.clip(min=0)]
            d["nm_query"] = np.column_stack([
                d["period"],
                d["sec"] / 3600,
                np.where(end >= 0, np.minimum(d["sec"] - t[tail], 60) / 60, 0),
                (tm[tail] == d["reference"]) & (end >= 0),
                end >= 0,
            ]).astype(np.float32)
        indices = np.sort(np.where(cmask, np.arange(64), -1), axis=1)[:, -40:]
        ix = indices.clip(min=0)
        d[family + "_cat"] = cat[row, ix]
        d[family + "_valid"] = indices >= 0
        d[family + "_cont"] = np.where(indices[..., None] >= 0, cont[row, ix], 0)
        if family == "nm":
            d["nm_area"] = area[row, ix]
    target = d["target_xy"]
    d["zone20"] = np.where((target >= 0).all(1), nmstpp_zones(target), -1)
    # LEM's record table and match state; player identities enter only the player-informed head.
    sub = np.where(good, (d["token"].astype(int) - 1) % len(VOCAB["sub_event_name"]), -1)
    table = np.full((*w.shape, 6), -1, np.float32)
    table[..., 0] = own
    table[..., 1] = sub
    table[..., 2:4] = np.where(known[w, None], frame, -1)
    table[:, 1:, 4] = np.where(good[:, 1:] & good[:, :-1], np.floor(np.clip(np.diff(t[w], axis=1), 0, 100)), -1)
    table[~good] = -1
    d["history"] = table[:, ::-1]
    state = np.full((len(w), 17), -1, np.float32)
    state[:, 0] = d["reference"] == d["home"]
    state[:, 6] = d["period"]
    state[:, 7] = np.floor(d["sec"] / 60)
    state[:, 8] = np.floor(d["sec"] % 60)
    state[:, -2:] = np.column_stack([d["period"], d["sec"] / 3600])
    d["state"] = state
    save_npz(dest / f"{g:03}.npz", **d)
    return g
