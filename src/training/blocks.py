"""Query blocks of sets of games from one or more leagues, with the candidates' banks, as model inputs."""

import json
from pathlib import Path

import numpy as np
import torch

from blocks.inputs import META

# Inputs of the PLACE model.
MODEL_INPUT = ("roster", "valid", "actor", "token", "area", "age", "rank", "strict", "context", "offset", "mem_action",
               "mem_zone", "mem_age", "mem_earlier", "reference", "home", "member")


def latest_cut(game, cuts):
    """Profile cut read by a game: the latest cut at or before it."""
    earlier = [c for c in cuts if c <= game]
    if not earlier:
        raise ValueError(f"No profile cut at or before game {game} in {cuts}")
    return earlier[-1]


class Part:
    """Games of one league.

    folder holds one array file per game and its parent the banks; bank is one cut read by every game, or the
    league's list of cuts, of which every game reads the latest at or before it; offset is added to the game
    numbers so that games of different leagues stay distinct; kickoff holds the kickoff time of every game.
    """

    def __init__(self, folder, games, bank, offset, kickoff):
        self.folder, self.games, self.bank, self.offset = Path(folder), [int(g) for g in games], bank, offset
        self.cuts = [bank if isinstance(bank, int) else latest_cut(g, bank) for g in self.games]
        self.kickoff = [float(k) for k in kickoff]
        assert len(self.kickoff) == len(self.games) and self.games == sorted(set(self.games))


def league_part(league, folder, games, offset, bank=None):
    """Part of the games of a league configuration with the arrays in folder, the league's profile cuts (or one
    given cut) and the kickoff times of the league's manifest."""
    manifest = json.loads(Path(league["manifest"]).read_text())
    return Part(folder, games, league["profile_cuts"] if bank is None else bank, offset,
                [manifest[g]["kickoff"] for g in games])


def scope_parts(scope, leagues, data, sub):
    """Parts of a training scope: every item names a league and a game range of its configuration."""
    parts = []
    for item in json.loads(Path(scope).read_text())["parts"]:
        league = json.loads((Path(leagues) / f"{item['league']}.json").read_text())
        parts.append(league_part(league, Path(data) / item["league"] / sub, list(range(*league["games"][item["games"]])),
                                 league["game_offset"]))
    return parts


class Block:
    """Arrays of the games of the parts, in order, with the bank rows of every candidate."""

    def __init__(self, parts, keys, *, include_profiles=True):
        self.include_profiles = include_profiles
        fields = tuple(dict.fromkeys((*META, *keys)))
        arrays = {k: [] for k in fields}
        games, kickoff = [], {}
        for part in parts:
            for game, k in zip(part.games, part.kickoff):
                with np.load(part.folder / f"{game:03}.npz") as f:
                    for key in fields:
                        arrays[key].append(f[key])
                games.append(part.offset + game)
                kickoff[part.offset + game] = k
        if len(kickoff) != len(games):
            raise ValueError("Game numbers repeat across parts")
        self.data = {k: np.concatenate(v) for k, v in arrays.items()}
        self.game = np.repeat(np.array(games), [len(v) for v in arrays["sec"]])
        self.kickoff = kickoff
        if "roster" in self.data:
            self.indices = np.empty(self.data["roster"].shape, dtype=np.int32)
            groups, profiles = [], []
            offset = 0
            for part in parts:
                for cut in dict.fromkeys(part.cuts):
                    keep = np.isin(self.game, [part.offset + g for g, c in zip(part.games, part.cuts) if c == cut])
                    r = self.data["roster"][keep]
                    with np.load(part.folder.parent / f"bank{cut}.npz") as b:
                        ids = b["ids"]
                        ix = np.searchsorted(ids, r)
                        np.testing.assert_array_equal(ids[ix], r)
                        self.indices[keep] = offset + ix
                        groups.append(b["group"])
                        if include_profiles:
                            profiles.append(b["profile"] - b["role_profile"])
                        offset += len(ids)
            self.group = np.concatenate(groups)
            if include_profiles:
                self.profile = np.concatenate(profiles)

    def batch(self, rows, device):
        d = {k: torch.as_tensor(v[rows], device=device) for k, v in self.data.items()}
        if "roster" in d:
            ix = self.indices[rows]
            d["group"] = torch.as_tensor(self.group[ix].astype(np.int64), device=device)
            side = torch.arange(24, device=device)[None, :] >= 12
            d["opponent"] = torch.logical_xor(side, (d["reference"] != d["home"])[:, None])
            if self.include_profiles:
                profile = torch.as_tensor(self.profile[ix], device=device)
                d["profile"] = torch.where(d["opponent"][:, :, None, None], profile.flip((2,)), profile)
        return d


def chronological_holdout(kickoff, share):
    """The last share of the games in kickoff order (ties by game number), from a map of game number to kickoff."""
    order = sorted(kickoff, key=lambda g: (kickoff[g], g))
    return order[int(len(order) * (1 - share)):]


def holdout_games(sample, share):
    """Selection holdout of the training games of a block or sample."""
    return chronological_holdout(sample.kickoff, share)


def split_parts(parts, share):
    """The parts restricted to the earlier games and to the selection holdout."""
    hold = set(chronological_holdout({p.offset + g: k for p in parts for g, k in zip(p.games, p.kickoff)}, share))

    def restrict(p, inside):
        games = [(g, k) for g, k in zip(p.games, p.kickoff) if ((p.offset + g) in hold) == inside]
        return Part(p.folder, [g for g, _ in games], p.bank, p.offset, [k for _, k in games]) if games else None

    return ([q for q in (restrict(p, False) for p in parts) if q is not None],
            [q for q in (restrict(p, True) for p in parts) if q is not None])
