"""The three event models on the ball chain, in the original, tuned and player-informed forms.

The player-informed form adds a head over the 24 candidates: every candidate-zone cell gets a score from the
encoder state, the candidate's position group, team, profile and own window records, and an action distribution
that adds a cell term to the encoder's action logits; the action forecast sums over the cells.
"""

import torch
from torch import nn
from torch.nn import functional as F

from eventdata.schema import ACTIONS
from eventdata.tables import VOCAB
from models.lem import LEM
from models.nmstpp import NMSTPP
from models.seq2event import Seq2Event

PREFIX = {"seq2event": "seq", "nmstpp": "nm", "lem": "lem"}


class Plugin(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scene = nn.Linear(width, 32)
        self.role = nn.Embedding(9, 32)
        self.team = nn.Embedding(2, 32)
        self.zone = nn.Embedding(9, 32)
        self.profile = nn.Linear(len(ACTIONS), 32)
        self.window = nn.Linear(15, 32)
        self.cell = nn.Linear(32, 1)
        self.event = nn.Linear(32, len(ACTIONS))
        self.tag = nn.Embedding(1 + 2 * len(VOCAB["sub_event_name"]), 8, padding_idx=0)
        self.direction = nn.Embedding(5, 4, padding_idx=0)

    def forward(self, d, scene, logits):
        hit = (d["actor"][:, None, :] == d["roster"][:, :, None]) & (d["roster"][:, :, None] > 0) & (
            d["token"][:, None, :] > 0
        )
        n = hit.sum(2, keepdim=True)
        features = torch.cat([self.tag(d["token"].long()), self.direction(d["strict"].long())], -1)
        pool = (hit.float() @ features) / n.clamp_min(1)
        age = torch.where(hit, d["age"][:, None, :], torch.inf).amin(2, keepdim=True)
        age = torch.where(n > 0, torch.log1p(age.clamp_max(3600)) / 8, 1)
        row = torch.cat([pool, torch.log1p(n.float()), age, d["member"].float()[:, :, None]], -1)
        role = d["group"].clone()
        role[:, [11, 23]] = 8
        h = self.scene(scene)[:, None, None] + (
            self.role(role) + self.team(d["opponent"].long()) + self.window(row)
        )[:, :, None]
        h = (h + self.zone.weight + self.profile(d["profile"])).tanh()
        cell = (
            self.cell(h).squeeze(-1).masked_fill(~d["valid"][:, :, None], -1e9).flatten(1).log_softmax(-1)
            .reshape(len(h), 24, 9)
        )
        action = (logits[:, None, None] + self.event(h)).log_softmax(-1)
        return (cell[..., None] + action).logsumexp((1, 2)), cell, action


class EventModel(nn.Module):
    def __init__(self, family, player, joint_weight, lem_history, encoders):
        super().__init__()
        self.family = family
        self.personal = player
        self.joint_weight = joint_weight
        self.lem_history = lem_history
        if family == "seq2event":
            self.net = Seq2Event(encoders["seq2event"])
            width = encoders["seq2event"]["readout"] + 2
        elif family == "nmstpp":
            self.net = NMSTPP(encoders["nmstpp"])
            self.time = nn.Linear(36, 1)
            width = 37
        else:
            self.net = LEM()
            width = 196
        if player:
            self.plugin = Plugin(width)
        if family != "lem":
            self.register_buffer("mean", torch.zeros(10 if family == "seq2event" else 6))
            self.register_buffer("scale", torch.ones_like(self.mean))
        self.register_buffer("class_weight", torch.ones(len(ACTIONS)))
        self.register_buffer("zone_weight", torch.ones(20))

    def table(self, d):
        """LEM input: the match state and the most recent lem_history records."""
        h = d["history"].float().clone()
        h[:, self.lem_history:] = -1
        return torch.cat([d["state"].float(), h.flatten(1)], 1)

    def warm(self, d):
        """Field-wise pretraining loss of LEM: action class, then x and y of the next record, each given the
        earlier fields."""
        x = self.table(d)
        total = 0
        for col, y in enumerate([d["action"], d["target_xy"][:, 0].long(), d["target_xy"][:, 1].long()]):
            raw = self.net(x)
            loss = F.binary_cross_entropy_with_logits(raw, F.one_hot(y.clamp_min(0), 101).float(),
                                                      reduction="none").mean(1)
            total = total + torch.where(y >= 0, loss, 0)
            x = x.clone()
            x[:, col + 1] = y
        return (total / (1 + 2 * (d["target_xy"] >= 0).all(1))).mean()

    def forward(self, d):
        f = PREFIX[self.family]
        aux = {}
        if f == "lem":
            h = self.net.activate(self.net.second(self.net.activate(self.net.first(self.table(d)))))
            logits = F.logsigmoid(self.net.decoder(h)[:, :len(ACTIONS)])
        else:
            inp = dict(actions=d[f + "_cat"], continuous=(d[f + "_cont"] - self.mean) / self.scale,
                       valid=d[f + "_valid"])
            if f == "nm":
                inp["zones"] = d["nm_area"]
            h = torch.cat([self.net.encoder(inp), d[f + "_query"]], 1)
            if f == "seq":
                logits = self.net.event(h)
                aux["xy"] = self.net.location(h)
            else:
                dt = F.softplus(self.time(h))
                h = torch.cat([h, dt], 1)
                region = self.net.region(h)
                logits = self.net.action(torch.cat([region, h], 1))
                aux.update(dt=dt[:, 0], region=region)
        if self.personal:
            lp, aux["cell"], aux["branch"] = self.plugin(d, h, logits)
        else:
            lp = logits.log_softmax(-1)
        return lp, aux

    def loss(self, d):
        lp, aux = self(d)
        y = d["action"]
        rows = torch.arange(len(y), device=y.device)
        if self.personal:
            cell, branch = aux["cell"], aux["branch"]
            sz = d["zone"]
            slot = d["slot"]
            marked = cell[rows, slot] + branch[rows, slot, :, y]
            nll = -torch.where(sz >= 0, marked[rows, sz.clamp_min(0)], marked.logsumexp(-1))
            action = -lp[rows, y]
            ce = ((self.joint_weight * nll + (1 - self.joint_weight) * action) * self.class_weight[y]).mean()
        else:
            ce = F.nll_loss(lp, y, weight=self.class_weight, reduction="none").mean()
        if self.family == "seq2event":
            use = (d["target_xy"] >= 0).all(1)
            err = aux["xy"][use] - d["target_xy"][use].float() / 100
            return 5 * ce + err.norm() / max(1, err.numel()) ** 0.5
        if self.family == "nmstpp":
            use = d["zone20"] >= 0
            z = F.cross_entropy(aux["region"][use], d["zone20"][use], weight=self.zone_weight,
                                reduction="sum") / use.sum().clamp_min(1)
            return ce + z + F.mse_loss(aux["dt"], torch.log1p(d["wait"].float()))
        return ce


def keys_for(family, player):
    """Native block arrays read by a model."""
    keys = {
        "seq2event": ["seq_cat", "seq_cont", "seq_valid", "seq_query"],
        "nmstpp": ["nm_cat", "nm_cont", "nm_valid", "nm_query", "nm_area", "zone20"],
        "lem": ["history", "state"],
    }[family] + ["target_xy"]
    if player:
        keys += ["valid", "roster", "reference", "home", "actor", "member", "age", "token", "strict"]
    return keys
