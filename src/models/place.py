"""PLACE: attention over the 24 candidate tokens and, separately, over a scene token and the window records, with a
decoder that joins both over the cells (time bin, candidate, zone) and the action of every cell.

Settings (configs/place.json holds those of PLACE; every parameter is created in all settings, so a variant starts
from the same initial values as PLACE with the same seed):
- encoding: "separate" (PLACE) encodes the candidates and the scene with the records apart, without relation
  biases; "relational" lets all tokens attend to each other with learned biases of three relations (candidate and own
  record, same team, log time between records);
- profile, history: whether the candidate tokens add the long-term profile difference, and a read of the candidate's
  in-match records (the position group, team and anchor membership are always present);
- window: "full" reads the 32 window records, "anchor" only those at the query time;
- actor_action_coupling: whether the action head reads the candidate;
- time_coupling: whether the cell and action context reads the time bin.
"""

import torch
from torch import nn
from torch.nn import functional as F

from eventdata.schema import ACTION_OF, ACTIONS, DIRECTIONAL
from eventdata.tables import VOCAB
from models.likelihood import MarkedLikelihood


class RelationLayer(nn.Module):
    """Pre-normalized self-attention whose scores add learned biases of three relations (candidate and own record,
    same team, log time between records) and may be restricted to allowed token pairs, and a two-layer
    feed-forward network."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.attn_norm = nn.LayerNorm(width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.relations = nn.Parameter(torch.zeros(heads, 3))

    def forward(self, tokens, relationships, valid, allowed):
        b, n, width = tokens.shape
        q, k, v = (
            self.qkv(self.attn_norm(tokens)).reshape(b, n, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        )
        bias = F.linear(relationships, self.relations).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~valid[:, None, None], -torch.inf)
        if allowed is not None:
            bias = bias.masked_fill(~allowed, -torch.inf)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        tokens = tokens + self.out(h.transpose(1, 2).reshape(b, n, width))
        return tokens + self.ff(self.ff_norm(tokens))


class Place(MarkedLikelihood, nn.Module):
    def __init__(self, bounds, width, layers, heads, pairwise, *, encoding, profile, history, window,
                 actor_action_coupling, time_coupling):
        super().__init__()
        flags = (pairwise, profile, history, actor_action_coupling, time_coupling)
        if not (all(isinstance(f, bool) for f in flags) and encoding in ("separate", "relational")
                and window in ("full", "anchor")):
            raise ValueError((encoding, window, *flags))
        self.width = width
        self.has_pair = pairwise
        self.encoding = encoding
        self.use_profile, self.use_history = profile, history
        self.window = window
        self.actor_action_coupling, self.time_coupling = actor_action_coupling, time_coupling
        self.role = nn.Embedding(8, width)
        self.profile = nn.Linear(9 * len(ACTIONS), width)
        self.team = nn.Embedding(2, width)
        self.other = nn.Embedding(2, width)
        self.holder = nn.Embedding(2, width)
        self.hist_action = nn.Embedding(20, width, padding_idx=0)
        self.hist_zone = nn.Embedding(10, width, padding_idx=0)
        self.hist_half = nn.Embedding(2, width)
        self.hist_time = nn.Linear(1, width)
        self.hist_query = nn.Linear(width, width)
        self.hist_out = nn.Linear(width, width, bias=False)
        subs = VOCAB["sub_event_name"]
        self.subtype = nn.Embedding(len(subs), width)
        on_ball = {s for _, s in ACTION_OF}.union(DIRECTIONAL)
        self.register_buffer("on_ball", torch.tensor([s in on_ball for s in subs]))
        self.zone = nn.Embedding(10, width)
        self.direction = nn.Embedding(5, width)
        self.event_age = nn.Linear(1, width)
        self.offset = nn.Linear(2, width)
        self.order = nn.Embedding(33, width)
        self.scene = nn.Linear(4, width)
        self.encoder = nn.ModuleList(RelationLayer(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.rate_head = nn.Linear(width, 8)
        self.bin = nn.Embedding(8, width)
        self.out_zone = nn.Embedding(9, width)
        # Sums of separate affine maps implement the first layer on concatenated inputs.
        self.cell_context = nn.Linear(3 * width, width)
        self.action_context = nn.Linear(3 * width, width)
        self.cell_person = nn.Linear(width, width, bias=False)
        self.action_person = nn.Linear(width, width, bias=False)
        self.cell_zone = nn.Linear(width, width, bias=False)
        self.action_zone = nn.Linear(width, width, bias=False)
        self.cell_out = nn.Linear(width, 1)
        self.action_out = nn.Linear(width, len(ACTIONS))
        if pairwise:
            self.pair_person = nn.Linear(width, width, bias=False)
        self.register_buffer("left", torch.tensor([0.0, *bounds]))
        self.register_buffer("span", torch.diff(torch.tensor([0.0, *bounds, float("inf")])))

    def players(self, d):
        """Candidate tokens: position group, long-term profile and an attention read of the candidate's own recent
        on-ball records, plus team and anchor membership; the other slots use one learned token per team."""
        side = d["opponent"].long()
        role_profile = self.role(d["group"])
        if self.use_profile:
            role_profile = role_profile + self.profile(d["profile"].flatten(2))
        if not self.use_history:
            player = torch.where((d["roster"] > 0)[..., None], role_profile, self.other(side))
            return player + self.team(side) + self.holder(d["member"].long())
        action = d["mem_action"].long()
        present = action >= 0
        first_half = d["mem_earlier"] | (d["period"] == 0)[:, None, None]
        memory = (
            self.hist_action(action + 1)
            + self.hist_zone(d["mem_zone"].long() + 1)
            + self.hist_half(first_half.long())
            + self.hist_time(torch.log1p(d["mem_age"].float())[..., None])
        )
        score = (memory @ self.hist_query(role_profile)[..., None]).squeeze(-1) / self.width**0.5
        weight = score.masked_fill(~present, -1e9).softmax(-1) * present
        history = (weight.unsqueeze(-2) @ memory).squeeze(-2)
        named = role_profile + self.hist_out(history)
        player = torch.where((d["roster"] > 0)[..., None], named, self.other(side))
        return player + self.team(side) + self.holder(d["member"].long())

    def state(self, d):
        p = self.players(d)
        code = (d["token"].long() - 1).clamp_min(0)
        sub = code % self.subtype.num_embeddings
        opponent = code // self.subtype.num_embeddings
        age = d["age"].float()
        event = (
            self.subtype(sub)
            + self.team(opponent)
            + self.zone(d["area"].long())
            + self.offset(d["offset"].float())
            + self.direction(d["strict"].long())
            + self.event_age(torch.log1p(age)[..., None])
            + self.order(d["rank"].long())
        )
        seen = d["token"] > 0
        if self.window == "anchor":
            seen = seen & (age == 0)
        tokens = torch.cat([self.scene(d["context"])[:, None], p, event], 1)
        valid = torch.cat([torch.ones_like(seen[:, :1]), d["valid"], seen], 1)
        teams = torch.cat([d["opponent"], opponent.bool()], 1)
        same = F.pad(teams[:, :, None] == teams[:, None, :], (1, 0, 1, 0))
        owner = (d["roster"][:, :, None] == d["actor"][:, None, :]) & (d["roster"][:, :, None] > 0)
        rel = torch.zeros_like(same)
        rel[:, 1:25, 25:] = owner
        rel[:, 25:, 1:25] = owner.transpose(1, 2)
        time = F.pad(torch.log1p((age[:, :, None] - age[:, None, :]).abs()), (25, 0, 25, 0))
        relationships = torch.stack([rel, same, time], -1)
        allowed = None
        if self.encoding == "separate":
            relationships = torch.zeros_like(relationships)
            candidate = torch.zeros(tokens.shape[1], dtype=torch.bool, device=tokens.device)
            candidate[1:25] = True
            allowed = candidate[:, None] == candidate[None, :]
        for layer in self.encoder:
            tokens = layer(tokens, relationships, valid, allowed)
        tokens = self.norm(tokens)
        player = tokens[:, 1:25]
        anchors = seen & (age == 0) & self.on_ball[sub]
        anchor = (tokens[:, 25:] * anchors[..., None]).sum(1) / anchors.sum(1, keepdim=True)
        member = d["member"].float()
        holder = (player * member[..., None]).sum(1) / member.sum(1, keepdim=True)
        return tokens[:, 0], player, anchor, holder

    def decode(self, d, state, k):
        """Log-probabilities of the cells (candidate, zone) given bin k, and of the action in every cell."""
        scene, player, anchor, holder = state
        time = self.bin(k) if self.time_coupling else torch.zeros_like(scene)
        context = torch.cat([scene, anchor, time], -1)
        cell = self.cell_person(player) + self.cell_context(context)[:, None]
        if self.has_pair:
            cell = cell + self.pair_person(player * holder[:, None])
        cell = self.cell_out(F.gelu(cell[:, :, None] + self.cell_zone(self.out_zone.weight))).squeeze(-1)
        cell = cell.masked_fill(~d["valid"][:, :, None], -1e9).flatten(1).log_softmax(1).reshape(-1, 24, 9)
        h = self.action_context(context)[:, None]
        if self.actor_action_coupling:
            h = self.action_person(player) + h
        else:
            h = h.expand(-1, player.shape[1], -1)
        logits = self.action_out(F.gelu(h[:, :, None] + self.action_zone(self.out_zone.weight)))
        return cell, logits.log_softmax(-1)
