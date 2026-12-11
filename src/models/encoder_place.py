"""A native event encoder with the two-layer PLACE candidate representation and full marked likelihood."""

import torch
from torch import nn

from models.lem import LEM
from models.nmstpp import NMSTPPHistory
from models.place import Place
from models.seq2event import Seq2EventHistory

NATIVE = {
    "seq2event": ("seq_cat", "seq_cont", "seq_valid", "seq_query"),
    "nmstpp": ("nm_cat", "nm_cont", "nm_valid", "nm_area", "nm_query"),
    "lem": ("history", "state"),
}
CANDIDATES = ("roster", "valid", "member", "reference", "home", "mem_action", "mem_zone", "mem_age", "mem_earlier")


class EncoderPlace(Place):
    def __init__(self, family, encoders, lem_rows, bounds, cfg):
        if (cfg["width"], cfg["heads"], cfg["history"]) != (64, 4, True):
            raise ValueError("Expected the full width-64 four-head candidate representation with in-match history")
        if (
            cfg["layers"],
            cfg["encoding"],
            cfg["profile"],
            cfg["pairwise"],
            cfg["window"],
            cfg["actor_action_coupling"],
            cfg["time_coupling"],
        ) != (2, "separate", False, False, "full", True, True):
            raise ValueError(
                "The encoder comparison requires the two-layer PLACE with its full decoder and no profiles"
            )
        super().__init__(
            bounds,
            cfg["width"],
            cfg["layers"],
            cfg["heads"],
            cfg["pairwise"],
            **{
                k: cfg[k]
                for k in ("encoding", "profile", "history", "window", "actor_action_coupling", "time_coupling")
            }
        )
        # The native encoder replaces the PLACE scene/window branch. Its output supplies both decoder contexts.
        del (
            self.scene,
            self.subtype,
            self.zone,
            self.direction,
            self.event_age,
            self.offset,
            self.order,
            self.on_ball,
        )
        del self.profile
        self.family = family
        if family == "seq2event":
            self.native = Seq2EventHistory(encoders[family])
            native_width, features = self.native.out_width + 2, 10
        elif family == "nmstpp":
            self.native = NMSTPPHistory(encoders[family])
            native_width, features = self.native.out_width + 5, 6
        elif family == "lem":
            self.native, self.lem_rows = LEM(), lem_rows
            del self.native.third, self.native.output
            native_width = self.native.second.out_features
        else:
            raise ValueError(family)
        if family != "lem":
            self.register_buffer("mean", torch.zeros(features))
            self.register_buffer("scale", torch.ones(features))
        self.context_from_native = nn.Linear(native_width, 2 * self.width)

    def native_state(self, d):
        if self.family == "lem":
            hist = d["history"].float().clone()
            hist[:, self.lem_rows :] = -1
            x = torch.cat((d["state"].float(), hist.flatten(1)), 1)
            return self.native.activate(self.native.second(self.native.activate(self.native.first(x))))
        f = "seq" if self.family == "seq2event" else "nm"
        inputs = dict(
            actions=d[f + "_cat"], valid=d[f + "_valid"], continuous=(d[f + "_cont"] - self.mean) / self.scale
        )
        if f == "nm":
            inputs["zones"] = d["nm_area"]
        return torch.cat((self.native(inputs), d[f + "_query"]), 1)

    def state(self, d):
        scene, anchor = self.context_from_native(self.native_state(d)).chunk(2, 1)
        p = self.players(d)
        # PLACE uses a separate-attention mask. On its candidate branch this is attention over the 24 candidates.
        relations = p.new_zeros((len(p), 24, 24, 3))
        for layer in self.encoder:
            p = layer(p, relations, d["valid"], None)
        p = self.norm(p)
        member = d["member"].float()
        holder = (p * member[..., None]).sum(1) / member.sum(1, keepdim=True)
        return scene, p, anchor, holder
