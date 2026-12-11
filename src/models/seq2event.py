"""Seq2Event (Simpson et al., KDD 2022): a Transformer encoder over the event history and heads for the action class
and the location of the next record."""

import torch
from torch import nn
from torch.nn import functional as F

from eventdata.schema import ACTIONS
from models.encoders import attention_inputs, positional_encoding

# Eight native event codes per team (pass, cross, shot, dribble, ... and a code for records without tags), two teams.
CODES = 16


class Seq2EventHistory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb = nn.Embedding(CODES, cfg["action_embedding"], scale_grad_by_freq=True)
        self.lin0 = nn.Linear(10, cfg["continuous_embedding"])
        width = cfg["action_embedding"] + cfg["continuous_embedding"]
        layer = nn.TransformerEncoderLayer(width, cfg["heads"], cfg["ffn"], cfg["dropout"], batch_first=True)
        self.seqnet = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
        self.lin1 = nn.Linear(width, cfg["readout"])
        self.out_width = cfg["readout"]

    def forward(self, b):
        v = b["valid"]
        cat = b["actions"].long().masked_fill(~v, 0)
        num = b["continuous"].masked_fill(~v[..., None], 0.0)
        x = torch.cat([self.emb(cat), self.lin0(num)], -1)
        x, safe, empty = attention_inputs(x, v)
        x = x + positional_encoding(x.shape[1], x.shape[2], x.device, x.dtype)[None]
        h = self.seqnet(x, src_key_padding_mask=~safe)[:, -1]
        return F.relu(self.lin1(h)).masked_fill(empty[:, None], 0.0)


class Seq2Event(nn.Module):
    """Encoder output concatenated with the half and match time (66 values) feeds the action and location heads."""

    def __init__(self, cfg):
        super().__init__()
        self.encoder = Seq2EventHistory(cfg)
        width = cfg["readout"] + 2
        self.event = nn.Linear(width, len(ACTIONS))
        self.location = nn.Linear(width, 2)
