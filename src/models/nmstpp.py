"""NMSTPP (Yeung et al., Applied Intelligence 2025): a Transformer encoder layer over the event history and linear
heads for the waiting time, the zone and the action of the next record."""

import torch
from torch import nn

from eventdata.schema import ACTIONS
from models.encoders import attention_inputs, positional_encoding

# Six native event codes per team, two teams; twenty zones and a code for unknown locations.
CODES = 12
ZONES = 21


class NMSTPPHistory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb_act = nn.Embedding(CODES, 5, scale_grad_by_freq=True)
        self.emb_zone = nn.Embedding(ZONES, 20, scale_grad_by_freq=True)
        self.lin0 = nn.Linear(6, 6)
        self.encoder_layer = nn.TransformerEncoderLayer(31, cfg["heads"], cfg["ffn"], cfg["dropout"], batch_first=True)
        self.lin_relu = nn.Linear(31, 31)  # linear, without an activation, as in the published implementation
        self.out_width = 31

    def forward(self, b):
        v = b["valid"]
        x = torch.cat([self.emb_act(b["actions"].long().masked_fill(~v, 0)),
                       self.emb_zone(b["zones"].long().masked_fill(~v, 0)),
                       self.lin0(b["continuous"].masked_fill(~v[..., None], 0.0))], -1)
        x, safe, empty = attention_inputs(x, v)
        x = x + positional_encoding(x.shape[1], x.shape[2], x.device, x.dtype)[None]
        h = self.encoder_layer(x, src_key_padding_mask=~safe)[:, -1]
        return self.lin_relu(h).masked_fill(empty[:, None], 0.0)


class NMSTPP(nn.Module):
    """The encoder output with five query values (36) and the waiting time (37) feed the zone head; the zone logits
    and the same inputs (57) feed the action head. The heads are linear, as released."""

    def __init__(self, cfg):
        super().__init__()
        self.encoder = NMSTPPHistory(cfg)
        self.region = nn.Sequential(nn.Linear(37, 36), nn.Linear(36, 20))
        self.action = nn.Sequential(nn.Linear(57, 56), nn.Linear(56, 56), nn.Linear(56, len(ACTIONS)))
