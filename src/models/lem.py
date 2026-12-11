"""Field-wise large events model (Mendes-Neves et al.): a multilayer perceptron over the match state and the most
recent records that predicts the fields of the next record with 101 sigmoid outputs."""

import torch
from torch import nn
from torch.nn import functional as F


class LEM(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(17 + 32 * 6, 196)
        self.second = nn.Linear(196, 196)
        self.third = nn.Linear(196, 196)
        self.output = nn.Linear(196, 101)

    def activate(self, x):
        return F.dropout(F.relu(x), 0.3, self.training)

    def decoder(self, r):
        return self.output(self.activate(self.third(r)))

    def forward(self, x):
        """Logits of the next record's fields (used in the field-wise pretraining)."""
        h = self.second(self.activate(self.first(x)))
        return self.decoder(self.activate(h))
