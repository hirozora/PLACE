"""Helpers of the native history encoders."""

import torch


def positional_encoding(length, width, device, dtype):
    pos = torch.arange(length, dtype=torch.float64, device=device)[:, None]
    col = torch.arange(width, device=device)
    angle = pos / 100.0 ** (2 * col.double() / width)
    return torch.where(col % 2 == 0, torch.sin(angle), torch.cos(angle)).to(dtype)


def attention_inputs(x, valid):
    """Zero the padded records; a history without records attends to its last position and gives a zero output."""
    safe = valid.clone()
    empty = ~valid.any(1)
    safe[empty, -1] = True
    return x.masked_fill(~valid[..., None], 0.0), safe, empty
