"""Choice of checkpoint and temperature on held-out training games."""

import numpy as np
import torch
from torch.nn import functional as F


def checkpoint_choice(curve, metric):
    """Among the checkpoints whose NLL lies within one match-clustered standard error of the lowest, the one with
    the highest metric (ties: lower NLL, then fewer epochs)."""
    best = min(curve, key=lambda r: r["nll"])
    counts = np.array(best["counts"])
    eligible = []
    for r in curve:
        delta = np.array(r["games"]) - best["games"]
        # Paired, match-clustered standard error of the difference in query-weighted means.
        residual = counts * (delta - np.average(delta, weights=counts)) / counts.mean()
        se = residual.std(ddof=1) / len(counts) ** 0.5
        if r["nll"] - best["nll"] <= se + 1e-9:
            eligible.append(r)
    return max(eligible, key=lambda r: (r[metric], -r["nll"], -r["epoch"]))


def select_temp(lp, y, grid):
    """Temperature from the grid that minimizes the NLL of held-out log-probabilities."""
    x = torch.from_numpy(lp)
    labels = torch.from_numpy(y).long()
    return min(grid, key=lambda t: F.cross_entropy(x / t, labels).item())


def temperature_grid(cfg):
    return [2 ** (k / cfg["steps_per_doubling"]) for k in range(-cfg["steps_per_doubling"], cfg["steps_per_doubling"] + 1)]
