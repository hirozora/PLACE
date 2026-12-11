"""Combine the event model and the action-conditioned actor forecasts."""

import numpy as np

from eventdata.schema import ACTIONS
from evaluation.metrics import align


def two_stage(ev, directory, event):
    """Joint forecast of the pipeline: the event model's action distribution times the action-conditioned actor
    distribution of every action."""
    with np.load(directory / "keys.npz") as keys:
        align(keys, ev.meta, ev.unique)
    conditional = np.load(directory / "forecast.npy", mmap_mode="r")
    assert conditional.shape == (len(event), len(ACTIONS), 24)
    joint = np.empty((len(event), 24, len(ACTIONS)), "f")
    for i in range(0, len(event), 2048):
        ix = slice(i, i + 2048)
        q = conditional[ix]
        if not np.isfinite(q).all() or (q < 0).any():
            raise ValueError("Invalid conditional probabilities")
        np.testing.assert_allclose(q.sum(-1), 1, atol=2e-6)
        joint[ix] = q.transpose(0, 2, 1) * event[ix, None, :]
    if max(float(np.abs(joint.sum(1) - event).max()), float(np.abs(joint.sum((1, 2)) - 1).max())) > 2e-6:
        raise ValueError("Invalid two-stage marginal or total")
    return joint
