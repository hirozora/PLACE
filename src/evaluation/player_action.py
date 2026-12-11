"""Player-action forecast: the event-then-actor pipeline and the decomposition of its difference to our model."""

import numpy as np
import pandas as pd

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


def decomposition(losses, model, own="own_marginals", reps=10000, seed=20260715):
    """total = loss(two_stage) - loss(model) splits into the marginal difference loss(independent) -
    loss(own) and the coupling difference [loss(own) - loss(model)] - [loss(independent) - loss(two_stage)].

    The seeds are averaged on identical queries, and all terms are resampled with the same matches.
    """
    names = [model, own, "independent", "two_stage"]
    output = {}
    for metric in ("pair", "given"):
        sub = losses.loc[(losses.metric == metric) & losses.model.isin(names)]
        sums = sub.pivot(index=["game", "seed"], columns="model", values="sum")[names]
        counts = sub.pivot(index=["game", "seed"], columns="model", values="count")[names]
        if sums.isna().any().any() or counts.isna().any().any() or len(sums.index.unique("seed")) != 3:
            raise ValueError("Incomplete panels")
        if not (counts.eq(counts[model], axis=0).all().all() and (sums.groupby(level="game").size() == 3).all()
                and (counts.groupby(level="game").nunique() == 1).all().all()):
            raise ValueError("Counts differ between models or seeds")
        bygame = sums.groupby(level="game").mean()
        n = counts[model].groupby(level="game").first()
        j, o, i, t = (bygame[k] for k in names)
        contrast = pd.DataFrame(dict(total_difference=t - j, marginal_difference=i - o, joint_coupling=o - j,
                                     two_stage_coupling=i - t, coupling_difference=(o - j) - (i - t)))
        np.testing.assert_allclose(contrast.total_difference,
                                   contrast.marginal_difference + contrast.coupling_difference, atol=1e-10)
        values = contrast.sum() / n.sum()
        stats = {k: dict(point=float(v), queries=int(n.sum()), games=int((n > 0).sum())) for k, v in values.items()}
        w = np.random.default_rng(seed).multinomial(len(n), np.ones(len(n)) / len(n), size=reps)
        w = w[(w @ n.to_numpy()) > 0]
        sample = (w @ contrast.to_numpy()) / (w @ n.to_numpy())[:, None]
        for k, (low, high) in zip(contrast.columns, np.quantile(sample, [0.025, 0.975], axis=0).T):
            stats[k]["ci"] = [float(low), float(high)]
        output[metric] = stats
    return output
