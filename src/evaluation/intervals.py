"""Paired bootstrap of whole matches."""

import numpy as np
from scipy.stats import norm


def interval(delta, game, reps=10000, seed=20260715, family=1):
    """Query-weighted mean of the per-query differences and its percentile interval from resampled matches.

    Entries that are not finite are left out. With family > 1 the interval is Bonferroni-adjusted. mde80 is the
    difference detectable with 80% power at the interval's level.
    """
    games, idx = np.unique(game, return_inverse=True)
    keep = np.isfinite(delta)
    count = np.bincount(idx[keep], minlength=len(games))
    sums = np.bincount(idx[keep], weights=delta[keep], minlength=len(games))
    if not count.sum():
        raise ValueError("No comparable observations")
    W = np.random.default_rng(seed).multinomial(len(games), np.full(len(games), 1 / len(games)), size=reps)
    n = W @ count
    sample = (W[n > 0] @ sums) / n[n > 0]
    a = 0.025 / family
    lo, hi = np.quantile(sample, [a, 1 - a])
    return dict(point=float(sums.sum() / count.sum()), ci=[float(lo), float(hi)], queries=int(count.sum()),
                games=int((count > 0).sum()), mde80=float((norm.ppf(1 - a) + norm.ppf(0.8)) * sample.std(ddof=1)))
