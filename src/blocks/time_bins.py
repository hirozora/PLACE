"""Bounds of the waiting-time bins and the pairing threshold, derived from the training matches."""

import numpy as np

from blocks.visibility import pair_gaps


def waiting_bounds(events, games, half_end, quantiles=8):
    """Interior bounds of the waiting-time bins: the linear quantiles of the waits between consecutive distinct
    times of on-ball records in the games, rounded to 0.1 s."""
    e = events.loc[events.game.between(*games, inclusive="left") & events.action.ge(0) & events.sec.lt(half_end)]
    anchors = e[["match_id", "period", "sec"]].drop_duplicates().sort_values(["match_id", "period", "sec"])
    waits = anchors.groupby(["match_id", "period"]).sec.diff().dropna()
    bounds = np.round(np.quantile(waits, np.arange(1, quantiles) / quantiles, method="linear"), 1)
    if not np.all(np.diff(np.r_[0, bounds]) > 0):
        raise ValueError(f"Non-increasing bounds: {bounds}")
    return bounds.tolist(), len(waits)


def pairing_threshold(events, games, quantile):
    """Quantile of the time between the two records of a duel pair in the games."""
    gaps = [pair_gaps(h.reset_index(drop=True)) for _, h in
            events.loc[events.game.between(*games, inclusive="left")].groupby(["game", "period"])]
    return float(np.quantile(np.concatenate(gaps), quantile))
