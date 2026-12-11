"""Stratified randomization for persistence, delete-one-whole-match intervals and paired contrasts."""

import numpy as np
from scipy.stats import norm

from evaluation.ioe_edge_stats import INTERACTION, TOTAL, identification, period_stats, rates, shrink, team_metrics


def permute_component(historical, outcome, opportunities, teams, strata, keep, reps, seed):
    """Condition on the cutoff stratum and team. Shuffle the rate together with its precision weight."""
    rng = np.random.default_rng(seed)
    sums, counts = np.zeros(reps), np.zeros(reps, int)
    movable = 0
    for team in np.unique(teams[keep]):
        ix = np.flatnonzero(keep & (teams == team))
        x, y, w, s = historical[ix], outcome[ix], opportunities[ix], strata[ix]
        if len(ix) < 2 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
            continue
        groups = [np.flatnonzero(s == v) for v in np.unique(s)]
        movable += sum(len(g) for g in groups if len(g) > 1)
        for a in range(0, reps, 128):
            sl = slice(a, min(a + 128, reps))
            order = np.tile(np.arange(len(ix)), (sl.stop - a, 1))
            for g in groups:
                if len(g) > 1:
                    order[:, g] = rng.permuted(order[:, g], axis=1)
            ww, yy = w[order], y[order]
            xc = x[None, :] - (ww * x).sum(1)[:, None] / w.sum()
            yc = yy - np.average(y, weights=w)
            den = np.sqrt((ww * xc**2).sum(1) * (ww * yc**2).sum(1))
            if not np.all(den > 0):
                raise ValueError("Degenerate permutation with nonconstant supported inputs")
            sums[sl] += (ww * xc * yc).sum(1) / den
            counts[sl] += 1
    return np.divide(sums, counts, out=np.full(reps, np.nan), where=counts > 0), movable


def stratified_tests(a, b, ids, cohorts, teams, strata, cfg, points):
    eb, _ = shrink(rates(a), a, cohorts[0], ids[0])
    late = rates(b)
    result = {}
    for k, name in [(TOTAL, "eb_total"), (INTERACTION, "eb_interaction")]:
        use = cohorts[0] & cohorts[1]
        if k == INTERACTION:
            use = use & ids[0] & ids[1]
        sims, movable = permute_component(
            eb[:, k], late[:, k], b[:, 0], teams, strata, use, cfg["replicates"], cfg["seed"] + k
        )
        ok = np.isfinite(sims)
        p = (
            (1 + np.count_nonzero(sims >= points[name] - 1e-13)) / (1 + len(sims))
            if ok.all() and np.isfinite(points[name])
            else None
        )
        result[name] = dict(
            p_one_sided=p,
            movable_lines=movable,
            draws=len(sims),
            undefined=int((~ok).sum()),
            null_mean=float(sims[ok].mean()) if ok.any() else None,
        )
    return result


def jackknife(tab, cells, stats, ids, cohorts, picked, sizes):
    rows = []
    for p, n in enumerate(sizes):
        g, c, d = tab.periods[p]
        values = []
        for game in range(n):
            changed = cells[p].copy()
            keep = g == game
            np.add.at(changed, c[keep], -d[keep])
            changed[changed[:, 0] == 0, :] = 0
            aa, ii = list(stats), list(ids)
            aa[p] = period_stats(changed, tab.bounds, tab.index, True)
            ii[p] = identification(changed, tab)
            m = team_metrics(*aa, *ii, *cohorts, tab.ebounds, picked)[:, :-1]
            count = np.isfinite(m).sum(0)
            values.append(np.divide(np.nansum(m, 0), count, out=np.full(m.shape[1], np.nan), where=count > 0))
        rows.append(np.asarray(values))
    return rows


def fisher(x):
    return np.arctanh(np.clip(x, -1 + 1e-12, 1 - 1e-12))


def jk_variance(deletes):
    return sum((len(z) - 1) / len(z) * np.sum((z - z.mean()) ** 2) for z in deletes)


def corr_intervals(point, deletes, cols):
    z0 = fisher(point)
    z = [fisher(v) for v in deletes]
    metrics, paired = {}, {}
    crit = norm.ppf(0.975)
    for k, col in enumerate(cols):
        ci = None
        if np.isfinite(z0[k]) and all(np.isfinite(v[:, k]).all() for v in z):
            band = crit * np.sqrt(jk_variance([v[:, k] for v in z]))
            ci = np.tanh(z0[k] + np.array([-band, band])).tolist()
        metrics[col] = dict(point=float(point[k]) if np.isfinite(point[k]) else None, ci=ci)
    for i, col in enumerate(cols):
        tag, key = col.split("_", 1)
        if key in ("total", "interaction"):
            continue
        j = cols.index(tag + "_total")
        finite = np.isfinite(point[[i, j]]).all()
        dx = float(point[j] - point[i]) if finite else None
        dz = float(z0[j] - z0[i]) if finite else None
        ci = zc = None
        if metrics[col]["ci"] is not None and metrics[cols[j]]["ci"] is not None:
            band = crit * np.sqrt(
                jk_variance([(1 - point[j] ** 2) * v[:, j] - (1 - point[i] ** 2) * v[:, i] for v in z])
            )
            zb = crit * np.sqrt(jk_variance([v[:, j] - v[:, i] for v in z]))
            ci = [dx - band, dx + band]
            zc = [dz - zb, dz + zb]
        paired[cols[j] + "_minus_" + col] = dict(point=dx, ci=ci, fisher_difference=dz, fisher_ci=zc)
    return metrics, paired
