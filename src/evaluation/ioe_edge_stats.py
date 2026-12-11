"""Period aggregation, margin fitting and the paired whole-match bootstrap."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from evaluation.ioe_edge_data import KEY

METHODS = ("total", "interaction", "raw", "strength", "position", "position_side")
TOTAL, INTERACTION, RAW, STRENGTH, POSITION, POSITION_SIDE = range(6)
STATS = ["n", "actual", "expected", "variance", "position", "position_side"]


@njit(nogil=True, cache=True)
def feasible(base, obs, r, c):
    """Feasible support at the observed margins. A zero cell can gain flow iff its residual arc lies on a cycle."""
    nr = r.max() + 1
    size = nr + c.max() + 1
    ds = np.zeros(size + 1, np.int64)
    dt = np.zeros_like(ds)
    for k in range(len(r)):
        if base[k] > 0:
            a, b = r[k], nr + c[k]
            ds[a + 1] += 1
            dt[b + 1] += 1
            if obs[k] > 0:
                ds[b + 1] += 1
                dt[a + 1] += 1
    ds = np.cumsum(ds)
    dt = np.cumsum(dt)
    p, s = ds[:-1].copy(), dt[:-1].copy()
    forward, back = np.empty(ds[-1], np.int64), np.empty(dt[-1], np.int64)
    for k in range(len(r)):
        if base[k] > 0:
            a, b = r[k], nr + c[k]
            forward[p[a]], back[s[b]] = b, a
            p[a] += 1
            s[b] += 1
            if obs[k] > 0:
                forward[p[b]], back[s[a]] = a, b
                p[b] += 1
                s[a] += 1
    visited = np.zeros(size, np.bool_)
    order, stack = np.empty(size, np.int64), np.empty(size, np.int64)
    idx = ds[:-1].copy()
    n = 0
    for root in range(size):
        if visited[root]:
            continue
        visited[root] = True
        top = 0
        stack[top] = root
        while top >= 0:
            u = stack[top]
            if idx[u] == ds[u + 1]:
                order[n] = u
                n += 1
                top -= 1
            else:
                v = forward[idx[u]]
                idx[u] += 1
                if not visited[v]:
                    visited[v] = True
                    top += 1
                    stack[top] = v
    cc = np.full(size, -1)
    for i in range(size - 1, -1, -1):
        root = order[i]
        if cc[root] >= 0:
            continue
        top = 0
        stack[0] = root
        cc[root] = root
        while top >= 0:
            u = stack[top]
            top -= 1
            for k in range(dt[u], dt[u + 1]):
                v = back[k]
                if cc[v] < 0:
                    cc[v] = root
                    top += 1
                    stack[top] = v
    return (base > 0) & (cc[r] == cc[nr + c])


@njit(nogil=True, cache=True)
def scaled_cells(logbase, r, c, target_r, target_c, v):
    top = np.full(len(target_r), -np.inf)
    for k in range(len(r)):
        top[r[k]] = max(top[r[k]], logbase[k] + v[c[k]])
    den = np.zeros(len(target_r))
    x = np.empty(len(r))
    for k in range(len(r)):
        x[k] = np.exp(logbase[k] + v[c[k]] - top[r[k]])
        den[r[k]] += x[k]
    objective = -np.dot(target_c, v)
    for i in range(len(den)):
        if den[i] > 0:
            objective += target_r[i] * (top[i] + np.log(den[i]))
    for k in range(len(r)):
        x[k] *= target_r[r[k]] / den[r[k]]
    return x, objective


@njit(nogil=True, cache=True)
def rake(base, obs, r0, c0):
    """Multiplicative row/column fit on its feasible support. Profile out rows and solve for column log-multipliers."""
    support = np.flatnonzero(feasible(base, obs, r0, c0))
    out = np.zeros(len(base))
    if not len(support):
        return out
    ix = support[np.argsort(r0[support])]
    r, c = r0[ix], c0[ix]
    nr, nc = r.max() + 1, c.max() + 1
    rt, ct = np.zeros(nr), np.zeros(nc)
    stop = np.zeros(nr + 1, np.int64)
    parent = np.arange(nr + nc)
    for k in range(len(ix)):
        i, j = r[k], c[k]
        rt[i] += obs[ix[k]]
        ct[j] += obs[ix[k]]
        stop[i + 1] += 1
        parent[root(parent, i)] = root(parent, nr + j)
    stop = np.cumsum(stop)
    # Fix one column multiplier per connected component (its absolute level is unidentifiable).
    seen = np.zeros(len(parent), np.bool_)
    free = np.zeros(nc, np.bool_)
    for j in range(nc):
        if ct[j] > 0:
            g = root(parent, nr + j)
            free[j] = seen[g]
            seen[g] = True
    fj = np.flatnonzero(free)
    logb = np.log(base[ix])
    v = np.zeros(nc)
    for iteration in range(100):
        x, value = scaled_cells(logb, r, c, rt, ct, v)
        gradient = -ct.copy()
        for k in range(len(ix)):
            gradient[c[k]] += x[k]
        if np.max(np.abs(gradient)) < 5e-8:
            out[ix] = x
            return out
        H = np.diag(gradient + ct)
        for i in range(nr):
            for k in range(stop[i], stop[i + 1]):
                for m in range(stop[i], stop[i + 1]):
                    H[c[k], c[m]] -= x[k] * x[m] / rt[i]
        delta = np.zeros(nc)
        hs = np.ascontiguousarray(H[fj, :][:, fj])
        for z in range(len(fj)):
            hs[z, z] += 1e-12
        delta[fj] = np.linalg.solve(hs, -gradient[fj])
        slope = np.dot(gradient, delta)
        step = 1.0
        for trial in range(60):
            _, candidate = scaled_cells(logb, r, c, rt, ct, v + step * delta)
            if candidate <= value + 1e-4 * step * slope + 1e-10:
                break
            step *= 0.5
        v += step * delta
    raise ValueError("Multiplicative fit did not attain the registered margins")


@njit(nogil=True, cache=True)
def root(parent, u):
    while parent[u] != u:
        parent[u] = parent[parent[u]]
        u = parent[u]
    return u


@njit(nogil=True, cache=True)
def identifiable(base, obs, r, c, h, edge):
    """Removing destination j, exchanges within a connected component must involve distinct senders."""
    use = np.flatnonzero(feasible(base, obs, r, c))
    nr = r.max() + 1
    size = nr + c.max() + 1
    result = np.zeros(edge.max() + 1, np.bool_)
    for j in np.unique(c[use]):
        parent = np.arange(size)
        for k in use:
            if c[k] != j:
                parent[root(parent, r[k])] = root(parent, nr + c[k])
        sender = np.full(size, -1)
        for k in use:
            if c[k] == j:
                g = root(parent, r[k])
                if sender[g] == -1:
                    sender[g] = h[k]
                elif sender[g] != h[k]:
                    sender[g] = -2
        for k in use:
            if c[k] == j and sender[root(parent, r[k])] == -2:
                result[edge[k]] = True
    return result


@dataclass
class Layout:
    cells: pd.DataFrame
    edges: pd.DataFrame
    bounds: np.ndarray
    ebounds: np.ndarray
    index: tuple
    periods: tuple


def layout(ed, start, cut, stop):
    cells = ed[KEY + ["role", "side"]].drop_duplicates().sort_values(KEY + ["role", "side"]).reset_index(drop=True)
    edges = cells[KEY].drop_duplicates().reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(edges)
    ei = idx.get_indexer(pd.MultiIndex.from_frame(cells[KEY]))
    index = np.empty((4, len(cells)), dtype=np.int64)
    index[0] = ei
    for _, f in cells.groupby("team", sort=False):
        k = f.index
        index[1, k] = pd.factorize(f.h, sort=True)[0]
        index[2, k] = pd.factorize(f.j, sort=True)[0]
        index[3, k] = pd.factorize(pd.MultiIndex.from_frame(f[["h", "role", "side"]]), sort=True)[0]
    bounds, ebounds = [
        np.r_[0, np.cumsum(x.groupby("team", sort=False).size().to_numpy())] for x in (cells, edges)
    ]
    cellid = pd.MultiIndex.from_frame(cells)
    periods = []
    for lo, hi in ((start, cut), (cut, stop)):
        f = ed.loc[ed.game.between(lo, hi - 1)]
        periods.append(
            (
                f.game.to_numpy(np.int64) - lo,
                cellid.get_indexer(pd.MultiIndex.from_frame(f[cells.columns])),
                np.ascontiguousarray(f[STATS], dtype=np.float64),
            )
        )
    return Layout(cells, edges, bounds, ebounds, tuple(index), tuple(periods))


@njit(nogil=True, cache=True)
def pool(g, cell, data, weights, size):
    out = np.zeros((size, data.shape[1]))
    for k in range(len(g)):
        w = weights[g[k]]
        if w:
            for s in range(data.shape[1]):
                out[cell[k], s] += w * data[k, s]
    return out


@njit(nogil=True, cache=True)
def period_stats(cell, bounds, idx, need_strength):
    e, h, j, hr = idx
    # N, O, R, V, position, fitted player margins and fitted strengths.
    out = np.zeros((e[-1] + 1, 8))
    for t in range(len(bounds) - 1):
        lo, hi = bounds[t], bounds[t + 1]
        obs = cell[lo:hi, 1]
        m = rake(cell[lo:hi, 2], obs, hr[lo:hi], j[lo:hi])
        if need_strength:
            d = rake(cell[lo:hi, 0], obs, h[lo:hi], j[lo:hi])
        for k in range(lo, hi):
            i = e[k]
            for s in range(5):
                out[i, s] += cell[k, s]
            out[i, 7] += cell[k, 5]
            out[i, 5] += m[k - lo]
            if need_strength:
                out[i, 6] += d[k - lo]
    return out


def identification(cell, tab):
    e, h, j, hr = tab.index
    ident = np.zeros(len(tab.edges), bool)
    for a, b in zip(tab.bounds[:-1], tab.bounds[1:]):
        s = slice(a, b)
        ident[e[a] : e[b - 1] + 1] = identifiable(cell[s, 2], cell[s, 1], hr[s], j[s], h[s], e[s] - e[a])
    return ident


@njit(nogil=True, cache=True)
def rates(stats):
    x = np.zeros((len(stats), 6))
    for i in range(len(stats)):
        n, o, r, _, p, m, d, ps = stats[i]
        if n > 0:
            x[i] = np.array([o - r, o - m, o, o - d, o - p, o - ps]) * (100 / n)
    return x


@njit(nogil=True, cache=True)
def shrink(x, stats, eligible, ident):
    out = np.zeros_like(x)
    prior = np.zeros((x.shape[1], 2))
    for k in range(x.shape[1]):
        keep = eligible & (stats[:, 0] > 0)
        if k == INTERACTION:
            keep = keep & ident
        n = stats[keep, 0]
        if not len(n):
            continue
        center = 100 * stats[keep, 1].sum() / n.sum() if k == RAW else 0.0
        v = 10000 * stats[keep, 3] / n**2
        tau = max(0.0, np.mean((x[keep, k] - center) ** 2 - v))
        prior[k] = np.array([center, tau])
        for i in range(len(stats)):
            if stats[i, 0] > 0:
                vi = 10000 * stats[i, 3] / stats[i, 0] ** 2
                out[i, k] = center + ((x[i, k] - center) * tau / (tau + vi) if tau + vi > 0 else 0.0)
    return out, prior


def freeze_lists(edges, early, eb, ident, minimum, top, minutes):
    eligible = early[:, 0] >= minimum
    per90 = np.divide(eb[:, 0] * early[:, 0] * 0.9, minutes, out=np.full(len(eb), np.nan), where=minutes > 0)
    f = edges.copy()
    f["early_n"] = early[:, 0]
    for k, key in enumerate(METHODS):
        f[key] = eb[:, k]
    f["practical"] = per90
    picks = []
    for method in [*METHODS, "practical"]:
        keep = eligible & (ident if method == "interaction" else True) & np.isfinite(f[method])
        z = f[keep].sort_values(["team", method, "early_n", "h", "j"], ascending=[True, False, False, True, True])
        z = z.groupby("team", sort=False).head(top).copy()
        z["edge"] = z.index
        z["method"] = method
        z["rank"] = z.groupby("team").cumcount() + 1
        z["ranking_score"] = z[method]
        picks.append(z[["edge", "method", "team", "h", "j", "rank", "ranking_score"]])
    return pd.concat(picks, ignore_index=True), per90


@njit(nogil=True, cache=True)
def weighted_corr(x, y, w):
    ss = w.sum()
    if ss <= 0 or len(w) < 2:
        return np.nan
    dx = x - (w * x).sum() / ss
    dy = y - (w * y).sum() / ss
    xx, yy = np.dot(w, dx * dx), np.dot(w, dy * dy)
    if xx <= 1e-20 * ss or yy <= 1e-20 * ss:
        return np.nan
    return np.dot(w, dx * dy) / np.sqrt(xx * yy)


@njit(nogil=True, cache=True)
def team_metrics(a, b, ident0, ident1, cohort0, cohort1, bounds, picked):
    raw = rates(a)
    eb, _ = shrink(raw, a, cohort0, ident0)
    late = rates(b)
    methods = raw.shape[1]
    scores = np.full((len(bounds) - 1, 2 * methods + 1), np.nan)
    for t in range(len(bounds) - 1):
        lo, hi = bounds[t], bounds[t + 1]
        for k in range(methods):
            keep = cohort0[lo:hi] & cohort1[lo:hi] & (a[lo:hi, 0] > 0) & (b[lo:hi, 0] > 0)
            if k == INTERACTION:
                keep = keep & ident0[lo:hi] & ident1[lo:hi]
            ix = np.flatnonzero(keep) + lo
            y = late[ix, INTERACTION if k == INTERACTION else TOTAL]
            w = b[ix, 0]
            scores[t, k] = weighted_corr(eb[ix, k], y, w)
            scores[t, k + methods] = weighted_corr(raw[ix, k], y, w)
        sel = np.flatnonzero(picked[lo:hi] & ident1[lo:hi]) + lo
        n = b[sel, 0].sum()
        if n > 0:
            scores[t, -1] = 100 * (b[sel, 1] - b[sel, 5]).sum() / n
    return scores


@njit(nogil=True, cache=True)
def list_draws(weights, period, bounds, idx, picked):
    # The list was frozen in the first period. Only the later whole matches are resampled.
    g, c, d = period
    e, h, j, hr = idx
    result = np.full(len(weights), np.nan)
    for i in range(len(weights)):
        cell = pool(g, c, d, weights[i], bounds[-1])
        team_sum, teams = 0.0, 0
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            s = slice(lo, hi)
            obs = cell[s, 1]
            edge = e[s] - e[lo]
            identified = identifiable(cell[s, 2], obs, hr[s], j[s], h[s], edge)
            use = picked[e[s]] & identified[edge]
            n = cell[s, 0][use].sum()
            if n > 0:
                margin = rake(cell[s, 2], obs, hr[s], j[s])
                team_sum += 100 * (obs[use] - margin[use]).sum() / n
                teams += 1
        if teams:
            result[i] = team_sum / teams
    return result


def bootstrap_list(tab, picked, cfg, n_games, workers):
    rng = np.random.default_rng(cfg["seed"])
    w = rng.multinomial(n_games, np.full(n_games, 1 / n_games), size=cfg["replicates"])
    args = (tab.periods[1], tab.bounds, tab.index, picked)
    first = list_draws(w[:1], *args)

    def chunk(a):
        return list_draws(w[a : a + 32], *args)

    with ThreadPoolExecutor(workers) as ex:
        return np.concatenate([first, *ex.map(chunk, range(1, len(w), 32))])
