"""Involvement over expected (IOE) on cross-fitted forecasts, its split by the relation of the candidate to the anchor,
the participation-location-decision decomposition of shots, crosses and through balls, and the four validity checks.

Inputs: runs/crossfit/<model>/<fold>/<seed>/{forecast.npz, cells.npz} of the reference model R (PLACE with the
position group only) and of PLACE F. Average the candidate-action and cell probabilities over seeds. Score each query
with a unique target performed by a named candidate, including targets with an unknown zone. The pairs are the scored
queries with each of their named candidates.

For query q and named candidate i (y = 1 if i is the actor, a the action, z* the zone):
  m(i) = sum_s pair(i, s)          pi(i) = m(i) / sum_{j named} m(j)          P(s | i) = pair(i, s) / m(i)
  For an observed zone, P(s | i, z*) = cell(s) / sum cell. For an unknown zone use P(s | i), summing over zones.
Sums over the queries of a player (under R):
  Inv = sum y, xInv = sum pi, IOE = Inv - xInv; per 90 minutes on the pitch within the first 90 minutes; and the
  ratio Inv / xInv.
  Split by the relation of i to the anchor at the query time (the four parts add up to IOE): same (i performed a
  record at the query time), teammate and opponent of the anchor's team, and unidentified (the anchor's team is not
  unique).
  For an action class s: S - xS = participation + location + decision, where
    participation = sum (y - pi) P(s | i)        (split into the four parts)
    location      = sum y (P(s | i, z*) - P(s | i))
    decision      = sum y (1[a = s] - P(s | i, z*))
Checks:
  calibration             Inv / xInv of every position group, the expected calibration error of pi over ten
                          equal-frequency bins, and the totals of the three terms relative to the actual count of
                          every action class.
  signal                  dispersion D = mean z^2 over the players with enough minutes, z = IOE / sqrt(sum pi (1 - pi)),
                          against its distribution when the actors are drawn from R itself.
  stability               split-half correlation of IOE per 90 (each player's matches alternately by kickoff), with the
                          raw and group-adjusted involvement as comparators; the stability coefficient of Franks et al.
                          (2016); R^2 of the position groups.
  individual_information  correlation between the uplift of F, sum (pi_F - pi_R), and IOE, per 90.
Descriptive: the four parts (group ratios, dispersion and its null, split-half correlation, group R^2, correlations
between the parts); the PlayeRank scores of the data within position groups; team totals against goals and points.
Intervals resample matches; correlations across players resample players; a single player's interval resamples the
player's matches; the dispersion null redraws actors.
"""

import codecs
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eventdata.schema import ACTIONS
from eventdata.tables import GROUPS
from training.blocks import latest_cut

KEYS = ("game", "period", "sec", "target_id", "action", "slot", "zone")
OTHER = (11, 23)
PARTS = ("same", "teammate", "opponent", "unidentified")


def load_model(runs, name, folds, seeds):
    """Seed mixture of one model's forecasts on the held-out folds, in game order."""
    parts = []
    for fold in range(folds):
        runs_k = []
        for seed in seeds:
            folder = runs / name / str(fold) / str(seed)
            with np.load(folder / "forecast.npz") as f, np.load(folder / "cells.npz") as c:
                for key in KEYS:
                    np.testing.assert_array_equal(c[key], f[key])
                runs_k.append(dict(**{k: f[k] for k in KEYS}, pair=f["pair"], cell=c["cell"]))
        for run in runs_k[1:]:
            for key in KEYS:
                np.testing.assert_array_equal(run[key], runs_k[0][key])
        part = {key: runs_k[0][key] for key in KEYS}
        for key in ("pair", "cell"):
            part[key] = np.mean([run[key].astype(np.float64) for run in runs_k], 0)
        parts.append(part)
    out = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    order = np.argsort(out["game"], kind="stable")
    return {key: v[order] for key, v in out.items()}


def block_arrays(blocks, games):
    """Candidates of every query: roster, records at the query time, and the anchor's team."""
    fields = ("game", "period", "sec", "target_id", "roster", "member", "reference", "home", "unique_team")
    parts = {k: [] for k in fields}
    for g in games:
        with np.load(blocks / "queries" / f"{g:03}.npz") as f:
            n = len(f["sec"])
            parts["game"].append(np.full(n, g))
            for k in fields[1:]:
                parts[k].append(f[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def bank_groups(blocks, cuts):
    """Position group of a player at each game, from the bank of the latest cut at or before the game."""
    banks = {}
    for cut in cuts:
        with np.load(blocks / f"bank{cut}.npz") as b:
            banks[cut] = (b["ids"], b["group"])

    def lookup(game, player):
        cut = np.array([latest_cut(int(g), cuts) for g in game])
        out = np.full(len(game), -1)
        for c, (ids, group) in banks.items():
            take = cut == c
            ix = np.searchsorted(ids, player[take])
            if not np.array_equal(ids[ix], player[take]):
                raise ValueError("A candidate is missing from the player bank")
            out[take] = group[ix]
        return out

    return lookup


def scoring_rows(action, slot, named):
    """Queries with a unique target performed by a named candidate."""
    rows = np.flatnonzero((action >= 0) & (slot >= 0))
    return rows[named[rows, slot[rows]]]


def query_terms(x, q, i, actions):
    """Involvement and action probabilities conditional on the actor being a named candidate."""
    pair = x["pair"]
    mass = pair.sum(-1)
    named_mass = mass[q, i]
    if not np.all(named_mass > 0):
        raise ValueError("Named candidates need positive probability for the conditional action distribution")
    all_pi = np.zeros_like(mass)
    all_pi[q, i] = named_mass
    all_pi /= all_pi.sum(1, keepdims=True)
    pi = all_pi[q, i]
    s_idx = [ACTIONS.index(s) for s in actions]
    p_s = pair[q[:, None], i[:, None], s_idx] / named_mass[:, None]
    y = (x["slot"][q] == i).astype(np.float64)
    rows = np.arange(len(x["slot"]))
    actor = pair[rows, x["slot"]]
    p_actor = actor[:, s_idx] / actor.sum(-1, keepdims=True)
    p_cell = p_actor.copy()
    known = x["zone"] >= 0
    cell = x["cell"][known]
    p_cell[known] = cell[:, s_idx] / cell.sum(-1, keepdims=True)
    did = (x["action"][:, None] == np.array(s_idx)[None]).astype(np.float64)
    return dict(pi=pi, y=y, expected=pi[:, None] * p_s, participation=(y - pi)[:, None] * p_s,
                location=p_cell - p_actor, decision=did - p_cell, did=did, all_pi=all_pi)


def add(target, player_ix, match_ix, values):
    np.add.at(target, (player_ix, match_ix), values)


def bootstrap_weights(m, reps, seed):
    """Row 0: the sample; rows 1..reps: multinomial resamples of the m matches."""
    w = np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), size=reps)
    return np.vstack([np.ones(m), w])


def ratio_ci(W, num, den):
    """Match-bootstrap interval for a ratio. An empty denominator makes the corresponding estimate undefined."""
    a, b = W @ num, W @ den
    point = float(a[0] / b[0]) if b[0] > 0 else None
    ci = np.quantile(a[1:] / b[1:], [0.025, 0.975]).tolist() if np.all(b[1:] > 0) else None
    return dict(point=point, ci=ci)


def correlation(x, y):
    """Pearson correlation of every column pair of x and y (rows are players); non-finite rates are left out."""
    m = np.isfinite(x) & np.isfinite(y)
    n = m.sum(0)
    mx = np.where(m, x, 0).sum(0) / np.maximum(n, 1)
    my = np.where(m, y, 0).sum(0) / np.maximum(n, 1)
    dx, dy = np.where(m, x - mx, 0), np.where(m, y - my, 0)
    den = np.sqrt((dx * dx).sum(0) * (dy * dy).sum(0))
    return np.divide((dx * dy).sum(0), den, where=den > 0, out=np.full(den.shape, np.nan))


def player_bootstrap(x, y, replicates, seed):
    """Correlation across players with the interval from resampling players."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(replicates, len(x)))
    values = np.r_[correlation(x[:, None], y[:, None]), correlation(x[idx].T, y[idx].T)]
    draws = values[1:][np.isfinite(values[1:])]
    return dict(point=float(values[0]) if np.isfinite(values[0]) else None,
                ci=np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else None)


def player_intervals(per_match, exposure, replicates, seed):
    """95% interval of each player's per-90 rate from resampling the player's own matches."""
    rng = np.random.default_rng(seed)
    out = np.empty((len(per_match), 2))
    for p in range(len(per_match)):
        games = np.flatnonzero(exposure[p] > 0)
        w = rng.multinomial(len(games), np.full(len(games), 1 / len(games)), replicates)
        r = (w @ per_match[p, games]) / (w @ exposure[p, games]) * 90
        out[p] = np.quantile(r, [0.025, 0.975])
    return out


def dispersion(z):
    return float(np.mean(z**2))


def null_dispersion(all_pi, pair_index, pix, part, keep, xinv, var, replicates, seed):
    """Dispersion when each query draws one named actor from its conditional candidate distribution."""
    rng = np.random.default_rng(seed)
    cum = np.cumsum(all_pi, 1)
    cum /= cum[:, -1:]
    rows = np.arange(len(cum))
    part_names = [name for name in PARTS if name in xinv]
    out = np.empty((replicates, 1 + len(part_names)))
    P = len(xinv["total"])
    for r in range(replicates):
        draw = (cum <= rng.random(len(cum))[:, None]).sum(1)
        hit = pair_index[rows, draw]
        if (hit < 0).any():
            raise ValueError("A draw from the named candidate distribution has no candidate")
        inv = np.bincount(pix[hit], minlength=P).astype(np.float64)
        out[r, 0] = dispersion((inv[keep] - xinv["total"][keep]) / np.sqrt(var["total"][keep]))
        for col, name in enumerate(part_names, 1):
            take = part[hit] == PARTS.index(name)
            inv_k = np.bincount(pix[hit][take], minlength=P).astype(np.float64)
            ok = keep & (var[name] > 0)
            out[r, col] = dispersion((inv_k[ok] - xinv[name][ok]) / np.sqrt(var[name][ok])) if ok.any() else np.nan
    return out


def franks_stability(per_match, exposure, players, resamples, seed):
    """Franks et al. (2016): 1 - mean within-player bootstrap variance / variance across players, per 90 minutes."""
    rng = np.random.default_rng(seed)
    observed, within = [], []
    for p in players:
        games = np.flatnonzero(exposure[p] > 0)
        num, den = per_match[p, games], exposure[p, games]
        observed.append(num.sum() / den.sum() * 90)
        w = rng.multinomial(len(games), np.full(len(games), 1 / len(games)), resamples)
        rates = (w @ num) / np.maximum(w @ den, 1e-9) * 90
        within.append(rates.var())
    return float(1 - np.mean(within) / np.var(observed))


def r_squared(values, groups):
    means = pd.Series(values).groupby(groups).transform("mean").to_numpy()
    total = ((values - values.mean()) ** 2).sum()
    return float(1 - ((values - means) ** 2).sum() / total) if total > 0 else None


def unescape(name):
    """The public entity files keep non-ASCII letters as literal \\u escapes."""
    return codecs.decode(name, "unicode_escape") if name.isascii() and "\\u" in name else name


def analyse(spec, league, runs, blocks, processed, raw):
    folds = json.loads(Path(spec["folds"]).read_text())
    games = (min(min(f) for f in folds["folds"]), max(max(f) for f in folds["folds"]) + 1)
    M = games[1] - games[0]
    if sorted(g for f in folds["folds"] for g in f) != list(range(*games)):
        raise ValueError("The folds do not cover a contiguous range of games")
    manifest = json.loads(Path(league["manifest"]).read_text())
    mids = np.array([r["match_id"] for r in manifest])
    ref = load_model(runs, spec["reference"], len(folds["folds"]), spec["seeds"])
    full = load_model(runs, spec["full"], len(folds["folds"]), spec["seeds"])
    for key in KEYS:
        np.testing.assert_array_equal(ref[key], full[key])
    b = block_arrays(blocks, range(*games))
    for key in ("game", "period", "sec", "target_id"):
        np.testing.assert_array_equal(b[key], ref[key])
    labelled = len(ref["game"])
    named = (b["roster"] > 0) & ~np.isin(np.arange(24), OTHER)[None]
    keep = scoring_rows(ref["action"], ref["slot"], named)
    ref, full = ({k: v[keep] for k, v in x.items()} for x in (ref, full))
    b = {k: v[keep] for k, v in b.items()}
    q, i = np.nonzero(named[keep])
    player = b["roster"][q, i].astype(np.int64)
    actions = spec["actions"]
    R, F = query_terms(ref, q, i, actions), query_terms(full, q, i, actions)
    if not (R["y"].reshape(-1).sum() == len(ref["slot"]) and np.all(np.bincount(q, R["y"]) == 1)):
        raise ValueError("Every query needs its actor among its named candidates")

    # Relation of the candidate to the anchor at the query time.
    opponent = (i >= 12) ^ (b["reference"][q] != b["home"][q])
    unique = b["unique_team"][q].astype(bool)
    part = np.where(b["member"][q, i], 0, np.where(~unique, 3, np.where(opponent, 2, 1)))

    ids = np.unique(player)
    pix = np.searchsorted(ids, player)
    game = ref["game"][q]
    gix = game - games[0]
    P = len(ids)
    sums = {k: np.zeros((P, M)) for k in ("inv", "xinv", "var", "uplift", "f_var")}
    add(sums["inv"], pix, gix, R["y"])
    add(sums["xinv"], pix, gix, R["pi"])
    add(sums["var"], pix, gix, R["pi"] * (1 - R["pi"]))
    add(sums["uplift"], pix, gix, F["pi"] - R["pi"])
    add(sums["f_var"], pix, gix, F["pi"] * (1 - F["pi"]))
    parts = {}
    for k, name in enumerate(PARTS):
        take = part == k
        parts[name] = {key: np.zeros((P, M)) for key in ("inv", "xinv", "var")}
        add(parts[name]["inv"], pix[take], gix[take], R["y"][take])
        add(parts[name]["xinv"], pix[take], gix[take], R["pi"][take])
        add(parts[name]["var"], pix[take], gix[take], (R["pi"] * (1 - R["pi"]))[take])
    gap = sums["inv"] - sums["xinv"] - sum(parts[n]["inv"] - parts[n]["xinv"] for n in PARTS)
    if np.abs(gap).max() > 1e-6:
        raise ValueError("The parts do not add up to IOE")
    terms = {k: np.zeros((P, M, len(actions))) for k in ("actual", "expected", "participation", "location", "decision")}
    add(terms["expected"], pix, gix, R["expected"])
    add(terms["participation"], pix, gix, R["participation"])
    part_terms = {name: np.zeros((P, M, len(actions))) for name in PARTS}
    for k, name in enumerate(PARTS):
        take = part == k
        add(part_terms[name], pix[take], gix[take], R["participation"][take])
    actor_pair = R["y"] == 1
    aq = q[actor_pair]
    add(terms["actual"], pix[actor_pair], gix[actor_pair], R["did"][aq])
    add(terms["location"], pix[actor_pair], gix[actor_pair], R["location"][aq])
    add(terms["decision"], pix[actor_pair], gix[actor_pair], R["decision"][aq])
    gap = terms["actual"] - terms["expected"] - terms["participation"] - terms["location"] - terms["decision"]
    if np.abs(gap).max() > 1e-6:
        raise ValueError("The three terms do not add up to actual minus expected")

    onpitch = pd.read_parquet(processed / "onpitch.parquet")
    game_of = {m: g for g, m in enumerate(mids)}
    onpitch = onpitch.loc[onpitch.match_id.map(game_of).between(games[0], games[1] - 1)].copy()
    onpitch["game"] = onpitch.match_id.map(game_of).astype(int)
    onpitch["minutes"] = onpitch["end"].clip(0, 90) - onpitch["start"].clip(0, 90)
    exposure = np.zeros((P, M))
    inside = np.isin(onpitch.player_id.to_numpy(), ids)
    add(exposure, np.searchsorted(ids, onpitch.player_id.to_numpy()[inside]),
        onpitch.game.to_numpy()[inside] - games[0], onpitch.minutes.to_numpy()[inside])
    no_exposure = (sums["xinv"] > 0) & (exposure <= 0)
    minutes = exposure.sum(1)
    if (minutes <= 0).any():
        raise ValueError("A player with queries has no minutes on the pitch")
    lookup = bank_groups(blocks, [c for c in league["profile_cuts"] if c >= games[0]])
    pair_group = lookup(game, player)
    group = pd.Series(pair_group).groupby(pix).agg(lambda v: v.mode().iloc[0]).reindex(range(P)).to_numpy()

    W = bootstrap_weights(M, spec["resamples"], spec["bootstrap_seed"])
    replicates = spec["resamples"]
    criteria = spec["criteria"]
    summary = dict(title=spec["title"], games=[games[0], games[1] - 1], seeds=spec["seeds"], queries=int(labelled),
                   comparable_queries=int(len(keep)), unknown_zone_queries=int((ref["zone"] < 0).sum()),
                   pairs=int(len(pix)), players=int(P), actions=actions,
                   pairs_by_part={n: int((part == k).sum()) for k, n in enumerate(PARTS)},
                   queries_without_exposure=dict(player_games=int(no_exposure.sum()),
                                                 pairs=int(no_exposure[pix, gix].sum())))

    # Calibration of R.
    def group_ratios(take):
        out = {}
        for j, name in enumerate(GROUPS):
            cell = take & (pair_group == j)
            out[name] = ratio_ci(W, np.bincount(gix[cell], R["y"][cell], M), np.bincount(gix[cell], R["pi"][cell], M))
        return out

    group_ratio = group_ratios(np.ones(len(pix), bool))
    order = np.argsort(R["pi"], kind="stable")
    reliability = [dict(mean_pi=float(R["pi"][c].mean()), frequency=float(R["y"][c].mean()), pairs=int(len(c)))
                   for c in np.array_split(order, 10)]
    ece = float(sum(r["pairs"] * abs(r["frequency"] - r["mean_pi"]) for r in reliability) / len(R["pi"]))
    totals = {}
    for k, s in enumerate(actions):
        actual = terms["actual"][..., k].sum(0)
        totals[s] = dict(actual=float(actual.sum()), expected=float(terms["expected"][..., k].sum()))
        for t in ("participation", "location", "decision"):
            per_game = terms[t][..., k].sum(0)
            share = (W @ per_game) / (W @ actual)
            totals[s][t] = dict(total=float(per_game.sum()), share=float(share[0]),
                                ci=np.quantile(share[1:], [0.025, 0.975]).tolist())
        totals[s]["participation_by_part"] = {n: float(part_terms[n][..., k].sum()) for n in PARTS}
    low, high = criteria["group_ratio"]
    calibration = dict(group_ratio=group_ratio, ece=ece, reliability=reliability, terms=totals,
                       passed=bool(all(low <= r["point"] <= high for r in group_ratio.values())
                                   and ece <= criteria["ece"]
                                   and all(abs(totals[s][t]["share"]) <= criteria["term_share"]
                                           for s in actions for t in ("participation", "location", "decision"))))

    # Signal: dispersion of R and of F against actors drawn from the model itself.
    eligible = np.flatnonzero(minutes >= spec["minutes"]["players"])
    keep_p = np.zeros(P, bool)
    keep_p[eligible] = True
    inv, xinv, var = sums["inv"].sum(1), sums["xinv"].sum(1), sums["var"].sum(1)
    pair_index = np.full((len(keep), 24), -1)
    pair_index[q, i] = np.arange(len(q))
    xinv_parts = dict(total=xinv, **{n: parts[n]["xinv"].sum(1) for n in PARTS})
    var_parts = dict(total=var, **{n: parts[n]["var"].sum(1) for n in PARTS})
    null = null_dispersion(R["all_pi"], pair_index, pix, part, keep_p, xinv_parts, var_parts,
                           spec["null"]["replicates"], spec["null"]["seed"])
    observed = dispersion(((inv - xinv) / np.sqrt(var))[eligible])
    threshold = float(np.quantile(null[:, 0], criteria["dispersion_quantile"]))
    f_xinv = xinv + sums["uplift"].sum(1)
    f_var = sums["f_var"].sum(1)
    f_null = null_dispersion(F["all_pi"], pair_index, pix, part, keep_p, dict(total=f_xinv), dict(total=f_var),
                             spec["null"]["replicates"], spec["null"]["seed"] + 1)[:, 0]
    f_observed = dispersion(((inv - f_xinv) / np.sqrt(f_var))[eligible])
    signal = dict(players=int(len(eligible)),
                  reference=dict(D=observed, null_mean=float(null[:, 0].mean()), null_quantile=threshold),
                  full=dict(D=f_observed, null_mean=float(f_null.mean()),
                            null_quantile=float(np.quantile(f_null, criteria["dispersion_quantile"]))),
                  passed=bool(observed > threshold))

    # Stability.
    played = exposure > 0
    order_in_player = np.cumsum(played, 1) * played
    halves = [(order_in_player % 2 == 1) & played, (order_in_player % 2 == 0) & played]
    half_minutes = [(exposure * h).sum(1) for h in halves]
    stable = np.flatnonzero((half_minutes[0] >= spec["minutes"]["halves"]) & (half_minutes[1] >= spec["minutes"]["halves"]))
    ioe_pm = sums["inv"] - sums["xinv"]

    def half_rates(per_match, h):
        return (per_match * h)[stable].sum(1) / (exposure * h)[stable].sum(1) * 90

    raw_half = [half_rates(sums["inv"], h) for h in halves]
    ioe_half = [half_rates(ioe_pm, h) for h in halves]
    g_stable = group[stable]

    def group_centred(values):
        return values - pd.Series(values).groupby(g_stable).transform("mean").to_numpy()

    seed = spec["null"]["seed"] + 4
    split_half = dict(ioe=player_bootstrap(*ioe_half, replicates, seed),
                      raw=player_bootstrap(*raw_half, replicates, seed),
                      group_adjusted=player_bootstrap(group_centred(raw_half[0]), group_centred(raw_half[1]),
                                                      replicates, seed))
    franks = dict(ioe=franks_stability(ioe_pm, exposure, eligible, spec["franks_resamples"], spec["null"]["seed"] + 2),
                  raw=franks_stability(sums["inv"], exposure, eligible, spec["franks_resamples"], spec["null"]["seed"] + 2))
    ioe90 = (inv - xinv) / minutes * 90
    raw90 = inv / minutes * 90
    stability = dict(players=int(len(stable)), split_half=split_half, franks=franks,
                     group_r2=dict(ioe=r_squared(ioe90[eligible], group[eligible]),
                                   raw=r_squared(raw90[eligible], group[eligible])),
                     passed=bool(split_half["ioe"]["ci"][0] > 0))

    # Individual information: uplift of F.
    up90 = sums["uplift"][eligible].sum(1) / minutes[eligible] * 90
    uplift = player_bootstrap(up90, ioe90[eligible], replicates, seed + 1)
    individual = dict(players=int(len(eligible)), correlation=uplift, passed=bool(uplift["ci"][0] > 0))

    # The four parts (descriptive).
    part90 = {}
    described = {}
    for k, name in enumerate(PARTS):
        pm = parts[name]["inv"] - parts[name]["xinv"]
        part90[name] = pm.sum(1) / minutes * 90
        ok = eligible[var_parts[name][eligible] > 0]
        halves_k = [half_rates(pm, h) for h in halves]
        described[name] = dict(
            pairs=int((part == k).sum()), actual=float(parts[name]["inv"].sum()), expected=float(parts[name]["xinv"].sum()),
            group_ratio=group_ratios(part == k),
            D=dispersion((parts[name]["inv"].sum(1)[ok] - xinv_parts[name][ok]) / np.sqrt(var_parts[name][ok])) if len(ok) else None,
            null_quantile=float(np.quantile(null[:, 1 + k], criteria["dispersion_quantile"])) if len(ok) else None,
            split_half=player_bootstrap(*halves_k, replicates, seed + 2 + k),
            group_r2=r_squared(part90[name][eligible], group[eligible]))
    between = {f"{a}_{b}": player_bootstrap(part90[a][eligible], part90[b][eligible], replicates, seed + 7)
               for x, a in enumerate(PARTS[:3]) for b in PARTS[x + 1:3]}

    # External references (descriptive).
    ranks = pd.DataFrame(json.loads(Path(spec["playerank"]).read_text()))
    ranks["game"] = ranks.matchId.map(game_of)
    ranks = ranks.loc[ranks.game.between(games[0], games[1] - 1) & ranks.minutesPlayed.gt(0)]
    mean_rank = ranks.groupby("playerId").playerankScore.mean().reindex(ids).to_numpy()
    within = {}
    for j, name in enumerate(GROUPS):
        take = eligible[(group[eligible] == j) & np.isfinite(mean_rank[eligible])]
        if len(take) >= 10:
            within[name] = dict(players=int(len(take)), spearman=float(pd.Series(ioe90[take]).corr(
                pd.Series(mean_rank[take]), method="spearman")))
    matches = {m["wyId"]: m for m in json.loads((raw / "matches" / f"matches_{league['name']}.json").read_text())}
    rows, sides = [], {}
    for g in range(*games):
        m = matches[int(mids[g])]
        scores = {int(t): v["score"] for t, v in m["teamsData"].items()}
        sides[g] = {v["side"]: int(t) for t, v in m["teamsData"].items()}
        for t, goals in scores.items():
            other = next(v for k, v in scores.items() if k != t)
            rows.append(dict(game=g, team=t, goals=goals, points=3 if goals > other else int(goals == other)))
    team_games = pd.DataFrame(rows)
    pair_team = np.array([sides[g]["home" if s < 12 else "away"] for g, s in zip(game, i)])
    shot = actions.index("shot")
    team_terms = pd.DataFrame(dict(team=pair_team, participation=R["participation"][:, shot])).groupby("team").sum()
    actor_team = pd.DataFrame(dict(team=pair_team[actor_pair], location=R["location"][aq][:, shot],
                                   decision=R["decision"][aq][:, shot])).groupby("team").sum()
    teams = team_games.groupby("team")[["goals", "points"]].sum().join(team_terms).join(actor_team)
    teams["games"] = team_games.groupby("team").size()
    external = dict(playerank_within_group=within,
                    team_spearman=dict(participation_goals=float(teams.participation.corr(teams.goals, method="spearman")),
                                       participation_points=float(teams.participation.corr(teams.points, method="spearman"))))

    # Player and team tables.
    names = {p["wyId"]: unescape(p["shortName"]) for p in json.loads((raw / "entities/players.json").read_text())}
    team_names = {t["wyId"]: unescape(t["name"]) for t in json.loads((raw / "entities/teams.json").read_text())}
    intervals = player_intervals(ioe_pm, exposure, replicates, spec["null"]["seed"] + 3)
    players = pd.DataFrame(dict(player=ids, name=[names.get(int(p), str(p)) for p in ids],
                                group=[GROUPS[g] if 0 <= g < len(GROUPS) else "unknown" for g in group],
                                games=played.sum(1), minutes=minutes, inv=inv, xinv=xinv, ioe=inv - xinv,
                                ioe_per90=ioe90, ioe_per90_low=intervals[:, 0], ioe_per90_high=intervals[:, 1],
                                ratio=inv / xinv, uplift_per90=sums["uplift"].sum(1) / minutes * 90,
                                **{f"{n}_per90": part90[n] for n in PARTS}))
    player_team = onpitch.groupby("player_id").team_id.agg(lambda v: v.mode().iloc[0])
    players["team"] = [team_names.get(int(player_team[p]), "") for p in ids]
    for k, s in enumerate(actions):
        for t in ("actual", "expected", "participation", "location", "decision"):
            players[f"{s}_{t}_per90"] = terms[t][..., k].sum(1) / minutes * 90
        for n in PARTS:
            players[f"{s}_participation_{n}_per90"] = part_terms[n][..., k].sum(1) / minutes * 90
    players["eligible"] = minutes >= spec["minutes"]["players"]
    teams = teams.assign(team_name=[team_names.get(int(t), str(t)) for t in teams.index])
    summary.update(calibration=calibration, signal=signal, stability=stability, individual_information=individual,
                   parts=described, parts_correlation=between, external_references=external)
    return summary, players, teams, pd.DataFrame(reliability)


def fmt(cell, digits=3):
    if cell["point"] is None:
        return "—"
    if cell["ci"] is None:
        return f"{cell['point']:.{digits}f} [—]"
    return f"{cell['point']:.{digits}f} [{cell['ci'][0]:.{digits}f}, {cell['ci'][1]:.{digits}f}]"


def results_markdown(spec, s, players, teams):
    mark = {True: "passed", False: "not passed"}
    cal, sig, stab, ind = s["calibration"], s["signal"], s["stability"], s["individual_information"]
    lines = [f"# {s['title']}", "", "## Configuration", "",
             f"Of {s['queries']:,} queries, {s['comparable_queries']:,} have a unique target performed by a named "
             f"candidate. These include {s['unknown_zone_queries']:,} targets with an unknown zone. The analysis "
             f"covers {s['players']} players and {s['pairs']:,} query–candidate pairs. Expected involvement comes "
             "from PLACE with the position group as its player information. For each query, average the forecasts "
             "over seeds and normalize the player probabilities over the named candidates of both teams. An unknown "
             "zone is integrated out of the action probabilities and contributes zero to the location term.", "",
             f"Brackets give 95% intervals from {spec['resamples']:,} resamples of whole matches or, for "
             "correlations across players, of players.", "",
             "## Results", "", f"### Calibration ({mark[cal['passed']]})", "",
             f"The acceptable actual-to-expected ratio for each position group is "
             f"{spec['criteria']['group_ratio'][0]}–{spec['criteria']['group_ratio'][1]}.", "",
             "| Position group | Actual / expected |", "|---|---|"]
    lines += [f"| {g} | {fmt(r)} |" for g, r in cal["group_ratio"].items()]
    lines += ["", f"The expected calibration error of π across ten equal-frequency bins is {cal['ece']:.6f} "
                  f"(limit {spec['criteria']['ece']}). Each action term must be within "
                  f"{spec['criteria']['term_share']:.0%} of the observed count.", "",
              "| Action | Actual count | Participation / actual | Location / actual | Decision / actual |",
              "|---|---:|---|---|---|"]
    for name, t in cal["terms"].items():
        lines.append(f"| {name} | {t['actual']:.0f} | " + " | ".join(
            fmt(dict(point=t[k]["share"], ci=t[k]["ci"])) for k in ("participation", "location", "decision")) + " |")
    lines += ["", f"### Signal ({mark[sig['passed']]})", "",
              f"{sig['players']} players with at least {spec['minutes']['players']} minutes.", "",
              "| Model | D | Null mean | Null 99% quantile |", "|---|---:|---:|---:|",
              f"| Reference model | {sig['reference']['D']:.3f} | {sig['reference']['null_mean']:.3f} | {sig['reference']['null_quantile']:.3f} |",
              f"| PLACE | {sig['full']['D']:.3f} | {sig['full']['null_mean']:.3f} | {sig['full']['null_quantile']:.3f} |",
              "", f"### Stability ({mark[stab['passed']]})", "",
              f"{stab['players']} players with at least {spec['minutes']['halves']} minutes in both halves of their matches.", "",
              "| Measure per 90 | Split-half correlation | Franks stability | Group R² |", "|---|---|---:|---:|",
              f"| IOE | {fmt(stab['split_half']['ioe'])} | {stab['franks']['ioe']:.3f} | {stab['group_r2']['ioe']:.3f} |",
              f"| Raw involvement | {fmt(stab['split_half']['raw'])} | {stab['franks']['raw']:.3f} | {stab['group_r2']['raw']:.3f} |",
              f"| Group-adjusted involvement | {fmt(stab['split_half']['group_adjusted'])} | — | — |",
              "", f"### Individual information ({mark[ind['passed']]})", "",
              f"Across {ind['players']} players the correlation between the uplift of PLACE, Σ(π_F − π_R), and IOE "
              "per 90 minutes is "
              f"{fmt(ind['correlation'])}", "",
              "### Parts by the relation to the anchor (descriptive)", "",
              "| Part | Pairs | Actual | Expected | D | Null 99% quantile | Split-half correlation | Group R² |",
              "|---|---:|---:|---:|---:|---:|---|---:|"]
    for name, d in s["parts"].items():
        D, cutoff, r2 = ("—" if d[k] is None else f"{d[k]:.3f}" for k in ("D", "null_quantile", "group_r2"))
        lines.append(f"| {name} | {d['pairs']:,} | {d['actual']:.0f} | {d['expected']:.1f} | {D} | {cutoff} | "
                     f"{fmt(d['split_half'])} | {r2} |")
    lines += ["", "| Parts | Correlation across players (per 90) |", "|---|---|"]
    lines += [f"| {k.replace('_', ' / ')} | {fmt(v)} |" for k, v in s["parts_correlation"].items()]
    lines += ["", "| Action | " + " | ".join(f"Participation ({n})" for n in s["parts"]) + " |", "|---|" + "---:|" * len(s["parts"])]
    for name, t in cal["terms"].items():
        lines.append(f"| {name} | " + " | ".join(f"{t['participation_by_part'][n]:.1f}" for n in s["parts"]) + " |")
    lines += ["", "### External references (descriptive)", "",
              "| Position group | Players | Spearman correlation with PlayeRank |", "|---|---:|---:|"]
    lines += [f"| {k} | {v['players']} | {v['spearman']:.3f} |" for k, v in s["external_references"]["playerank_within_group"].items()]
    t = s["external_references"]["team_spearman"]
    lines += ["", f"The season total of the shot participation term has a Spearman correlation of "
                  f"{t['participation_goals']:.3f} with goals and {t['participation_points']:.3f} with points.", ""]
    shown = players.loc[players.eligible].sort_values("ioe_per90", ascending=False)
    n = spec["table_size"]
    for title, rows in ((f"{n} players with the highest IOE per 90", shown.head(n)),
                        (f"{n} players with the lowest IOE per 90", shown.tail(n).iloc[::-1])):
        lines += [f"### {title}", "",
                  "| Player | Team | Group | Minutes | IOE / 90 | Same / 90 | Teammate / 90 | Opponent / 90 | Actual / expected |",
                  "|---|---|---|---:|---|---:|---:|---:|---:|"]
        lines += [f"| {r.name} | {r.team} | {r.group} | {r.minutes:.0f} | {r.ioe_per90:.2f} [{r.ioe_per90_low:.2f}, "
                  f"{r.ioe_per90_high:.2f}] | {r.same_per90:.2f} | {r.teammate_per90:.2f} | {r.opponent_per90:.2f} | {r.ratio:.3f} |"
                  for r in rows.itertuples()]
        lines.append("")
    lines += ["### Teams (season totals of the three shot terms)", "",
              "| Team | Matches | Goals | Points | Participation | Location | Decision |", "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in teams.sort_values("points", ascending=False).iterrows():
        lines.append(f"| {r.team_name} | {int(r.games)} | {int(r.goals)} | {int(r.points)} | {r.participation:.2f} | "
                     f"{r.location:.2f} | {r.decision:.2f} |")
    passed = sum(d["passed"] for d in (cal, sig, stab, ind))
    lines += ["", "## Conclusions", "", f"The reference and full model forecasts met {passed} of the four IOE criteria."]
    return "\n".join(lines) + "\n"
