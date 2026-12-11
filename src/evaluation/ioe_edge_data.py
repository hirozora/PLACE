"""Match-level sufficient statistics for directed teammate connections."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from eventdata.tables import GROUPS as POSITION_GROUPS
from evaluation.ioe import KEYS, OTHER, PARTS, scoring_rows
from training.io import save_npz, write_parquet

SLOTS = np.arange(24)
GROUPS = 8  # seven positions and the group without a position summary
KEY = ["team", "h", "j"]
FIELDS = [
    "period",
    "sec",
    "target_id",
    "slot",
    "action",
    "zone",
    "roster",
    "member",
    "reference",
    "home",
    "unique_team",
]


def read_game(blocks, game):
    with np.load(blocks / "queries" / f"{game:03}.npz") as f:
        return {k: f[k] for k in FIELDS}


def bank_at(blocks, cut):
    with np.load(blocks / f"bank{cut}.npz") as f:
        return f["ids"], f["group"]


def choices(b, bank):
    roster = b["roster"]
    named = (roster > 0) & ~np.isin(SLOTS, OTHER)
    ix = scoring_rows(b["action"], b["slot"], named)
    roster, named, members = roster[ix], named[ix], b["member"][ix]
    target = b["slot"][ix]
    hslot = members.argmax(1)
    rows = np.arange(len(ix))
    source_ok = b["unique_team"][ix] & (members.sum(1) == 1) & named[rows, hslot]
    ids, groups = bank
    pi = np.searchsorted(ids, roster)
    np.testing.assert_array_equal(ids[pi], roster)
    group = groups[pi].astype(int)
    opp = (SLOTS >= 12)[None, :] ^ (b["reference"][ix] != b["home"][ix])[:, None]
    part = np.where(members, 0, np.where(~b["unique_team"][ix, None], 3, np.where(opp, 2, 1)))
    return ix, roster, named, target, hslot, source_ok, group, part


SIDE_LABELS = np.array(["same flank", "opposite flank", "central", "unknown"])


def sides_at(processed, manifest, cut, bank, cfg):
    ids, groups = bank
    early = [m["match_id"] for m in manifest[:cut]]
    pm = pd.read_parquet(
        processed / "player_match.parquet",
        filters=[("match_id", "in", early)],
        columns=["player_id", "dx", "mean_y", "n_events"],
    ).dropna(subset=["dx", "mean_y"])
    sums = pm.assign(ysum=pm.mean_y * pm.n_events).groupby("player_id")[["ysum", "n_events"]].sum()
    y = sums.ysum / sums.n_events
    sides = np.full(len(ids), 2, dtype=np.int8)
    ix = np.searchsorted(ids, sums.index)
    np.testing.assert_array_equal(ids[ix], sums.index)
    sides[ix] = np.select([y < cfg["lower"], y > cfg["upper"]], [-1, 1], default=0)
    sides[groups == POSITION_GROUPS.index("GK")] = 0
    return sides


def side_relation(h, j):
    return np.select([(h == 2) | (j == 2), (h == 0) | (j == 0), h == j], [3, 2, 0], default=1)


def fit_position(compositions, group_y, penalty):
    comp, times = np.unique(np.concatenate(compositions), axis=0, return_counts=True)
    weights = np.empty_like(group_y)
    for k in range(GROUPS):
        a, freq = comp[comp[:, 0] == k, 1:].astype(float), times[comp[:, 0] == k]
        y = group_y[k]

        def loss(w):
            ew = np.exp(w)
            den = a @ ew
            return (
                freq @ np.log(den) - y @ w + 0.5 * penalty * (w @ w),
                ew * (a.T @ (freq / den)) - y + penalty * w,
            )

        fit = minimize(
            loss,
            np.zeros(len(y)),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-15, 15)] * len(y),
            options={"ftol": 1e-14, "gtol": 1e-7, "maxiter": 1000},
        )
        if not fit.success:
            raise ValueError(f"Position fit for group {k}: {fit.message}")
        weights[k] = np.exp(fit.x)
    return weights


def position_weights(blocks, cfg, sides):
    bank = bank_at(blocks, cfg["bank_cut"])
    comps, totals = [[], []], [np.zeros((GROUPS, n)) for n in (24, 96)]
    for game in range(*cfg["games"]):
        b = read_game(blocks, game)
        _, roster, named, target, hs, ok, grp, part = choices(b, bank)
        rows = np.flatnonzero(ok)
        hg = grp[rows, hs[rows]]
        rg = part[rows] * GROUPS + grp[rows]
        side = sides[np.searchsorted(bank[0], roster[rows])]
        rel = side_relation(side[np.arange(len(rows)), hs[rows], None], side)
        qi, sl = np.nonzero(named[rows])
        for groups, counts_list, tally in zip((rg, 4 * rg + rel), comps, totals):
            n = tally.shape[1]
            counts = np.bincount(qi * n + groups[qi, sl], minlength=len(rows) * n).reshape(-1, n)
            counts_list.append(np.column_stack((hg, counts)))
            np.add.at(tally, (hg, groups[np.arange(len(rows)), target[rows]]), 1)
    return tuple(fit_position(a, b, cfg["log_weight_l2"]) for a, b in zip(comps, totals))


def stratum_table(edges, bank, sides):
    # New and unseen players at the cutoff receive the unknown class, even if they appear in later matches.
    ids, groups = bank
    sh = edges.h.map(pd.Series(sides, index=ids)).fillna(2).to_numpy()
    sj = edges.j.map(pd.Series(sides, index=ids)).fillna(2).to_numpy()
    role = edges.j.map(pd.Series(groups, index=ids)).fillna(7).to_numpy(int)
    return edges.assign(cutoff_role=role, cutoff_side=side_relation(sh, sj))


def fold_forecast(folder, seeds):
    meta, mass = None, None
    for seed in seeds:
        with np.load(folder / str(seed) / "forecast.npz") as f:
            if meta is None:
                meta = {k: f[k] for k in KEYS}
            else:
                for k in KEYS:
                    np.testing.assert_array_equal(f[k], meta[k])
            m = f["pair"].sum(axis=2, dtype=np.float64)
            mass = m if mass is None else mass + m
    return meta, mass / len(seeds)


def grouped(frame, by, sums):
    return frame.groupby(by, as_index=False, sort=True)[sums].sum()


def match_tables(b, mass, bank, weights, sides, game):
    ix, roster, named, target, hs, ok, grp, part = choices(b, bank)
    pi = np.where(named, mass[ix], 0.0)
    if np.any(pi[named] <= 0):
        raise ValueError("Named candidates must have positive mass")
    pi /= pi.sum(1)[:, None]
    qi, sj = np.nonzero(named)
    h = np.where(ok, roster[np.arange(len(ix)), hs], 0)
    jr = roster[qi, sj]
    y = target[qi] == sj
    d = pd.DataFrame(dict(h=h[qi], j=jr, part=part[qi, sj], actual=y.astype(np.int64), expected=pi[qi, sj]))
    ledger = grouped(d, ["h", "j", "part"], ["actual", "expected"])
    rows = np.flatnonzero(ok)
    hg = grp[rows, hs[rows]]
    g = part[rows] * GROUPS + grp[rows]
    side = sides[np.searchsorted(bank[0], roster[rows])]
    rel = side_relation(side[np.arange(len(rows)), hs[rows], None], side)
    pos = weights[0][hg[:, None], g] * named[rows]
    sidepos = weights[1][hg[:, None], 4 * g + rel] * named[rows]
    sidepos /= sidepos.sum(axis=1, keepdims=True)
    pos /= pos.sum(axis=1, keepdims=True)
    q, s = np.nonzero(named[rows] & (part[rows] == 1))
    k = rows[q]
    ref = pi[k, s]
    edge = pd.DataFrame(
        dict(
            team=b["reference"][ix[k]],
            h=h[k],
            j=roster[k, s],
            role=grp[k, s],
            side=rel[q, s],
            position_side=sidepos[q, s],
            n=1,
            actual=(target[k] == s).astype(np.int64),
            expected=ref,
            variance=ref * (1 - ref),
            position=pos[q, s],
        )
    )
    edge = grouped(
        edge, KEY + ["role", "side"], ["n", "actual", "expected", "variance", "position", "position_side"]
    )
    edge.insert(0, "game", game)
    return edge, ledger, len(ix), int(ok.sum())


def exposures(processed, manifest, start, stop):
    pitch = pd.read_parquet(
        processed / "onpitch.parquet", columns=["match_id", "team_id", "player_id", "start", "end"]
    )
    gm = {manifest[g]["match_id"]: g for g in range(start, stop)}
    p = pitch[pitch.match_id.isin(gm)].copy()
    p["game"] = p.match_id.map(gm)
    p["end"] = p["end"].clip(0, 90)
    p["start"] = p["start"].clip(0, 90)
    p = p.rename(columns={"team_id": "team", "player_id": "h"})
    mix = p.merge(p.rename(columns={"h": "j"}), on=["game", "team"], suffixes=("_h", "_j"))
    mix["minutes"] = (np.minimum(mix.end_h, mix.end_j) - np.maximum(mix.start_h, mix.start_j)).clip(lower=0)
    return mix.loc[mix.h != mix.j, ["game", *KEY, "minutes"]], p


def prepare(cfg, league, runs, blocks, processed, player_csv, out):
    start, cut = cfg["windows"]["early"]
    later, stop = cfg["windows"]["late"]
    folds = json.loads(Path(cfg["folds"]).read_text())["folds"]
    if (
        cut != later
        or stop > league["games"]["sealed"][0]
        or sorted(g for f in folds for g in f) != list(range(start, stop))
    ):
        raise ValueError("Period/fold coverage or sealed boundary")
    manifest = json.loads(Path(league["manifest"]).read_text())
    if manifest[cut - 1]["kickoff"] >= manifest[cut]["kickoff"]:
        raise ValueError("Time cutoff divides simultaneous matches")
    banks = {c: bank_at(blocks, c) for c in league["profile_cuts"] if start <= c < stop}
    sides = {c: sides_at(processed, manifest, c, bank, cfg["side"]) for c, bank in banks.items()}
    w = position_weights(blocks, cfg["position_prior"], sides[cfg["position_prior"]["bank_cut"]])
    save_npz(out / "position_weights.npz", position=w[0], position_side=w[1])
    ledger, edges, total, single = [], [], 0, 0
    for f, games in enumerate(folds):
        meta, mass = fold_forecast(runs / cfg["reference"] / str(f), cfg["seeds"])
        np.testing.assert_array_equal(np.unique(meta["game"]), games)
        for g in games:
            b = read_game(blocks, g)
            take = meta["game"] == g
            for k in KEYS:
                if k != "game":
                    np.testing.assert_array_equal(meta[k][take], b[k])
            c = max(c for c in banks if c <= g)
            e, l, n, s = match_tables(b, mass[take], banks[c], w, sides[c], g)
            ledger.append(l)
            edges.append(e)
            total += n
            single += s
    ed = pd.concat(edges).sort_values(["game", *KEY, "role"]).reset_index(drop=True)
    led = grouped(pd.concat(ledger), ["h", "j", "part"], ["actual", "expected"])
    players = pd.read_csv(player_csv).set_index("player").sort_index()
    per_player = led.groupby("j")[["actual", "expected"]].sum().sort_index()
    np.testing.assert_array_equal(per_player.index, players.index)
    np.testing.assert_array_equal(per_player.actual, players.inv)
    np.testing.assert_allclose(per_player.expected, players.xinv, rtol=0, atol=1e-6)
    for i, part in enumerate(PARTS):
        seg = led[led.part == i].groupby("j")[["actual", "expected"]].sum().reindex(players.index, fill_value=0)
        np.testing.assert_allclose(
            (seg.actual - seg.expected) * 90 / players.minutes, players[part + "_per90"], rtol=0, atol=1e-6
        )
    paired = led[(led.h > 0) & (led.part == 1)].groupby(["h", "j"])[["actual", "expected"]].sum()
    compare = ed.groupby(["h", "j"])[["actual", "expected"]].sum()
    np.testing.assert_array_equal(paired.index.to_numpy(), compare.index.to_numpy())
    np.testing.assert_allclose(paired, compare, rtol=0, atol=1e-6)
    # A compound source has no named h. Its teammate contribution contributes to individual IOE.
    unassigned = led[(led.h == 0) & (led.part == 1)].groupby("j")[["actual", "expected"]].sum()
    assigned = ed.groupby("j")[["actual", "expected"]].sum()
    counts = assigned.add(unassigned, fill_value=0).reindex(players.index, fill_value=0)
    np.testing.assert_allclose(
        90 * (counts.actual - counts.expected) / players.minutes, players.teammate_per90, atol=1e-6
    )
    led["part"] = np.array(PARTS)[led.part]
    write_parquet(out / "sources.parquet", led, index=False)
    for label, last in (("development", cut), ("confirmation", stop)):
        c = max(v for v in banks if v <= last)
        strata = stratum_table(ed[KEY].drop_duplicates(), banks[c], sides[c])
        write_parquet(out / f"strata_{label}.parquet", strata, index=False)
        ids, groups = banks[c]
        save_npz(out / f"cutoff_{label}.npz", ids=ids, group=groups, side=sides[c])
    all_edges, pitch = write_match_edges(ed, processed, manifest, start, stop, out)
    audit = dict(
        scored_queries=total,
        unique_named_source_queries=single,
        source_buckets=total - single,
        players=len(players),
        max_player_expectation_error=float(abs(per_player.expected - players.xinv).max()),
        unassigned_teammate_actual=int(unassigned.actual.sum()),
        unassigned_teammate_expected=float(unassigned.expected.sum()),
        position_training_games=cfg["position_prior"]["games"],
    )
    return ed, all_edges, pitch, manifest, audit


def write_match_edges(ed, processed, manifest, start, stop, out):
    mins, pitch = exposures(processed, manifest, start, stop)
    write_parquet(out / "match_cells.parquet", ed, index=False)
    sums = grouped(ed, ["game", *KEY], ["n", "actual", "expected", "variance", "position"])
    all_edges = sums.merge(mins, on=["game", *KEY], how="outer", validate="1:1")
    if all_edges.loc[all_edges.n.notna(), "minutes"].isna().any():
        raise ValueError("An observed pair has no on-pitch record")
    all_edges = all_edges.fillna(dict(n=0, actual=0, expected=0.0, variance=0.0, position=0.0))
    all_edges[["n", "actual"]] = all_edges[["n", "actual"]].astype(int)
    write_parquet(out / "match_edges.parquet", all_edges.sort_values(["game", *KEY]), index=False)
    return all_edges, pitch
