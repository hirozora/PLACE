"""Per-query losses of the forecasts on one split, their means over seeds and paired comparisons.

Scoring masks: the action metrics use every query with a unique target; the actor, team, within-team, joint and
player-action metrics use the unique targets whose actor is a named candidate and whose zone is known; the
actor given a shot, cross or through ball uses those of them with one of these actions; the waiting-time loss and the
log-likelihood of the next on-ball record (full) use every query.
"""

import numpy as np
import pandas as pd

from evaluation.intervals import interval

KEYS = ("game", "period", "sec", "target_id")
HIGH = (2, 3, 7)  # cross, through ball, shot


def nll(p):
    return -np.log(np.maximum(np.asarray(p, dtype=np.float64), 1e-30))


def macro_f1(y, pred, classes=18):
    cm = np.bincount(classes * y + pred, minlength=classes**2).reshape(classes, classes)
    return float((2 * np.diag(cm) / (cm.sum(0) + cm.sum(1)).clip(min=1)).mean())


def event_stats(prob, y):
    return dict(action_nll=float(nll(prob[np.arange(len(y)), y]).mean()), action_top1=float((prob.argmax(1) == y).mean()),
                macro_f1=macro_f1(y, prob.argmax(1)))


def pair_endpoint(pair, y, slot):
    """Log loss of the true (candidate, action) pair, and of the true candidate given the true action."""
    row = np.arange(len(y))
    p = pair[row, slot, y]
    marginal = pair.sum(axis=1)[row, y]
    return nll(p), nll(p / marginal.clip(1e-30))


def align(f, meta, idx):
    for key in (*KEYS, "action", "zone", "slot"):
        np.testing.assert_array_equal(f[key], meta[key][idx], err_msg=key)


class Evaluation:
    """Losses of the queries of games start..end-1, keyed by a PLACE forecast file of the split."""

    def __init__(self, path, start, end):
        with np.load(path) as f:
            self.meta = {k: f[k] for k in (*KEYS, "slot", "zone", "action", "observed", "wait")}
        m = self.meta
        self.game = m["game"]
        np.testing.assert_array_equal(np.unique(self.game), np.arange(start, end))
        self.unique = m["action"] >= 0
        self.named = self.unique & ~np.isin(m["slot"], [11, 23]) & (m["zone"] >= 0)
        self.high = self.named & np.isin(m["action"], HIGH)
        self.all = np.ones(len(self.game), bool)
        keys = pd.DataFrame({k: m[k] for k in KEYS})
        assert not keys.duplicated(["game", "period", "sec"]).any()
        assert keys.loc[self.unique, "target_id"].is_unique
        self.masks = {"action": self.unique, "clock": self.all, "joint": self.named, "actor": self.named,
                      "team": self.named, "within": self.named, "pair": self.named, "given": self.high,
                      "full": self.all}
        self.rows = []
        self.games = []
        self.by_seed = {}

    def load_place(self, path):
        with np.load(path) as f:
            align(f, self.meta, slice(None))
            np.testing.assert_array_equal(f["observed"], self.meta["observed"])
            np.testing.assert_array_equal(f["wait"], self.meta["wait"])
            p = f["pair"]
            np.testing.assert_allclose(p.sum(1), f["action_prob"], atol=2e-6)
            np.testing.assert_allclose(p.sum((1, 2)), 1, atol=2e-6)
            return p, f["actor_zone_action_prob"], f["clock_nll"]

    def load_baseline(self, path, field):
        with np.load(path) as f:
            align(f, self.meta, self.unique)
            prob = f[field]
        if field == "logp":
            prob = np.exp(prob)
        np.testing.assert_allclose(prob.sum(1), 1, atol=2e-6)
        return prob

    def record(self, name, seed, losses, extras=None):
        group = self.by_seed.setdefault(name, {})
        if seed in group:
            raise ValueError(f"Duplicate seed {seed} for {name}")
        group[seed] = losses
        row = dict(model=name, seed=seed, **(extras or {}))
        for metric, loss in losses.items():
            mask = self.masks[metric]
            assert np.isfinite(loss[mask]).all()
            row[metric] = float(loss[mask].mean())
            game = pd.DataFrame(dict(game=self.game[mask], loss=loss[mask])).groupby("game").loss.agg(["sum", "count"])
            self.games.append(game.assign(model=name, seed=seed, metric=metric).reset_index())
        self.rows.append(row)

    def actor(self, pi):
        """Actor loss, split into the team of the next on-ball record and the actor within that team."""
        m = self.meta
        idx = np.arange(len(pi))
        slot = m["slot"].clip(min=0)
        team_mass = pi.reshape(-1, 2, 12).sum(2)[idx, slot // 12]
        chosen = pi[idx, slot]
        losses = dict(actor=nll(chosen), team=nll(team_mass), within=nll(chosen / team_mass.clip(1e-30)))
        np.testing.assert_allclose(losses["actor"][self.named], (losses["team"] + losses["within"])[self.named], atol=2e-6)
        if hasattr(self, "return_slot"):
            previous = self.return_slot.clip(min=0)
            pr = pi[idx, previous].astype(float)
            actual = m["slot"] == previous
            losses["return_binary"] = nll(np.where(actual, pr, 1 - pr))
            losses["actual_return"] = losses["actor"]
        return losses, dict(actor_top1=float((pi[self.named].argmax(1) == slot[self.named]).mean()))

    def action(self, p):
        y = self.meta["action"]
        stats = event_stats(p[self.unique], y[self.unique])
        return (dict(action=nll(p[np.arange(len(p)), y.clip(min=0)])),
                dict(action_top1=stats["action_top1"], macro_f1=stats["macro_f1"]))

    def player_action(self, pair):
        pairloss, given = pair_endpoint(pair, self.meta["action"].clip(min=0), self.meta["slot"].clip(min=0))
        return dict(pair=pairloss, given=given)

    def load_full(self, path):
        with np.load(path) as f:
            align(f, self.meta, slice(None))
            return f["full"]

    def place(self, name, seed, path, with_pairs=False, full=False):
        p, joint, clock = self.load_place(path)
        ls, ex = self.actor(p.sum(2))
        la, ea = self.action(p.sum(1))
        pairs = self.player_action(p) if with_pairs else {}
        record = dict(full=self.load_full(path.parent / "full.npz")) if full else {}
        self.record(name, seed, dict(**ls, **la, joint=nll(joint), clock=clock, **pairs, **record), dict(**ex, **ea))
        return p

    def expand(self, array):
        out = np.zeros((len(self.game), *array.shape[1:]), array.dtype)
        out[self.unique] = array
        return out

    def actor_baseline(self, name, seed, path):
        pi = self.expand(self.load_baseline(path, "pi"))
        loss, extra = self.actor(pi)
        self.record(name, seed, loss, extra)
        return pi

    def event_model(self, name, seed, path):
        e = self.load_baseline(path, "logp")
        loss, extra = self.action(self.expand(e))
        self.record(name, seed, loss, extra)
        return e

    def set_returns(self, return_slot):
        self.return_slot = return_slot
        self.masks["return_binary"] = self.named & (return_slot >= 0)
        self.masks["actual_return"] = self.masks["return_binary"] & (self.meta["slot"] == return_slot)

    def compare(self, comp, model, metrics, reps=10000, family=1):
        """Loss of comp minus loss of model on every metric, averaged over the seeds, with match intervals
        (Bonferroni-adjusted for a family of comparisons)."""
        result = {}
        for metric in metrics:
            a, b = self.by_seed[comp], self.by_seed[model]
            assert a.keys() == b.keys() and len(a) == 3
            mask = self.masks[metric]
            delta = np.mean([a[s][metric].astype(float) - b[s][metric] for s in sorted(a)], axis=0)
            result[metric] = interval(np.where(mask, delta, np.nan), self.game, reps=reps, family=family)
        return result

    def means(self):
        """Seed means of every model's metrics, and the skill relative to the role prior."""
        per_seed = pd.DataFrame(self.rows)
        avg = per_seed.drop(columns="seed").groupby("model", sort=False).mean()
        if "role_prior" in avg.index:
            avg["actor_skill"] = 1 - avg["actor"] / avg.loc["role_prior", "actor"]
        return avg, per_seed

    def game_losses(self):
        return pd.concat(self.games, ignore_index=True)


def ndcg(scores, target):
    """nDCG@3 and @5 with one relevant candidate; tied scores share the average discount of their positions."""
    truth = scores[np.arange(len(target)), target][:, None]
    assert np.isfinite(scores).all() and (truth > 0).all()
    ahead = (scores > truth).sum(1)
    tied = (scores == truth).sum(1)
    discounts = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, 7)))]
    return tuple(((discounts[np.minimum(ahead + tied, k)] - discounts[np.minimum(ahead, k)]) / tied).mean() for k in (3, 5))


def identity_measures(truth, pred, prob, classes):
    """Queries, classes, NLL, Top-1 and macro-F1 over the given classes (player identifiers or action classes)."""
    values, idx = np.unique(np.r_[truth, pred, classes], return_inverse=True)
    n = len(truth)
    y, p, selected = np.split(idx, [n, 2 * n])
    total = np.bincount(y, minlength=len(values)) + np.bincount(p, minlength=len(values))
    tp = np.bincount(y[y == p], minlength=len(values))
    f1 = (2 * tp / np.maximum(total, 1))[selected].mean()
    return dict(queries=len(y), classes=len(classes), nll=float(nll(prob).mean()), top1=float((y == p).mean()),
                macro_f1=float(f1))
