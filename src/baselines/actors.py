"""Actor baselines: conditional logits and a gradient-boosted model with one softmax over the candidates of every
query, fitted on the candidate features of build_actor_features.py."""

import lightgbm as lgb
import numpy as np
from scipy import sparse
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from sklearn.preprocessing import OneHotEncoder

from eventdata.schema import ACTIONS
from training.blocks import holdout_games
from training.io import npy_memmap, save_booster, write_json

CAT = ["group", "recency", "win_type", "win_zone", "anchor_type", "anchor_zone", "half"]
CONT = ["dL", "dM", "dLast", "last_age", "seen", "cont", "move_count", "move_share", "move_long", "move_role",
        "win_n", "win_age", "clock", "run"] + [f"share{k}" for k in range(9)]

FEATURES = {
    "role_prior": ["group"],
    "recency": ["recency"],
    "logit_distance": ["group", "recency", "dL"],
    "logit_transition": ["group", "recency", "cont", "move_count", "move_share", "move_long", "move_role"],
    "logit_features": CAT + CONT + ["ambiguous"],
    "feature_gbdt": CAT + CONT + ["ambiguous"],
    "feature_gbdt_given_action": CAT + CONT + ["ambiguous"],
}


class Sample:
    """Candidate features of the queries with a unique target in the games of the parts (training.blocks.Part)."""

    def __init__(self, parts, names):
        self.names = names
        arrays = {k: [] for k in ("x", "valid", "slot", "zone", "action", "other", "target_id", "sec", "team",
                                  "period", "game")}
        self.kickoff = {}
        for part in parts:
            for game, kickoff in zip(part.games, part.kickoff):
                with np.load(part.folder / f"{game:03}.npz") as f:
                    use = f["action"] >= 0
                    arrays["x"].append(np.stack([f[k][use] for k in self.names], axis=-1))
                    arrays["game"].append(np.full(use.sum(), part.offset + game))
                    for k in arrays.keys() - {"x", "game"}:
                        arrays[k].append(f[k][use])
                self.kickoff[part.offset + game] = kickoff
        for k, val in arrays.items():
            setattr(self, k, np.concatenate(val))


def softmax(score, valid):
    u = np.where(valid, score, -np.inf)
    e = np.exp(u - u.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def design(part, encoder, cats, cont, cfg, fit):
    """One-hot categories; distances in 30 m units with hinge terms at the knots and a missing indicator."""
    arr = part.x.reshape(-1, len(part.names))
    ids = arr[:, [part.names.index(k) for k in cats]]
    parts = [encoder.fit_transform(ids) if fit else encoder.transform(ids)]
    for key in cont:
        v = arr[:, part.names.index(key)]
        if key in ("dL", "dM", "dLast"):
            parts.append(np.column_stack([np.isnan(v), np.nan_to_num(v) / 30]
                                         + [np.maximum(np.nan_to_num(v) - k, 0) / 30 for k in cfg["distance_knots_m"]]))
        else:
            parts.append(np.nan_to_num(v[:, None]))
    return sparse.hstack(parts, format="csr", dtype=np.float32)


def fit_linear(train, cfg):
    """Conditional logit by maximum likelihood with an L2 penalty; returns the fit (coefficients and the
    categories of the one-hot terms)."""
    cats = [k for k in train.names if k in CAT]
    cont = [k for k in train.names if k not in CAT]
    encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    X = design(train, encoder, cats, cont, cfg, True)
    known = train.slot >= 0
    y = np.zeros(train.valid.shape)
    y[np.flatnonzero(known), train.slot[known]] = 1
    rows = np.arange(len(y))[known]
    l2 = cfg["linear_l2"]

    def objective(w):
        scores = (X @ w).reshape(y.shape)
        p = softmax(scores, train.valid)
        loss = -np.log(p[rows, train.slot[known]]).mean() + l2 * np.dot(w, w) / 2
        err = (p - y) * known[:, None] / len(rows)
        return loss, X.T @ err.ravel() + l2 * w

    res = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-9})
    if not res.success:
        raise RuntimeError(res.message)
    return dict(iterations=res.nit, coefficients=res.x.tolist(), categories=[x.tolist() for x in encoder.categories_])


def linear_scores(sample, fit, cfg):
    """Scores of the candidates of sample under a fitted conditional logit."""
    cats = [k for k in sample.names if k in CAT]
    cont = [k for k in sample.names if k not in CAT]
    encoder = OneHotEncoder(categories=[np.array(c) for c in fit["categories"]], handle_unknown="ignore",
                            dtype=np.float32)
    encoder.fit(np.array([c[0] for c in fit["categories"]])[None])
    return (design(sample, encoder, cats, cont, cfg, False) @ np.array(fit["coefficients"])).reshape(sample.valid.shape)


def grid_choice(choices, tolerance):
    """Fewest trees among the checkpoints within tolerance of the lowest holdout NLL."""
    if not choices or not np.isfinite([item[0] for item in choices]).all():
        raise ValueError("Expected a nonempty, finite tree selection curve")
    minimum = min(item[0] for item in choices)
    return min((item for item in choices if item[0] <= minimum + tolerance), key=lambda item: item[1])


def fit_temperature(score, valid, labels, bounds):
    """Fit temperature using the masked log-softmax loss of the observed candidate."""
    rows = np.arange(len(labels))
    if not valid[rows, labels].all() or not np.isfinite(score[valid]).all():
        raise ValueError("Invalid target or nonfinite valid candidate score on the training holdout")
    # Subtract the observed logit once. logsumexp stays finite even if its probability underflows.
    relative = np.where(valid, score, -np.inf) - score[rows, labels][:, None]
    opt = minimize_scalar(lambda t: logsumexp(relative / t, axis=1).mean(), method="bounded", bounds=bounds)
    if not opt.success or not np.isfinite([opt.fun, opt.x]).all():
        raise ValueError(f"Temperature fit failed: {opt.message}")
    return float(opt.fun), float(opt.x)


def max_abs_leaf_output(path):
    """Maximum absolute leaf contribution in a saved LightGBM text model, after shrinkage."""
    peaks = []
    with path.open() as model:
        for line in model:
            if line.startswith("leaf_value="):
                peaks.append(np.abs(np.fromstring(line.split("=", 1)[1], sep=" ")).max())
    if not peaks or not np.isfinite(peaks).all():
        raise ValueError(f"Missing or nonfinite leaf values in {path}")
    return float(max(peaks))


def candidate_matrix(x, rows, slots, action, conditional):
    data = x[rows, slots]
    return np.column_stack([data, action[rows]]) if conditional else data


def candidate_objective(rows, starts, y):
    """Gradient and diagonal Hessian for one softmax per query."""
    def objective(score, dataset):
        v = np.exp(score - np.maximum.reduceat(score, starts)[rows])
        p = v / np.add.reduceat(v, starts)[rows]
        return p - y, p * (1 - p)
    return objective


def scores(model, x, valid, action, n, conditional, threads):
    rows, slots = np.nonzero(valid)
    score = np.zeros(valid.shape, np.float64)
    score[rows, slots] = model.predict(candidate_matrix(x, rows, slots, action, conditional), num_iteration=n,
                                       num_threads=threads)
    return score


def boosted(train, cfg, seed, conditional, dest):
    """Gradient-boosted trees with a softmax over the candidates of every query.

    The number of trees and a temperature are chosen on the last share of the training games in kickoff order:
    checkpoints of one booster grown on the earlier games are evaluated on the fixed grid. The fewest trees
    within the tolerance of the lowest holdout NLL are kept, and
    the booster is refit on all training games and saved with the chosen trees and temperature (model.txt,
    fit.json). With conditional, the target's action class is an input.
    """
    threads = cfg["threads"]
    leaf_limit = cfg["max_abs_leaf_contribution"]
    if not np.isfinite(leaf_limit) or leaf_limit <= 0:
        raise ValueError("The bound on the contribution of one tree must be finite and positive")
    delta_step = leaf_limit / cfg["learning_rate"] if conditional else cfg["ordinary_max_delta_step"]
    holdout = holdout_games(train, cfg["chronological_validation_share"])
    cut = holdout[0]
    split = ~np.isin(train.game, holdout)

    def fit(mask, ntrees, select=None):
        valid = train.valid[mask]
        rows, slots = np.nonzero(valid)
        starts = np.r_[0, np.cumsum(valid.sum(1))[:-1]]
        data = candidate_matrix(train.x[mask], rows, slots, train.action[mask], conditional)
        y = (train.slot[mask][rows] == slots).astype(float)
        cats = [i for i, k in enumerate(train.names) if k in CAT]
        if conditional:
            cats.append(len(train.names))

        objective = candidate_objective(rows, starts, y)

        params = dict(objective="none", metric="None", verbosity=-1, seed=seed, num_threads=threads,
                      deterministic=True, force_col_wise=True, learning_rate=cfg["learning_rate"],
                      num_leaves=cfg["num_leaves"], min_data_in_leaf=cfg["min_data_in_leaf"],
                      max_delta_step=delta_step)
        dataset = lgb.Dataset(data, label=y, categorical_feature=cats, params=params)
        if select is None:
            return lgb.train(dict(params, objective=objective), dataset, num_boost_round=ntrees)
        # One booster: every holdout checkpoint is a prefix of it.
        model = lgb.Booster(params=params, train_set=dataset)
        select(model, objective)

    valid = train.valid[~split]
    labels = train.slot[~split]
    choices = []

    hold_x = train.x[~split]
    hold_action = train.action[~split]

    def select(model, objective):
        previous = 0
        hold_rows, hold_slots = np.nonzero(valid)
        hold_data = candidate_matrix(hold_x, hold_rows, hold_slots, hold_action, conditional)
        score = np.zeros(valid.shape)
        for n in cfg["trees"]:
            for _ in range(previous, n):
                model.update(fobj=objective)
            if model.current_iteration() != n:
                raise ValueError(f"Expected {n} fitted trees")
            score[hold_rows, hold_slots] += model.predict(hold_data, start_iteration=previous,
                                                          num_iteration=n - previous, num_threads=threads)
            loss, temp = fit_temperature(score, valid, labels, cfg["temperature_range"])
            choices.append((loss, n, temp))
            write_json(dest / "holdout_curve.json", choices)
            print("holdout", seed, n, choices[-1][0], flush=True)
            previous = n

    fit(split, None, select=select)
    loss, n, temp = grid_choice(choices, cfg["plateau_tolerance_nats"])
    print("refit", seed, n, flush=True)
    model = fit(np.ones(len(train.game), bool), n)
    save_booster(dest / "model.txt", model)
    peak = max_abs_leaf_output(dest / "model.txt")
    if peak > leaf_limit + 1e-12:
        raise ValueError(f"Leaf contribution {peak} exceeds {leaf_limit}")
    write_json(dest / "fit.json", dict(trees=n, temperature=temp, chronological_start=int(cut),
                                       max_delta_step=delta_step, max_abs_leaf_contribution=leaf_limit,
                                       observed_max_abs_leaf=peak,
                                       train_holdout_nll=loss, grid=choices, train_start=int(train.game.min()),
                                       train_stop=int(train.game.max() + 1), holdout_games=len(holdout)))


def boosted_forecast(model, fit, val, conditional, threads, dest):
    """Candidate distribution of every query of val under a saved booster; with conditional, the distribution
    given every action class is written to forecast.npy and None is returned."""
    n, temp = fit["trees"], fit["temperature"]
    if conditional:
        with npy_memmap(dest / "forecast.npy", "float32", (len(val.game), len(ACTIONS), val.valid.shape[1])) as output:
            for action in range(len(ACTIONS)):
                for start in range(0, len(val.game), 4096):
                    take = slice(start, start + 4096)
                    v = val.valid[take]
                    s = scores(model, val.x[take], v, np.full(len(v), action), n, True, threads)
                    prob = softmax(s / temp, v).astype("float32")
                    observed = np.flatnonzero(val.action[take] == action)
                    if not np.isfinite(prob).all() or (prob[observed, val.slot[take][observed]] <= 0).any():
                        raise ValueError(f"Invalid conditional forecast or zero probability for the observed actor at action {action}")
                    output[take, action] = prob
        return None
    return softmax(scores(model, val.x, val.valid, val.action, n, False, threads) / temp, val.valid)
