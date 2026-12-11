"""Train the PLACE model on a training scope (configs/training/) or on the other folds of a cross-fitting split.

Writes audit.json (checks before training) and model.pt to --out; forecasts are written by forecast_place.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.place import Place
from training.blocks import MODEL_INPUT, Block, league_part, scope_parts
from training.fitting import deterministic, fit_model
from training.io import write_json

PERMUTATION = [9, 23, 7, 5, 12, 3, 11, 13, 19, 4, 6, 17, 1, 15, 2, 20, 21, 18, 8, 22, 0, 10, 16, 14]


@torch.no_grad()
def audit(model, train, device):
    """Checks before training: probabilities sum to one, empty slots get no mass, the output follows any reordering
    of the candidates, the loss equals the likelihood of each type of observation (unique target with known and
    unknown zone, tied next records, no next record), and the forecast ends at the half end."""
    model.eval()
    x = train.data
    unique = x["action"] >= 0
    rows = [np.flatnonzero(m)[0] for m in (unique & (x["zone"] >= 0), unique & (x["zone"] < 0),
                                           ~unique & x["observed"], ~x["observed"])]
    d = train.batch(rows, device)
    full, surv = model.forecast(d)
    torch.testing.assert_close(full.sum((1, 2, 3)), torch.ones_like(surv))
    assert (full[~d["valid"]] == 0).all()
    perm = torch.tensor(PERMUTATION, device=device)
    changed = dict(d)
    for key in ("roster", "valid", "group", "member", "opponent", "mem_action", "mem_zone", "mem_age",
                "mem_earlier"):
        changed[key] = d[key][:, perm]
    changed["slot"] = torch.where(d["slot"] >= 0, torch.argsort(perm)[d["slot"].clamp_min(0)], -1)
    shuffled, ss = model.forecast(changed)
    torch.testing.assert_close(shuffled, full[:, perm], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(ss, surv)
    torch.testing.assert_close(shuffled.sum((1, 2)), full.sum((1, 2)))
    torch.testing.assert_close(model.loss(d), model.loss(changed))
    state = model.state(d)
    rates, ac = model.pieces(d, state)
    w = d["wait"].float()
    k = torch.bucketize(w.contiguous(), model.left[1:], right=True)
    i = torch.arange(len(w), device=device)
    clock = ac(w).sum(1) - d["observed"] * torch.log(rates[i, k])
    cell, branch = model.decode(d, state, k)
    expected = clock.clone()
    expected[0] -= cell[0, d["slot"][0], d["zone"][0]] + branch[0, d["slot"][0], d["zone"][0], d["action"][0]]
    slot, action = d["slot"][1], d["action"][1]
    expected[1] -= torch.log((cell[1, slot].exp() * branch[1, slot, :, action].exp()).sum())
    torch.testing.assert_close(expected.mean(), model.loss(d))
    t = torch.full_like(w, 0.25)
    torch.testing.assert_close(ac(t)[:, 1:], torch.zeros_like(ac(t)[:, 1:]))
    short = dict(d, sec=torch.full_like(d["sec"], 2699.75))
    short_pred, short_surv = model.forecast(short)
    c, lp = model.decode(d, state, torch.zeros_like(k))
    torch.testing.assert_close(short_pred, (c[..., None] + lp).exp())
    torch.testing.assert_close(short_surv, (-0.25 * rates[:, 0]).exp())
    return dict(
        rows=[int(v) for v in rows],
        permutation_cells=float((shuffled - full[:, perm]).abs().max()),
        normalization_error=float((full.sum((1, 2, 3)) - 1).abs().max()),
        loss=float(model.loss(d)),
        known_unknown_tied_censored=True,
        truncated_horizon=True,
    )


def model_config(path, variant):
    cfg = json.loads(path.read_text())
    if variant:
        settings = json.loads(variant.read_text())
        unknown = settings.keys() - {"history", "window", "actor_action_coupling", "time_coupling"}
        if unknown:
            raise ValueError(f"Unknown ablation settings: {sorted(unknown)}")
        cfg.update(settings)
    return cfg


def build(cfg, task):
    return Place(task["time_bins"]["bounds_seconds"], cfg["width"], cfg["layers"], cfg["heads"],
                 **{k: cfg[k] for k in ("history", "window", "actor_action_coupling", "time_coupling")})


def fold_games(folds, fold, role):
    """Games of a cross-fitting split: those of the fold (scored) or of the other folds (training)."""
    if role == "scored":
        return sorted(folds["folds"][fold])
    return sorted(g for i, games in enumerate(folds["folds"]) if i != fold for g in games)


def training_parts(a):
    if a.scope:
        return scope_parts(a.scope, a.leagues, a.data, "queries")
    folds = json.loads(a.folds.read_text())
    league = json.loads((a.leagues / f"{folds['league']}.json").read_text())
    return [league_part(league, a.data / folds["league"] / "queries", fold_games(folds, a.fold, "training"),
                        league["game_offset"])]


def run(a):
    task = json.loads(a.task.read_text())
    cfg = model_config(a.model, a.variant)
    if a.seed not in cfg["seeds"]:
        raise ValueError(f"Seed {a.seed} is not in the configuration")
    deterministic(a.seed)
    device = torch.device(a.device)
    model = build(cfg, task).to(device)
    train = Block(training_parts(a), MODEL_INPUT, include_profiles=False)
    write_json(a.out / "audit.json", audit(model, train, device))
    fit_model(model, train, device, a.seed, cfg["training"], a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("task", "model", "leagues", "data", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--variant", type=Path, help="module settings from configs/ablations/")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--scope", type=Path, help="training scope, configs/training/<name>.json")
    where.add_argument("--folds", type=Path, help="cross-fitting split, configs/crossfit/<league>_folds.json")
    p.add_argument("--fold", type=int, help="fold whose games are left out of training (with --folds)")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--device", required=True)
    args = p.parse_args()
    if (args.folds is None) != (args.fold is None):
        p.error("--fold goes with --folds")
    run(args)
