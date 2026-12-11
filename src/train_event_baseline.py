"""Train an event model on a training scope (configs/training/).

Selection (--league, --games): four recipes are trained on the earlier games of the scope and checked every few
epochs on the last share of its games in kickoff order; the checkpoint and a temperature are chosen there, and the
chosen recipe is refit on all games of the scope. The plain run writes the original form (fixed recipe) and the tuned
form, the player run the player-informed form, each with the forecasts of the evaluation games (forecast.npz,
model.pt) and selection.json, curve.json and, for LEM, warm_selection.json. LEM starts from field-wise pretraining
on the early games of the leagues of the scope, with its epoch chosen on held-out games.

Refit (--selection, --form): one form is refit on the scope with the recipe, epochs and temperature chosen by a
selection run of the same form and seed (the original form keeps its fixed recipe); writes model.pt and fit.json.
Forecasts of refit models are written by forecast_event_baseline.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from blocks.inputs import META
from models.event_heads import EventModel, keys_for
from training.blocks import Block, league_part, scope_parts, split_parts
from training.fitting import deterministic, rotate_orders
from training.io import save_npz, save_torch, write_json
from training.selection import checkpoint_choice, select_temp, temperature_grid


@torch.no_grad()
def pred(model, block, device, temp=1):
    """Log-probabilities of the action of every query with a unique target."""
    model.eval()
    valid = np.flatnonzero(block.data["action"] >= 0)
    chunks = []
    for j in range(0, len(valid), 256):
        lp, _ = model(block.batch(valid[j : j + 256], device))
        chunks.append((lp / temp).log_softmax(-1).cpu().numpy())
    return valid, np.concatenate(chunks)


def measure(model, block, device):
    rows, lp = pred(model, block, device)
    y = block.data["action"][rows]
    loss = -lp[np.arange(len(y)), y]
    _, game = np.unique(block.game[rows], return_inverse=True)
    counts = np.bincount(game)
    return dict(nll=float(loss.mean()), top1=float((lp.argmax(1) == y).mean()), counts=counts.tolist(),
                games=(np.bincount(game, weights=loss) / counts).tolist())


def new_model(a):
    return EventModel(a.model, a.player, a.joint_weight, a.cfg["lem"]["history_rows"], a.encoders).to(a.device)


def native_normalization(train, key, rows):
    """Continuous native inputs, standardized over visible tokens of training rows with a unique action."""
    sums = np.zeros(train.data[key].shape[-1])
    sq = sums.copy()
    count = 0
    for j in range(0, len(rows), 1024):
        ix = rows[j:j + 1024]
        x = train.data[key][ix][train.data[key.replace("_cont", "_valid")][ix]].astype("d")
        sums += x.sum(0)
        sq += (x * x).sum(0)
        count += len(x)
    return sums / count, np.sqrt(np.maximum(sq / count - (sums / count) ** 2, 1e-10))


def fit(a, train, val, recipe, epochs, warm=None, pretrain=False):
    """Fit one recipe for epochs; with val, record the holdout NLL and Top-1 every few epochs."""
    cfg = a.cfg
    deterministic(a.seed)
    model = new_model(a)
    if warm is not None:
        model.net.load_state_dict(warm)
    use = np.flatnonzero(train.data["action"] >= 0)
    if a.model != "lem":
        mean, scale = native_normalization(train, keys_for(a.model, False)[1], use)
        model.mean.copy_(torch.as_tensor(mean))
        model.scale.copy_(torch.as_tensor(scale))
    spec = cfg["recipes"][recipe]
    if spec["class_weights"] and a.model != "lem":
        for name, w in (("action", model.class_weight), ("zone20", model.zone_weight)):
            if name in train.data:
                y = train.data[name][use]
                n = np.bincount(y[y >= 0], minlength=len(w))
                if (n == 0).any():
                    raise ValueError(f"Empty training class in {name}: {n}")
                w.copy_(torch.tensor(n.sum() / (len(n) * n)))
    lr = spec["learning_rate"]
    opt = getattr(torch.optim, spec["optimizer"])(model.parameters(), lr=lr, weight_decay=spec["weight_decay"])
    order = rotate_orders(train.game[use], a.seed, epochs, cfg["queries_per_match"])
    curve = []
    for epoch, rr in enumerate(order, 1):
        model.train()
        opt.param_groups[0]["lr"] = lr * cfg["decay_factor"] ** sum(int(epoch > e) for e in cfg["decay_after"])
        for j in range(0, len(rr), cfg["batch"]):
            d = train.batch(use[rr[j : j + cfg["batch"]]], a.device)
            loss = model.warm(d) if pretrain else model.loss(d)
            if not torch.isfinite(loss):
                raise FloatingPointError((a.model, a.seed, recipe, epoch, loss))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
            opt.step()
        if val is not None and epoch % cfg["checkpoint_every"] == 0:
            if pretrain:
                model.eval()
                vr = np.flatnonzero(val.data["action"] >= 0)
                with torch.no_grad():
                    value = sum(float(model.warm(val.batch(vr[k : k + 256], a.device))) * len(vr[k : k + 256])
                                for k in range(0, len(vr), 256)) / len(vr)
                item = dict(nll=value)
            else:
                item = measure(model, val, a.device)
            curve.append(dict(**item, epoch=epoch, recipe=recipe))
        if epoch % 40 == 0:
            print(a.model, "player" if a.player else "plain", "pretraining" if pretrain else recipe, epoch, flush=True)
    return model, curve


def write_forecast(test, rows, lp, out):
    np.testing.assert_allclose(np.exp(lp).sum(1), 1, atol=2e-6)
    save_npz(out / "forecast.npz", logp=lp, game=test.game[rows], **{k: test.data[k][rows] for k in META})


def export(model, test, rows, lp, out):
    write_forecast(test, rows, lp, out)
    save_torch(out / "model.pt", model.state_dict())


def lem_block(a, keys, name, bank):
    """Games of a LEM pretraining range in every league of the scope, all reading the bank of one cut."""
    first, last = a.cfg["lem"][name]
    return Block([league_part(league, a.data / league["name"] / "native", list(range(first, last)),
                              league["game_offset"], bank) for league in a.scope_leagues], keys)


def pretrained(a, keys, epochs=None, out=None):
    """LEM weights after field-wise pretraining; the number of epochs is chosen on held-out games when not given."""
    lem = a.cfg["lem"]
    if epochs is None:
        _, curve = fit(a, lem_block(a, keys, "pretraining", lem["pretraining"][1]),
                       lem_block(a, keys, "pretraining_holdout", lem["pretraining"][1]), a.cfg["original"]["recipe"],
                       a.cfg["epochs"], pretrain=True)
        epochs = min(curve, key=lambda r: r["nll"])["epoch"]
        for o in out:
            write_json(o / "warm_selection.json", curve)
    model, _ = fit(a, lem_block(a, keys, "pretraining_refit", lem["pretraining_refit"][1]), None,
                   a.cfg["original"]["recipe"], epochs, pretrain=True)
    return {k: v.detach().cpu() for k, v in model.net.state_dict().items()}


def run_selection(a, keys):
    names = [f"{a.model}_player"] if a.player else [a.model, f"{a.model}_tuned"]
    outs = [a.runs / (n + a.suffix) / str(a.seed) for n in names]
    warm = pretrained(a, keys, out=outs) if a.model == "lem" else None
    parts = scope_parts(a.scope, a.leagues, a.data, "native")
    earlier, holdout = split_parts(parts, a.cfg["selection"]["holdout_share"])
    train, cal = Block(earlier, keys), Block(holdout, keys)
    curve = []
    for recipe in range(len(a.cfg["recipes"])):
        model, r = fit(a, train, cal, recipe, a.cfg["epochs"], warm)
        curve.extend(r)
        del model
    selected = checkpoint_choice(curve, "top1")
    recipe, epoch = selected["recipe"], selected["epoch"]
    model, _ = fit(a, train, None, recipe, epoch, warm)
    rows, lp = pred(model, cal, a.device)
    temp = select_temp(lp, cal.data["action"][rows], temperature_grid(a.cfg["temperature"]))
    selection = dict(recipe=recipe, epoch=epoch, temperature=temp, scope=a.scope.stem,
                     holdout_games=sorted(int(g) for g in np.unique(cal.game)))
    del model, train, cal
    league = json.loads(a.league.read_text())
    train = Block(parts, keys)
    test = Block([league_part(league, a.data / league["name"] / "native", list(range(*league["games"][a.games])), 0)],
                 keys)
    original = a.cfg["original"]
    forms = [(outs[-1], recipe, epoch, temp)]
    if not a.player:
        forms.insert(0, (outs[0], original["recipe"], original["epochs"], original["temperature"]))
    for out, r, ep, t in forms:
        if out == outs[-1]:
            write_json(out / "selection.json", selection)
            write_json(out / "curve.json", curve)
        model, _ = fit(a, train, None, r, ep, warm)
        rows, lp = pred(model, test, a.device, t)
        export(model, test, rows, lp, out)


def run_refit(a, keys):
    if a.form == "original":
        o = a.cfg["original"]
        recipe, epoch, temp = o["recipe"], o["epochs"], o["temperature"]
    else:
        s = json.loads((a.selection / "selection.json").read_text())
        recipe, epoch, temp = s["recipe"], s["epoch"], s["temperature"]
    warm = None
    if a.model == "lem":
        curve = json.loads((a.selection / "warm_selection.json").read_text())
        warm = pretrained(a, keys, epochs=min(curve, key=lambda r: r["nll"])["epoch"])
    train = Block(scope_parts(a.scope, a.leagues, a.data, "native"), keys)
    model, _ = fit(a, train, None, recipe, epoch, warm)
    save_torch(a.out / "model.pt", model.state_dict())
    write_json(a.out / "fit.json", dict(form=a.form, recipe=recipe, epoch=epoch, temperature=temp,
                                        selection=str(a.selection), scope=a.scope.stem))


def setup(a):
    a.cfg = json.loads(a.baselines.read_text())
    a.encoders = json.loads(a.encoder_config.read_text())["encoders"]
    if a.seed not in a.cfg["seeds"]:
        raise ValueError(f"Seed {a.seed} is not in the configuration")
    a.joint_weight = a.cfg["player"]["joint_weight"] if a.player else 1.0
    return keys_for(a.model, a.player)


def run(a):
    keys = setup(a)
    a.scope_leagues = [json.loads((a.leagues / f"{item['league']}.json").read_text())
                       for item in json.loads(a.scope.read_text())["parts"]]
    if a.selection is None:
        run_selection(a, keys)
    else:
        run_refit(a, keys)


def arguments(p):
    p.add_argument("--baselines", type=Path, required=True, help="configs/event_baselines.json")
    p.add_argument("--encoders", dest="encoder_config", type=Path, required=True)
    p.add_argument("--model", choices=["seq2event", "nmstpp", "lem"], required=True)
    p.add_argument("--player", action="store_true", help="player-informed form")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--leagues", type=Path, required=True, help="configs/leagues")
    p.add_argument("--data", type=Path, required=True, help="data/blocks")
    p.add_argument("--scope", type=Path, required=True, help="training scope, configs/training/<name>.json")
    p.add_argument("--league", type=Path, help="selection: league of the evaluation games")
    p.add_argument("--games", help="selection: game range of the evaluation games")
    p.add_argument("--runs", type=Path, help="selection: folder of the runs, written to <runs>/<form><suffix>/<seed>")
    p.add_argument("--suffix", default="", help="selection: appended to the names of the forms")
    p.add_argument("--selection", type=Path, help="refit: the selection run of the form and seed")
    p.add_argument("--form", choices=["original", "tuned", "player"], help="refit: the form")
    p.add_argument("--out", type=Path, help="refit: run folder")
    args = p.parse_args()
    selection = [args.league, args.games, args.runs]
    refit = [args.selection, args.form, args.out]
    if not (all(v is None for v in refit) and None not in selection or all(v is None for v in selection) and None not in refit):
        p.error("give --league, --games and --runs (selection) or --selection, --form and --out (refit)")
    if args.selection is not None and (args.form == "player") != args.player:
        p.error("--form player goes with --player")
    run(args)
