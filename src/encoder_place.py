"""Train one event encoder with the PLACE decoder on the pooled training matches or forecast one league's development games."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from blocks.inputs import META
from models.encoder_place import CANDIDATES, NATIVE, EncoderPlace
from models.event_heads import keys_for
from train_event_baseline import native_normalization, pretrained
from train_place import audit
from training.blocks import Block, league_part, scope_parts
from training.fitting import deterministic, export_forecast, fit_model
from training.io import write_json


def read(path):
    return json.loads(path.read_text())


def input_block(query_parts, native_parts, family):
    block = Block(query_parts, CANDIDATES, include_profiles=False)
    native = Block(native_parts, NATIVE[family])
    np.testing.assert_array_equal(block.game, native.game)
    for key in META:
        np.testing.assert_array_equal(block.data[key], native.data[key], err_msg=key)
    block.data.update({k: native.data[k] for k in NATIVE[family]})
    return block


def run(a):
    cfg, task, events = read(a.model), read(a.task), read(a.baselines)
    encoders = read(a.encoders)["encoders"]
    if a.seed not in cfg["seeds"]:
        raise ValueError(a.seed)
    deterministic(a.seed)
    model = EncoderPlace(
        a.family, encoders, events["lem"]["history_rows"], task["time_bins"]["bounds_seconds"], cfg
    )
    device = torch.device(a.device)
    model.to(device)
    if a.stage == "forecast":
        model.load_state_dict(torch.load(a.run / "model.pt", map_location=device, weights_only=True))
        league = read(a.league)
        games = range(*league["games"]["development"])
        parts = [[league_part(league, a.data / league["name"] / sub, games, 0)] for sub in ("queries", "native")]
        export_forecast(model, input_block(*parts, a.family), device, a.out)
        return
    if a.family == "lem":
        warm_curve = read(a.warm_selection)
        epochs = min(warm_curve, key=lambda r: r["nll"])["epoch"]
        args = SimpleNamespace(
            model="lem",
            player=False,
            joint_weight=1.0,
            seed=a.seed,
            cfg=events,
            device=device,
            scope_leagues=[read(a.leagues / (p["league"] + ".json")) for p in read(a.scope)["parts"]],
            data=a.data,
            encoders=encoders,
        )
        warm = pretrained(args, keys_for("lem", False), epochs=epochs)
        model.native.load_state_dict({k: warm[k] for k in model.native.state_dict()})
    parts = [scope_parts(a.scope, a.leagues, a.data, sub) for sub in ("queries", "native")]
    train = input_block(*parts, a.family)
    if a.family != "lem":
        rows = np.flatnonzero(train.data["action"] >= 0)
        mean, scale = native_normalization(train, NATIVE[a.family][1], rows)
        model.mean.copy_(torch.as_tensor(mean))
        model.scale.copy_(torch.as_tensor(scale))
    write_json(a.out / "audit.json", audit(model, train, device))
    deterministic(a.seed)
    fit_model(model, train, device, a.seed, cfg["training"], a.out)
    write_json(
        a.out / "fit.json",
        dict(
            family=a.family,
            scope=a.scope.stem,
            model=str(a.model),
            seed=a.seed,
            profiles=cfg["profile"],
            history=cfg["history"],
            layers=cfg["layers"],
            warm_epochs=epochs if a.family == "lem" else 0,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    train, forecast = sub.add_parser("train"), sub.add_parser("forecast")
    for cmd in (train, forecast):
        cmd.add_argument("--family", choices=list(NATIVE), required=True)
        cmd.add_argument("--seed", type=int, required=True)
        cmd.add_argument("--device", required=True)
        for key in ("task", "model", "baselines", "encoders", "data", "out"):
            cmd.add_argument("--" + key, type=Path, required=True)
    for key in ("scope", "leagues"):
        train.add_argument("--" + key, type=Path, required=True)
    train.add_argument(
        "--warm-selection", type=Path, help="LEM pretraining selection curve from its pooled native selection run"
    )
    for key in ("league", "run"):
        forecast.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "train" and (args.family == "lem") != (args.warm_selection is not None):
        train.error("Pass --warm-selection for LEM only")
    run(args)
