"""Forecasts of a fitted actor baseline (--run) for a set of games of a league.

Writes forecast.npz, the candidate distribution of every query with a unique target, or for the action-conditioned
model forecast.npy (the candidate distribution given every action class) and keys.npz.
"""

import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np

from baselines.actors import FEATURES, Sample, boosted_forecast, linear_scores, softmax
from training.blocks import league_part
from training.io import save_npz


def run(a):
    cfg = json.loads(a.baselines.read_text())
    league = json.loads(a.league.read_text())
    val = Sample([league_part(league, a.blocks, list(range(*league["games"][a.games])), 0)], FEATURES[a.model])
    meta = {k: getattr(val, k) for k in ("game", "target_id", "slot", "action", "zone", "sec", "period")}
    fit = json.loads((a.run / "fit.json").read_text())
    if a.model.startswith("feature_gbdt"):
        booster = lgb.Booster(model_file=str(a.run / "model.txt"))
        probs = boosted_forecast(booster, fit, val, a.model == "feature_gbdt_given_action", cfg["boosting"]["threads"],
                                 a.out)
    else:
        probs = softmax(linear_scores(val, fit, cfg["features"]), val.valid)
    if probs is None:
        save_npz(a.out / "keys.npz", **meta)
    else:
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
        assert (probs[~val.valid] == 0).all()
        save_npz(a.out / "forecast.npz", pi=probs.astype("f"), **meta)


def launch_gpu_export(a, spec):
    """Use the explicitly configured GPU and its isolated Python environment for this development forecast."""
    cfg = json.loads(Path(spec).read_text())
    gpu = str(cfg["devices"][a.run.name][json.loads(a.league.read_text())["name"]])
    lock = Path(cfg["lock_dir"]) / (gpu + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    python = cfg["python"]
    args = [python, "-B", "src/forecast_conditional_gpu.py", "--execution", spec, "--device-lock", str(lock),
            "--league", str(a.league), "--blocks", str(a.blocks), "--run", str(a.run),
            "--games", a.games, "--out", str(a.out)]
    os.execve(python, args, dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu))


def forecast(a):
    if a.model == "feature_gbdt_given_action" and a.games == "development" and not a.native_conditional:
        profile = json.loads(a.baselines.read_text())["conditional_development_execution"]
        if a.run.parent.resolve() == Path(profile["runs"]).resolve():
            return launch_gpu_export(a, profile["config"])
    return run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("baselines", "league", "blocks", "run", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--model", required=True, choices=list(FEATURES))
    p.add_argument("--games", required=True, help="game range of the league configuration")
    p.add_argument("--native-conditional", action="store_true",
                   help="Use the native CPU predictor for an action-conditioned development export")
    forecast(p.parse_args())
