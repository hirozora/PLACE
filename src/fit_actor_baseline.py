"""Fit an actor baseline on a training scope (configs/training/).

The logits (role prior, recency and the three logit models) are fitted once and write fit.json; the gradient-boosted
models are fitted once per seed and write model.txt, fit.json and holdout_curve.json. Forecasts are written by
forecast_actor_baseline.py.
"""

import argparse
import json
from pathlib import Path

from baselines.actors import FEATURES, Sample, boosted, fit_linear
from training.blocks import scope_parts
from training.io import write_json


def run(a):
    cfg = json.loads(a.baselines.read_text())
    train = Sample(scope_parts(a.scope, a.leagues, a.data, "actor"), FEATURES[a.model])
    if a.model.startswith("feature_gbdt"):
        if a.seed not in cfg["seeds"]:
            raise ValueError(f"Seed {a.seed} is not in the configuration")
        boosted(train, cfg["boosting"], a.seed, a.model == "feature_gbdt_given_action", a.out)
    else:
        if a.seed is not None:
            raise ValueError("The logits are fitted without a seed")
        write_json(a.out / "fit.json", fit_linear(train, cfg["features"]))
    print("Fitted", a.model, a.scope.stem, a.seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("baselines", "leagues", "data", "scope", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--model", required=True, choices=list(FEATURES))
    p.add_argument("--seed", type=int)
    run(p.parse_args())
