import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from baselines.actors import boosted, boosted_forecast, fit_temperature, grid_choice, softmax
from report import Report
import forecast_actor_baseline as exporter


def test_temperature_uses_log_probabilities_and_the_candidate_mask():
    score = np.array([[-2000., 2000., 9000.], [10000., 0., -10000.]])
    valid = np.array([[True, True, False], [True, True, True]])
    target = np.array([0, 2])
    assert (softmax(score / 4, valid)[np.arange(2), target] == 0).all()
    loss, t = fit_temperature(score, valid, target, [0.25, 4])
    assert loss == pytest.approx(12000 / t)
    shifted, ts = fit_temperature(score + np.array([[20.], [-10.]]), valid, target, [0.25, 4])
    np.testing.assert_allclose([shifted, ts], [loss, t])
    ordinary = score / 10000
    loss, t = fit_temperature(ordinary, valid, target, [0.25, 4])
    assert loss == pytest.approx(-np.log(softmax(ordinary / t, valid)[np.arange(2), target]).mean())
    with pytest.raises(ValueError, match="Invalid target"):
        fit_temperature(score, valid, np.array([2, 0]), [0.25, 4])
    with pytest.raises(ValueError, match="finite"):
        grid_choice([(2., 50, 1.), (np.inf, 100, 1.)], 1e-12)


def test_leaf_bound_and_fixed_grid_in_a_real_fit(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs/actor_baselines.json").read_text())["boosting"]
    reg = json.loads((root / "configs/registrations/2026-12-11_actor_gbdt.json").read_text())
    assert cfg["trees"] == reg["trees"] == [50, 100, 200, 400, 800, 1600, 3200, 6400]
    assert cfg["max_abs_leaf_contribution"] / cfg["learning_rate"] == reg["max_delta_step"] == 200
    assert cfg["ordinary_max_delta_step"] == 0
    cfg.update(trees=[1, 2, 4], max_abs_leaf_contribution=0.001, threads=1, min_data_in_leaf=2)
    rng = np.random.default_rng(82)
    x = rng.normal(size=(160, 4, 1)).astype("f")
    train = SimpleNamespace(x=x, slot=x[:, :, 0].argmax(1), valid=np.ones((160, 4), bool),
                            action=rng.integers(0, 18, size=160), game=np.repeat(np.arange(8), 20),
                            kickoff={g: float(g) for g in range(8)}, names=["signal"])
    seed, name = 20260715, "feature_gbdt_given_action"
    run = tmp_path / name / str(seed)
    boosted(train, cfg, seed, True, run)
    fit = json.loads((run / "fit.json").read_text())
    assert [n for _, n, _ in fit["grid"]] == [1, 2, 4]
    assert fit["trees"] == 4  # Even a minimum at the final checkpoint cannot extend the grid.
    assert fit["observed_max_abs_leaf"] == pytest.approx(0.001)
    r = SimpleNamespace(runs=tmp_path, seeds=[seed], summary={})
    Report.trees(r, [name], cfg)
    assert r.summary["trees"][name][str(seed)]["largest_checkpoint"] == 4
    fit["max_delta_step"] = 0
    (run / "fit.json").write_text(json.dumps(fit))
    with pytest.raises(ValueError, match="registered settings"):
        Report.trees(r, [name], cfg)
    ordinary = tmp_path / "feature_gbdt" / str(seed)
    boosted(train, dict(cfg, max_abs_leaf_contribution=10), seed, False, ordinary)
    ordinary_fit = json.loads((ordinary / "fit.json").read_text())
    assert ordinary_fit["max_delta_step"] == 0
    assert 0.001 < ordinary_fit["observed_max_abs_leaf"] < 10


def test_report_retains_ordinary_fit_only_if_registered_selection_agrees(tmp_path):
    seed, name = 20260715, "feature_gbdt"
    run = tmp_path / name / str(seed)
    run.mkdir(parents=True)
    curve = [[2.1, 50, 1.], [2., 100, 0.9], [2.02, 200, 1.]]
    fit = dict(grid=curve, trees=100, temperature=0.9, train_holdout_nll=2.,
               train_start=0, train_stop=10, chronological_start=8)
    (run / "fit.json").write_text(json.dumps(fit))
    (run / "holdout_curve.json").write_text(json.dumps(curve))
    (run / "model.txt").write_text("leaf_value=-6 5.8\n")
    cfg = dict(trees=[50, 100], max_abs_leaf_contribution=10, learning_rate=0.05)
    r = SimpleNamespace(runs=tmp_path, seeds=[seed], summary={})
    Report.trees(r, [name], cfg)
    assert r.summary["trees"][name][str(seed)]["largest_checkpoint"] == 100
    with pytest.raises(ValueError, match="disagrees with selection"):
        Report.trees(r, [name], dict(cfg, trees=[50]))


def test_conditional_export_rejects_true_probability_lost_in_float32(tmp_path):
    class Booster:
        def predict(self, data, **kwargs):
            return data[:, 0]

    val = SimpleNamespace(x=np.array([[[-150.], [0.]]]), valid=np.array([[True, True]]),
                          game=np.array([0]), action=np.array([0]), slot=np.array([0]))
    with pytest.raises(ValueError, match="observed actor"):
        boosted_forecast(Booster(), dict(trees=1, temperature=1), val, True, 1, tmp_path)
    assert not (tmp_path / "forecast.npy").exists()


def test_only_pooled_conditional_development_uses_the_gpu_profile(tmp_path, monkeypatch):
    root = tmp_path / "pooled" / "feature_gbdt_given_action"
    cfg = tmp_path / "baselines.json"
    cfg.write_text(json.dumps(dict(conditional_development_execution=dict(runs=str(root), config="profile.json"))))
    a = SimpleNamespace(model="feature_gbdt_given_action", games="development", native_conditional=False,
                        baselines=cfg, run=root/"20260715")
    monkeypatch.setattr(exporter, "launch_gpu_export", lambda a, spec: spec)
    monkeypatch.setattr(exporter, "run", lambda a: "native")
    assert exporter.forecast(a) == "profile.json"
    for fields in [dict(native_conditional=True), dict(games="sealed"), dict(model="feature_gbdt"),
                   dict(run=tmp_path/"other"/"20260715")]:
        args = SimpleNamespace(**(vars(a) | fields))
        assert exporter.forecast(args) == "native"


def test_gpu_workers_have_explicit_devices_and_separate_interpreter(tmp_path, monkeypatch):
    seed = "20260717"
    league = tmp_path / "league.json"
    league.write_text(json.dumps(dict(name="France")))
    spec = tmp_path / "profile.json"
    spec.write_text(json.dumps(dict(python=".deps/forest-gpu/bin/python", lock_dir=str(tmp_path),
                                    devices={seed:dict(France=0)})))
    a = SimpleNamespace(run=tmp_path/seed, league=league, blocks=tmp_path, games="development", out=tmp_path)
    received = []
    monkeypatch.setattr(exporter.os, "execve", lambda exe, args, env: received.append((exe,args,env)))
    exporter.launch_gpu_export(a, str(spec))
    exe, args, env = received[0]
    assert exe == args[0] == ".deps/forest-gpu/bin/python"
    assert env["CUDA_VISIBLE_DEVICES"] == "0" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert args[args.index("--device-lock")+1] == str(tmp_path/"0.lock")
