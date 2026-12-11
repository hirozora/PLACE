import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from baselines.actors import grid_choice
from evaluation.metrics import pair_endpoint
from evaluation.player_action import two_stage
from training.io import save_npz


def test_pipeline_uses_the_whole_action_distribution(tmp_path):
    meta = dict(game=np.array([0]), period=np.array([0]), sec=np.array([3.0]), target_id=np.array([22]),
                action=np.array([0]), zone=np.array([5]), slot=np.array([1]))
    ev = SimpleNamespace(meta=meta, unique=np.array([True]))
    save_npz(tmp_path / "keys.npz", **meta)
    event = np.zeros((1, 18))
    event[0, :2] = [0.4, 0.6]
    given = np.zeros((1, 18, 24), dtype="f")
    given[:, :, 0] = 1
    given[0, :2, :2] = [[0.1, 0.9], [0.8, 0.2]]
    np.save(tmp_path / "forecast.npy", given)
    pair = two_stage(ev, tmp_path, event)
    joint, conditional = pair_endpoint(pair, np.array([0]), np.array([1]))
    np.testing.assert_allclose(np.exp(-joint), [0.36])
    np.testing.assert_allclose(np.exp(-conditional), [0.9])
    given[0, 1, 0] = np.nan
    np.save(tmp_path / "forecast.npy", given)
    with pytest.raises(ValueError, match="Invalid conditional"):
        two_stage(ev, tmp_path, event)


def test_tree_plateau_prefers_fewer_trees():
    curve = [(2.1, 800, 1.0), (2.0, 1600, 0.9), (2.0 - 1e-13, 3200, 1.1)]
    assert grid_choice(curve, 1e-12) == curve[1]
    curve[-1] = (1.99, 3200, 1.0)
    assert grid_choice(curve, 1e-12) == curve[-1]


def test_writes_replace_a_hard_linked_file_without_changing_the_other_copy():
    with tempfile.TemporaryDirectory() as tmp:
        source, link = Path(tmp) / "source.npz", Path(tmp) / "link.npz"
        np.savez(source, a=np.arange(3))
        os.link(source, link)
        save_npz(link, a=np.arange(5))
        np.testing.assert_array_equal(np.load(source)["a"], np.arange(3))
        np.testing.assert_array_equal(np.load(link)["a"], np.arange(5))
        assert os.stat(source).st_ino != os.stat(link).st_ino
