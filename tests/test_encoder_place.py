import json
from pathlib import Path

import numpy as np
import pytest
import torch

from encoder_place import input_block
from models.encoder_place import EncoderPlace
from models.place import Place
from test_models import ToyBlock, place
from toy import block
from train_place import audit
from training.blocks import Part


@pytest.mark.parametrize("family", ["seq2event", "nmstpp", "lem"])
def test_native_encoder_with_unmodified_place_decoder(family):
    cfg = json.loads(Path("configs/place.json").read_text())
    enc = json.loads(Path("configs/baseline_encoders/england.json").read_text())["encoders"]
    task = json.loads(Path("configs/task.json").read_text())
    data = block()
    data["zone"][2] = -1
    n = len(data["sec"])
    rng = np.random.default_rng(20)
    for prefix, dim, q in [("seq", 10, 2), ("nm", 6, 5)]:
        data[prefix + "_cat"] = np.ones((n, 40), dtype=int)
        data[prefix + "_valid"] = np.ones((n, 40), dtype=bool)
        data[prefix + "_cont"] = rng.normal(size=(n, 40, dim)).astype("f")
        data[prefix + "_query"] = rng.normal(size=(n, q)).astype("f")
    data["nm_area"] = np.zeros((n, 40), int)
    data["history"] = rng.normal(size=(n, 32, 6)).astype("f")
    data["state"] = rng.normal(size=(n, 17)).astype("f")
    base = place({}, seed=9).eval()
    torch.manual_seed(9)
    model = EncoderPlace(family, enc, 3, task["time_bins"]["bounds_seconds"], cfg).eval()
    b = ToyBlock(data)
    batch = b.batch(np.arange(n), "cpu")
    del batch["profile"]
    assert EncoderPlace.decode is Place.decode and EncoderPlace.loss is Place.loss
    with torch.no_grad():
        torch.testing.assert_close(model.state(batch)[1], base.state(batch)[1])
        assert model.state(batch)[0].shape == model.state(batch)[2].shape == (n, cfg["width"])
    assert audit(model, b, "cpu")["known_unknown_tied_censored"]
    model.train()
    model.loss(batch).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.native.parameters())
    assert model.cell_out.weight.grad.norm() > 0 and model.rate_head.weight.grad.norm() > 0


def test_native_queries_must_match_and_profiles_are_never_loaded(tmp_path):
    from blocks.inputs import META
    from models.encoder_place import CANDIDATES

    data = block()
    n = len(data["sec"])
    q = tmp_path / "queries"
    nat = tmp_path / "native"
    q.mkdir()
    nat.mkdir()
    np.savez(q / "000.npz", **{k: data[k] for k in {*META, *CANDIDATES}})
    ids = np.unique(data["roster"])
    np.savez(tmp_path / "bank0.npz", ids=ids, group=np.zeros(len(ids), int))
    inputs = {k: data[k].copy() for k in META}
    inputs.update(state=np.zeros((n, 17), "f"), history=np.zeros((n, 32, 6), "f"))
    np.savez(nat / "000.npz", **inputs)
    pp = [[Part(p, [0], 0, 0, [0.0])] for p in (q, nat)]
    b = input_block(*pp, "lem")
    assert "profile" not in b.batch([0], "cpu")
    inputs["target_id"][0] += 1
    np.savez(nat / "000.npz", **inputs)
    with pytest.raises(AssertionError):
        input_block(*pp, "lem")
