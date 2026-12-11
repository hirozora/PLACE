import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import sealed_inputs as sealed


def test_input_audit_and_one_time_marker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    league = "England"
    config_dir = tmp_path / "configs/leagues"
    config_dir.mkdir(parents=True)
    (config_dir / "England_season.json").write_text(json.dumps({"games":{"sealed":[323,324]}, "prefix_suffix_games":[323]}))
    blocks = tmp_path / "data/blocks/England_sealed"
    for kind in ("queries", "native", "actor"):
        (blocks / kind).mkdir(parents=True)
        (blocks / kind / "323.npz").write_bytes(b"sample")
    (blocks / "checks").mkdir()
    audit = blocks / "checks/audit.json"
    info = {"games":1, "totals":{"exposures":0}, "prefix_and_suffix_checks":4}
    audit.write_text(json.dumps(info))
    coverage = blocks / "checks/coverage.csv"
    coverage.write_text("game,period,exposures\n323,0,0\n323,1,0\n")
    pq.write_table(pa.table({"event_name":["Pass"],"sub_event_name":["Simple pass"]}), blocks / "events.parquet")
    assert sealed.audit(league)["prefix_suffix_passed"] == 4
    monkeypatch.setattr(sealed, "LEAGUES", (league,))
    out, runs = tmp_path / "sealed", tmp_path / "runs"
    coverage.write_text("game,period,exposures\n323,0,1\n323,1,0\n")
    with pytest.raises(ValueError, match="exposed"):
        sealed.start_once(out, runs)
    coverage.write_text("game,period,exposures\n323,0,0\n323,1,0\n")
    audit.write_text(json.dumps(dict(info, prefix_and_suffix_checks=2)))
    with pytest.raises(ValueError, match="prefix/suffix"):
        sealed.start_once(out, runs)
    audit.write_text(json.dumps(info))
    pq.write_table(pa.table({"event_name":["Pass"],"sub_event_name":["unregistered"]}), blocks / "events.parquet")
    with pytest.raises(ValueError, match="unregistered"):
        sealed.start_once(out, runs)
    assert not out.exists()
    pq.write_table(pa.table({"event_name":["Pass"],"sub_event_name":["Simple pass"]}), blocks / "events.parquet")
    sealed.start_once(out, runs)
    first = (out / "SCORING_STARTED").read_bytes()
    with pytest.raises(FileExistsError):
        sealed.start_once(out, runs)
    assert (out / "SCORING_STARTED").read_bytes() == first
