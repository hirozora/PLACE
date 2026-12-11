import json
from pathlib import Path

import numpy as np
import pytest

from evaluation.metrics import KEYS
from paper_league_table import CONTRASTS, JOINT, LEAGUES, NEXT_EVENT, render_table, table
from report import LINEAR, LeagueReport
from report_paper_development import ACTORS, REPORT_NAMES, make_report
from training.io import save_npz


def test_combined_table_uses_the_correct_models_split_and_families(tmp_path):
    seeds = [20260715, 20260716, 20260717]
    for league in LEAGUES:
        folder = tmp_path / league
        folder.mkdir()
        summary = dict(
            league=league,
            split="development",
            scope="pooled",
            event="lem_player",
            place="place",
            resamples=10000,
            seeds=seeds,
            comparisons=[],
            models={"place": {}},
        )
        for _, metric, other, k in CONTRASTS:
            summary["comparisons"].append(
                dict(
                    metric=metric,
                    comparator=other,
                    model="place",
                    family=k,
                    point=0.1,
                    ci=[0.04, 0.14],
                    queries=100,
                    games=8,
                )
            )
            summary["models"]["place"][metric] = 2.0
            summary["models"].setdefault(other, {})[metric] = 2.1
        (folder / "summary.json").write_text(json.dumps(summary))
    frame, md = table(tmp_path, "development")
    assert len(frame) == 40 and all(len(g) == 8 for _, g in frame.groupby("league"))
    assert set(frame.study) == {NEXT_EVENT, JOINT}
    assert "100,000" not in md and "action-conditioned actor model" in md
    assert "forecast_comparisons.csv" in md and "Pending" not in md
    pending = frame.copy()
    pending.loc[pending.comparator == "two_stage", ["comparator_nll", "gain", "lower", "upper"]] = np.nan
    partial = render_table(pending, "development")
    assert "Pending" not in partial and partial.count("|  |  |  |  |  |") == 2
    assert not partial.split("## Conclusions")[1].strip()
    bad = tmp_path / "England" / "summary.json"
    s = json.loads(bad.read_text())
    s["place"] = "place_group_only"
    bad.write_text(json.dumps(s))
    with pytest.raises(ValueError):
        table(tmp_path, "development")


def test_native_comparisons_and_complete_baseline_table(tmp_path):
    root = tmp_path / "pooled"
    blocks = tmp_path / "data"
    seeds = [1, 2, 3]
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/reports/leagues_development.json").read_text())
    fams = cfg["event_encoders"]
    assert fams == ["seq2event", "nmstpp", "lem"]
    n = 8
    game = np.repeat([0, 1], 4)
    slot = np.array([0, 12, 11, -1] * 2)
    action = np.array([7, 3, 4, -1] * 2)
    zone = np.array([0, 1, -1, -1] * 2)
    meta = dict(
        game=game,
        slot=slot,
        action=action,
        zone=zone,
        period=np.zeros(n, int),
        sec=np.tile([1.0, 2.0, 3.0, 4.0], 2),
        target_id=np.arange(101, 101 + n),
        observed=action >= 0,
        wait=np.ones(n),
    )
    keys = {k: v[action >= 0] for k, v in meta.items() if k in (*KEYS, "slot", "action", "zone")}
    for g in range(2):
        save_npz(blocks / "queries" / f"{g:03}.npz", roster=np.tile(np.arange(10, 34), (4, 1)))
    prob = np.ones((n, 24, 18)) / 432
    native = np.log(np.ones(((action >= 0).sum(), 18)) / 18)
    for seed in seeds:
        for name in ["place", *[f + "_place" for f in fams]]:
            save_npz(
                root / name / str(seed) / "England_development" / "forecast.npz",
                **meta,
                pair=prob,
                action_prob=prob.sum(1),
                actor_zone_action_prob=np.full(n, 1 / (432 * 9)),
                clock_nll=np.ones(n),
            )
        for f in fams:
            for name in [f, f + "_tuned", f + "_player"]:
                save_npz(root / name / str(seed) / "England_development" / "forecast.npz", **keys, logp=native)
        for name in ACTORS:
            path = root / name if name in LINEAR else root / name / str(seed)
            save_npz(path / "England_development" / "forecast.npz", **keys, pi=np.full((len(native), 24), 1 / 24))
    cfg.update(seeds=seeds, resamples=37, title="synthetic table")
    league = dict(name="England", games=dict(development=[0, 2]))
    for k in ["baseline_inventory", "encoder_transfer"]:
        s, md = make_report(LeagueReport(cfg, league, root, blocks, "place", "lem_player"), k)
        assert s["study"] == REPORT_NAMES[k]
        assert md.splitlines()[0] == f"# {s['title']}" == f"# {REPORT_NAMES[k]} · England"
        if k == "baseline_inventory":
            assert len(s["descriptive"]["actor"]) == 7 and len(s["descriptive"]["action"]) == 10
        else:
            assert len(s["comparisons"]) == 6 and all(
                q["family"] == 6 and q["metric"] == "action" for q in s["comparisons"]
            )
            assert "Encoder minus full PLACE" in md
            assert all(set(s["descriptive_hybrid_minus_place"][f]) == {"actor", "action", "joint"} for f in fams)
