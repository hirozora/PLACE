import json
from pathlib import Path

import pytest

from train_place import fold_games
from training.blocks import latest_cut, league_part, split_parts

LEAGUES = ["England", "France", "Germany", "Italy", "Spain"]


def league(name):
    return json.loads(Path(f"configs/leagues/{name}.json").read_text())


def test_profile_cuts_follow_the_latest_cut_rule():
    cuts = league("England")["profile_cuts"]
    assert [latest_cut(g, cuts) for g in (88, 198, 199, 265, 266, 322, 379)] == [88, 88, 199, 199, 266, 266, 266]
    with pytest.raises(ValueError):
        latest_cut(69, cuts)


def test_selection_holdout_is_the_last_fifth_in_kickoff_order():
    england = league("England")
    earlier, holdout = split_parts([league_part(england, Path("."), list(range(88, 199)), 0)], 0.2)
    assert earlier[0].games == list(range(88, 176)) and holdout[0].games == list(range(176, 199))
    parts = [league_part(league(n), Path("."), list(range(*league(n)["games"]["internal_training"])),
                         league(n)["game_offset"]) for n in LEAGUES]
    earlier, holdout = split_parts(parts, 0.2)
    first = {p.offset + g: k for p in holdout for g, k in zip(p.games, p.kickoff)}
    last = {p.offset + g: k for p in earlier for g, k in zip(p.games, p.kickoff)}
    assert len(first) == int(449 - int(449 * 0.8)) and max(last.values()) <= min(first.values())


def test_scopes_and_leagues_agree():
    total = 0
    for name in LEAGUES:
        cfg = league(name)
        manifest = json.loads(Path(cfg["manifest"]).read_text())
        assert len(manifest) == cfg["matches"] == cfg["games"]["development"][1] == cfg["games"]["sealed"][0]
        start, cut = cfg["games"]["internal_training"]
        assert cfg["profile_cuts"] == [70, 88, cut, cfg["games"]["development"][0]]
        total += cfg["games"]["development_training"][1] - cfg["games"]["development_training"][0]
    assert total == 832
    pooled = json.loads(Path("configs/training/pooled_internal.json").read_text())["parts"]
    assert sum(league(p["league"])["games"]["internal_training"][1] - 88 for p in pooled) == 449


def test_folds_partition_the_games():
    folds = json.loads(Path("configs/crossfit/England_folds.json").read_text())
    for k in range(5):
        scored = fold_games(folds, k, "scored")
        assert scored == [g for g in range(88, 323) if (g - 88) % 5 == k]
        assert sorted(scored + fold_games(folds, k, "training")) == list(range(88, 323))
