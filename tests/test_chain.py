import numpy as np
import pandas as pd

from toy import block, events, pitch


def test_ties_censoring_and_other_slot():
    d = block()
    assert d["sec"].tolist() == [1, 2, 3.5, 4, 5, 2, 3]
    assert d["action"].tolist() == [-1, 6, 7, 1, -1, 4, -1]
    assert d["observed"][0]
    assert not d["unique_team"][1] and d["reference"][1] == 7 and d["member"][1].sum() == 2
    assert not d["observed"][4] and d["wait"][4] == 2695
    assert d["slot"][3] == 23
    assert d["context"][1, 3] == 0


def test_anchor_passes_do_not_reveal_their_direction():
    d = block()
    for i in (0, 1, 5):
        assert (d["strict"][i][d["age"][i] == 0] == 0).all()
        assert (d["mem_action"][i][(d["mem_event"][i] >= 0) & (d["mem_age"][i] == 0)] == 18).any()
    assert 1 in d["strict"][1]
    assert 3 not in d["window"][2]  # the defending duel waits for its partner
    assert 3 in d["window"][3]
    assert d["mem_earlier"][5].any()


def test_substitution_and_card():
    p = pitch()
    p.loc[p.player_id == 23, ["card_period", "card_sec"]] = [0, 4.0]
    p.loc[len(p)] = dict(team_id=7, player_id=17, match_id=123, start=1, card_period=-1, card_sec=np.nan)
    s = pd.DataFrame([dict(team_id=7, player_in=17, player_out=16, minute=1)])
    e = events()
    e.loc[e.sec.eq(4), "player_id"] = 17
    d = block(e, p, s)
    assert 16 in d["roster"][2] and 17 in d["roster"][3] and 16 not in d["roster"][3]
    assert 23 not in d["roster"][3]


def test_order_within_a_time_does_not_matter():
    shuffled = events().sort_values(["period", "sec", "event_id"], ascending=[True, True, False])
    e = shuffled.sort_values(["period", "sec", "event_id"]).reset_index(drop=True)
    for k in ("member", "context", "reference", "mem_action", "strict", "rank", "roster"):
        np.testing.assert_array_equal(block()[k], block(e)[k])
