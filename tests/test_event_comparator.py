import numpy as np
import pytest

from select_event_comparator import selection_scores
from training.io import save_npz


def test_comparator_selection_averages_loss_over_three_aligned_forecasts(tmp_path):
    keys = dict(game=np.array([4, 4, 5]), period=np.array([0, 0, 1]), sec=np.array([1., 2., 1.]),
                target_id=np.array([21, 22, 23]), slot=np.array([0, 13, 3]), zone=np.array([0, -1, 5]),
                action=np.array([7, 2, 3]))
    seeds = (11, 12, 13)
    for family in ("seq2event", "nmstpp", "lem"):
        for suffix in ("", "_tuned", "_player"):
            for i, seed in enumerate(seeds):
                p = 0.4 + 0.1 * i if family + suffix == "lem_player" else 0.25
                probs = np.full((3, 18), (1-p)/17)
                probs[np.arange(3), keys["action"]] = p
                path = tmp_path / (family+suffix+"_pooled") / str(seed) / "forecast.npz"
                save_npz(path, **keys, logp=np.log(probs))
    scores = selection_scores(tmp_path, seeds, (4, 6)).set_index("model")
    assert len(scores) == 9 and (scores.matches == 2).all() and (scores.queries == 3).all()
    assert scores.action_nll.idxmin() == "lem_player"
    assert scores.loc["lem_player", "action_nll"] == pytest.approx(-np.log([.4, .5, .6]).mean())
    save_npz(path, **(keys | {"target_id": keys["target_id"][::-1]}), logp=np.log(probs))
    with pytest.raises(AssertionError, match="target_id"):
        selection_scores(tmp_path, seeds, (4, 6))
