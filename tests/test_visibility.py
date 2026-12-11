import numpy as np

from blocks.visibility import partners, windows


def test_partners_are_reciprocal_nearest_duels_of_the_two_teams():
    t = np.array([1.0, 1.2, 5.0, 5.1, 5.3])
    team = np.array([7, 9, 7, 9, 9])
    sub = np.array(["Ground attacking duel", "Ground defending duel", "Air duel", "Air duel", "Air duel"])
    p = partners(t, team, sub)
    assert p.tolist() == [1, 0, 3, 2, -1]


def test_window_drops_a_cut_time_group_and_unreleased_records():
    times = np.array([0.0, 1.0, 1.0, 2.0, 3.0])
    released = np.array([0.0, 1.0, 1.0, np.inf, 3.0])
    w = windows(times, np.array([3.0]), released, size=3)
    assert w.tolist() == [[-1, -1, 4]]  # records 1 and 2 share a time cut by the edge; record 3 is not released
