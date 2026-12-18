from __future__ import annotations

import numpy as np
import pytest

from hoopopt.shots.selection import latest_season_labels, shooter_concentration, top_share


def test_concentration() -> None:
    t = shooter_concentration(["a"] * 5 + ["b"] * 3 + ["c"] * 2, [1, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    assert t.ids == ("a", "b", "c") and t.names == ("a", "b", "c")
    assert t.attempts.tolist() == [5, 3, 2]
    assert t.makes.tolist() == [1, 2, 0] and np.allclose(t.share, [0.5, 0.3, 0.2])
    assert top_share(t, 2) == 0.8


def test_ties_break_by_name_and_cumulative() -> None:
    t = shooter_concentration(["z", "b", "z", "b", "m"], [1, 1, 0, 0, 1])
    assert t.names == ("b", "z", "m")
    assert np.allclose(t.cumulative_share, [0.4, 0.8, 1.0])


def test_ties_break_by_label_then_id() -> None:
    # IDs sort i1 < i2 < i3, but the labels sort the other way for i1 and i2.
    t = shooter_concentration(
        ["i1", "i2", "i3", "i3"], [0, 0, 1, 1], labels={"i1": "Zed", "i2": "Amy", "i3": "Bo"}
    )
    assert t.ids == ("i3", "i2", "i1") and t.names == ("Bo", "Amy", "Zed")


def test_top_share_clamps_k_and_handles_empty() -> None:
    t = shooter_concentration(["a", "b"], [1, 0])
    assert top_share(t, 10) == 1.0
    assert top_share(t, 0) == 0.0
    e = shooter_concentration([], [])
    assert e.ids == () and e.names == () and top_share(e, 3) == 0.0


def test_one_id_with_two_names_is_one_row() -> None:
    # Shooter nba:7 is spelled two ways across seasons; grouping on the ID keeps one row
    # and the label comes from the latest season.
    ids = ["nba:7", "nba:7", "nba:7", "nba:9", "nba:9"]
    names = ["Luka Doncic", "Luka Doncic", "Luka Dončić", "Player B", "Player B"]
    seasons = ["2022-23", "2022-23", "2024-25", "2023-24", "2023-24"]
    labels = latest_season_labels(ids, names, seasons)
    assert labels == {"nba:7": "Luka Dončić", "nba:9": "Player B"}
    t = shooter_concentration(ids, [1, 0, 1, 0, 0], labels=labels)
    assert t.ids == ("nba:7", "nba:9") and t.names == ("Luka Dončić", "Player B")
    assert t.attempts.tolist() == [3, 2] and t.makes.tolist() == [2, 0]
    by_name = shooter_concentration(names, [1, 0, 1, 0, 0])
    assert len(by_name.ids) == 3  # the bug this guards against: one player as two rows


def test_unlabeled_id_shows_the_id() -> None:
    t = shooter_concentration(["nba:1", "nba:2", "nba:2"], [0, 1, 1], labels={"nba:2": "B"})
    assert t.names == ("B", "nba:1")


def test_latest_season_labels_validates_shapes() -> None:
    assert latest_season_labels([], [], []) == {}
    with pytest.raises(ValueError):
        latest_season_labels(["a"], ["x", "y"], ["2020-21"])
    with pytest.raises(ValueError):
        shooter_concentration(["a", "b"], [1])
