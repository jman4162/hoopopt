from __future__ import annotations

import numpy as np

from hoopopt.shots.selection import shooter_concentration, top_share


def test_concentration() -> None:
    t = shooter_concentration(["a"] * 5 + ["b"] * 3 + ["c"] * 2, [1, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    assert t.names == ("a", "b", "c") and t.attempts.tolist() == [5, 3, 2]
    assert t.makes.tolist() == [1, 2, 0] and np.allclose(t.share, [0.5, 0.3, 0.2])
    assert top_share(t, 2) == 0.8


def test_ties_break_by_name_and_cumulative() -> None:
    t = shooter_concentration(["z", "b", "z", "b", "m"], [1, 1, 0, 0, 1])
    assert t.names == ("b", "z", "m")
    assert np.allclose(t.cumulative_share, [0.4, 0.8, 1.0])


def test_top_share_clamps_k_and_handles_empty() -> None:
    t = shooter_concentration(["a", "b"], [1, 0])
    assert top_share(t, 10) == 1.0
    assert top_share(t, 0) == 0.0
    e = shooter_concentration([], [])
    assert e.names == () and top_share(e, 3) == 0.0
