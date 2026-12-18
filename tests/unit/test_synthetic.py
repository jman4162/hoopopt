import numpy as np

from hoopopt import NBA_COURT
from hoopopt.data.synthetic import synthetic_shots, true_make_probability
from hoopopt.geometry import in_bounds
from hoopopt.rulesets.nba import nba_2025_26


def test_deterministic_and_in_bounds() -> None:
    a, b = synthetic_shots(seed=7), synthetic_shots(seed=7)
    assert np.array_equal(a.x_ft, b.x_ft) and np.array_equal(a.made, b.made)
    assert in_bounds(NBA_COURT, a.x_ft, a.y_ft).all() and len(a) == 200 * 170


def test_different_seeds_differ() -> None:
    a, b = synthetic_shots(seed=1, n_games=5), synthetic_shots(seed=2, n_games=5)
    assert not np.array_equal(a.x_ft, b.x_ft)


def test_recovers_true_rate_near_the_arc() -> None:
    s = synthetic_shots(n_games=600, seed=1)
    m = (s.distance_ft >= 23) & (s.distance_ft < 25)
    p, n = s.made[m].mean(), m.sum()
    truth = true_make_probability(s.distance_ft[m]).mean()
    assert abs(p - truth) < 3 * np.sqrt(truth * (1 - truth) / n)


def test_selection_inflates_raw_deep_rate() -> None:
    s = synthetic_shots(n_games=600, seed=2, skill_sd=0.4, deep_selection=3.0)
    deep = s.distance_ft > 30
    assert s.made[deep].mean() - true_make_probability(s.distance_ft[deep]).mean() > 0.03


def test_field_shapes_and_labels() -> None:
    s = synthetic_shots(n_games=10, shots_per_game=20, n_shooters=5, seed=3)
    assert len(s) == 200
    assert s.game.max() == 9 and s.shooter.max() < 5
    assert set(s.season.tolist()) == {"synthetic"}
    assert s.shooter_name[s.shooter == 0][0] == "S000"
    assert s.shooter_id[s.shooter == 0][0] == "synthetic:shooter0000"
    assert s.game_id[0] == "synthetic:game00000" and s.game_id[-1] == "synthetic:game00009"
    assert len(set(s.shooter_id.tolist())) == len(set(s.shooter.tolist()))
    assert s.made.dtype == np.bool_ and s.period_end.dtype == np.bool_


def test_true_make_probability_is_logistic() -> None:
    p = true_make_probability([0.0, 17.5])
    assert np.allclose(p, 1 / (1 + np.exp(-np.array([1.4, 0.0]))))


def test_synthetic_is_three_matches_the_control_rules() -> None:
    s = synthetic_shots(n_games=20, seed=3)
    np.testing.assert_array_equal(s.is_three, nba_2025_26().points_for(s.x_ft, s.y_ft) == 3)
