import math
import warnings
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from hoopopt.data.synthetic import synthetic_shots, true_make_probability
from hoopopt.rulesets.nba import nba_2025_26
from hoopopt.shots.adjusted import (
    ARC_FT,
    CORNER_BREAK_Y_FT,
    DEFAULT_KNOTS_FT,
    SD_GRID,
    SD_SLOPE_GRID,
    SLOPE_CENTER_FT,
    AdjustedDesign,
    CvResult,
    choose_sd,
    choose_sd_slope,
    corner_three,
    game_folds,
    natural_spline_basis,
    reference_intercept,
    weighted_quantile,
)


@dataclass(frozen=True)
class Shots:
    distance_ft: NDArray[np.float64]
    corner: NDArray[np.bool_]
    player: NDArray[np.int64]
    made: NDArray[np.bool_]

    def design(self, n_players: int = 12) -> AdjustedDesign:
        return AdjustedDesign(self.distance_ft, self.corner, self.player, n_players=n_players)


def _shots(n: int = 600, n_players: int = 12, seed: int = 5) -> Shots:
    """Threes from 22 to 34 ft with a skill offset per player, about 20% from the corner."""
    rng = np.random.default_rng(seed)
    corner = rng.random(n) < 0.2
    distance = np.where(corner, rng.uniform(22.0, 24.0, n), rng.uniform(ARC_FT, 34.0, n))
    player = rng.integers(0, n_players, n)
    skill = rng.normal(0.0, 0.3, n_players)
    eta = -0.4 - 0.08 * (distance - 25.0) + 0.2 * corner + skill[player]
    made = rng.random(n) < 1.0 / (1.0 + np.exp(-eta))
    return Shots(distance, corner, player, made)


def _second_difference(x: NDArray[np.float64], h: float) -> NDArray[np.float64]:
    """Second derivative of each basis column at ``x``; exact for a cubic."""
    f = [natural_spline_basis(x + k * h, DEFAULT_KNOTS_FT) for k in (-1, 0, 1)]
    return np.asarray((f[0] - 2.0 * f[1] + f[2]) / h**2)


def test_constants() -> None:
    assert DEFAULT_KNOTS_FT == (23.75, 25.5, 27.5, 30.0, 34.0)
    assert (ARC_FT, SLOPE_CENTER_FT) == (23.75, 27.0)
    assert pytest.approx(8.9477, abs=1e-4) == CORNER_BREAK_Y_FT


def test_corner_break_matches_the_control_rules() -> None:
    assert nba_2025_26().three_point.corner_y_ft == CORNER_BREAK_Y_FT


def test_corner_three_includes_the_break_point() -> None:
    y = [-4.0, CORNER_BREAK_Y_FT, np.nextafter(CORNER_BREAK_Y_FT, 10.0), 20.0]
    assert corner_three(y).tolist() == [True, True, False, False]


def test_spline_shape_and_bad_knots() -> None:
    assert natural_spline_basis([24.0, 26.0, 40.0], DEFAULT_KNOTS_FT).shape == (3, 4)
    for knots in ((25.0,), (25.0, 25.0, 30.0), (30.0, 25.0), (25.0, math.nan)):
        with pytest.raises(ValueError, match="knots"):
            natural_spline_basis([25.0], knots)


def test_spline_is_linear_outside_the_end_knots() -> None:
    outside = np.array([10.0, 20.0, 23.0, 34.75, 40.0, 60.0])
    np.testing.assert_allclose(_second_difference(outside, 0.5), 0.0, atol=1e-10)
    inside = np.array([26.0, 29.0, 32.0])
    assert (np.abs(_second_difference(inside, 0.5)).max(axis=0)[1:] > 1e-3).all()


def test_spline_second_derivative_is_continuous_at_interior_knots() -> None:
    h = 0.05
    for knot in DEFAULT_KNOTS_FT[1:-1]:
        # The second derivative is linear on each side, so extrapolate it to the knot.
        near, far = np.array([knot - h, knot + h]), np.array([knot - 2 * h, knot + 2 * h])
        left, right = 2.0 * _second_difference(near, h) - _second_difference(far, h)
        np.testing.assert_allclose(left, right, atol=1e-9)


def test_spline_spans_the_natural_interpolant() -> None:
    knots = np.array(DEFAULT_KNOTS_FT)
    values = np.array([0.3, -0.5, 0.1, 0.8, -0.2])
    at_knots = np.column_stack([np.ones(5), natural_spline_basis(knots, knots)])
    coef = np.linalg.solve(at_knots, values)
    x = np.linspace(knots[0], knots[-1], 201)
    got = coef[0] + natural_spline_basis(x, knots) @ coef[1:]
    np.testing.assert_allclose(got, CubicSpline(knots, values, bc_type="natural")(x), atol=1e-10)


@pytest.mark.parametrize("sd_slope", [0.0, 0.03])
def test_fit_matches_a_general_optimizer(sd_slope: float) -> None:
    n_players, sd = 12, 0.3
    s = _shots(n_players=n_players)
    w = np.random.default_rng(8).integers(0, 3, len(s.made)).astype(np.float64)
    d = np.maximum(s.distance_ft, 23.75)
    x = np.column_stack([np.ones_like(d), natural_spline_basis(d, DEFAULT_KNOTS_FT), s.corner])
    n_beta = x.shape[1]
    # One dense design, players included, so the reference shares no solver code with the fit.
    one_hot = (s.player[:, None] == np.arange(n_players)).astype(np.float64)
    blocks = [x, one_hot]
    precision = [np.zeros(n_beta), np.full(n_players, 1.0 / sd**2)]
    if sd_slope > 0:
        blocks.append(one_hot * (d - 27.0)[:, None])
        precision.append(np.full(n_players, 1.0 / sd_slope**2))
    full, prec = np.hstack(blocks), np.concatenate(precision)

    def objective(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        eta = full @ theta
        value = np.sum(w * (np.logaddexp(0.0, eta) - s.made * eta)) + 0.5 * np.sum(prec * theta**2)
        residual = w * (1.0 / (1.0 + np.exp(-eta)) - s.made)
        return float(value), full.T @ residual + prec * theta

    ref: Any = minimize(
        objective,
        np.zeros(full.shape[1]),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 5000},
    )
    assert np.abs(ref.jac).max() < 1e-5
    fit = s.design(n_players).fit(s.made, sd=sd, sd_slope=sd_slope, weight=w)
    np.testing.assert_allclose(fit.beta, ref.x[:n_beta], atol=1e-4)
    np.testing.assert_allclose(fit.player_intercept, ref.x[n_beta : n_beta + n_players], atol=1e-4)
    if sd_slope > 0:
        np.testing.assert_allclose(fit.player_slope, ref.x[n_beta + n_players :], atol=1e-4)
        assert np.abs(fit.player_slope).max() > 1e-3
    else:
        np.testing.assert_array_equal(fit.player_slope, np.zeros(n_players))


@pytest.mark.parametrize("sd_slope", [0.0, 0.03])
def test_integer_weights_equal_repeated_rows(sd_slope: float) -> None:
    s = _shots()
    w = np.random.default_rng(9).integers(0, 4, len(s.made))
    i = np.repeat(np.arange(len(w)), w)
    repeated = Shots(s.distance_ft[i], s.corner[i], s.player[i], s.made[i])
    a = s.design().fit(s.made, sd=0.2, sd_slope=sd_slope, weight=w)
    b = repeated.design().fit(repeated.made, sd=0.2, sd_slope=sd_slope)
    np.testing.assert_allclose(a.beta, b.beta, atol=1e-8)
    np.testing.assert_allclose(a.player_intercept, b.player_intercept, atol=1e-8)
    np.testing.assert_allclose(a.player_slope, b.player_slope, atol=1e-8)


def test_all_makes_player_has_a_finite_intercept() -> None:
    s = _shots()
    made = s.made.copy()
    made[s.player == 3] = True
    made[s.player == 4] = False
    sd = 0.5
    fit = s.design().fit(made, sd=sd)
    p = fit.predict(s.distance_ft, s.corner, s.player)
    assert np.isfinite(fit.player_intercept).all()
    assert fit.player_intercept[3] > 0.5 and fit.player_intercept[4] < -0.5
    # At the optimum the penalty balances the player's residuals: u / sd^2 = sum(y - p).
    for k in (3, 4):
        rows = s.player == k
        want = sd**2 * float(np.sum(made[rows] - p[rows]))
        assert fit.player_intercept[k] == pytest.approx(want, abs=1e-8)


@pytest.mark.parametrize("sd_slope", [0.0, 0.03])
def test_zero_weight_player_gets_zero_intercept_without_warnings(sd_slope: float) -> None:
    s = _shots()
    absent = 12  # a code with no rows at all
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        design = s.design(n_players=13)
        # At this sd a warm start leaves a residue near 1e-17 unless it is cleared.
        full = design.fit(s.made, sd=0.15, sd_slope=sd_slope)
        for k in range(12):
            w = np.where(s.player == k, 0.0, 1.0)
            cold = design.fit(s.made, sd=0.15, sd_slope=sd_slope, weight=w)
            warm = design.fit(s.made, sd=0.15, sd_slope=sd_slope, weight=w, start=full)
            assert full.player_intercept[k] != 0.0
            for fit in (cold, warm):
                assert fit.player_intercept[k] == 0.0 and fit.player_slope[k] == 0.0
                assert fit.player_intercept[absent] == 0.0 and fit.player_slope[absent] == 0.0
                assert np.isfinite(fit.beta).all() and np.isfinite(fit.player_intercept).all()


def test_adjusted_curve_beats_raw_rate_under_selection() -> None:
    s = synthetic_shots(n_games=3000, n_shooters=300, skill_sd=0.3, deep_selection=4.0, seed=11)
    use = s.is_three & (s.distance_ft < 34.0)
    d, made = s.distance_ft[use], s.made[use]
    design = AdjustedDesign(d, corner_three(s.y_ft[use]), s.shooter[use], n_players=300)
    fit = design.fit(made, sd=0.3)
    band = (d >= 30.0) & (d < 33.0)
    truth = true_make_probability(d[band]).mean()
    raw_gap = made[band].mean() - truth
    adjusted = fit.make_rate(d[band], intercept=fit.player_intercept.mean())
    adjusted_gap = adjusted.mean() - truth
    assert raw_gap > 0.03 and abs(adjusted_gap) < 0.02


def test_unseen_player_uses_zero_intercept() -> None:
    s = _shots()
    fit = s.design().fit(s.made, sd=0.3, sd_slope=0.03)
    d, corner = np.array([23.0, 26.0, 31.0]), np.array([True, False, False])
    np.testing.assert_array_equal(
        fit.predict(d, corner, np.full(3, -1)), fit.make_rate(d, corner=corner)
    )
    got = fit.predict(d, corner, np.array([2, -1, 5]))
    for i, k in ((0, 2), (2, 5)):
        want = fit.make_rate(
            d[i], intercept=fit.player_intercept[k], slope=fit.player_slope[k], corner=corner[i]
        )
        assert got[i] == pytest.approx(float(want), abs=1e-12)
    for code in (-2, 12):
        with pytest.raises(ValueError, match="player"):
            fit.predict([25.0], [False], [code])
    with pytest.raises(ValueError, match="equal length"):
        fit.predict([25.0, 26.0], [False], [0])


def test_make_rate_clamps_short_distances_and_broadcasts() -> None:
    s = _shots()
    fit = s.design().fit(s.made, sd=0.3)
    assert float(fit.make_rate(22.0, slope=0.1)) == float(fit.make_rate(23.75, slope=0.1))
    radii = np.linspace(25.0, 33.0, 7)
    rates = fit.make_rate(radii, intercept=np.array([[0.0], [0.4]]))
    assert rates.shape == (2, 7) and (rates[1] > rates[0]).all()
    # The slope is in log-odds per ft about 27 ft, so it has no effect there.
    assert float(fit.make_rate(27.0, slope=0.1)) == float(fit.make_rate(27.0))
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="distance_ft"):
            fit.make_rate([25.0, bad])


def test_warm_start_reaches_the_same_fit() -> None:
    s = _shots()
    design = s.design()
    cold = design.fit(s.made, sd=0.3)
    warm = design.fit(s.made, sd=0.3, start=cold)
    assert warm.n_iter < cold.n_iter
    # So far from the optimum that a full Newton step overshoots and has to be halved.
    far = replace(cold, beta=cold.beta + np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    for fit in (warm, design.fit(s.made, sd=0.3, start=far)):
        np.testing.assert_allclose(fit.beta, cold.beta, atol=1e-8)
        np.testing.assert_allclose(fit.player_intercept, cold.player_intercept, atol=1e-8)


def test_newton_steps_use_the_exact_hessian() -> None:
    # A wrong player block still reaches the optimum, in more steps (7 with slopes instead of 5).
    s = _shots()
    assert s.design().fit(s.made, sd=0.3).n_iter <= 5
    assert s.design().fit(s.made, sd=0.3, sd_slope=0.05).n_iter <= 5


def test_raises_when_the_fit_does_not_converge() -> None:
    s = _shots()
    with pytest.raises(RuntimeError, match="converge"):
        s.design().fit(s.made, sd=0.3, max_iter=1)
    with pytest.raises(RuntimeError, match="converge"):  # no finite optimum: every shot went in
        s.design().fit(np.ones(len(s.made), dtype=bool), sd=0.3)


def test_rejects_shots_that_leave_a_term_undetermined() -> None:
    s = _shots()
    no_corner = AdjustedDesign(s.distance_ft, np.zeros(600, dtype=bool), s.player, n_players=12)
    with pytest.raises(ValueError, match="determine"):
        no_corner.fit(s.made, sd=0.3)
    with pytest.raises(ValueError, match="determine"):
        s.design().fit(s.made, sd=0.3, weight=np.where(s.corner, 1.0, 0.0))
    with pytest.raises(ValueError, match="determine"):
        s.design().fit(s.made, sd=0.3, weight=np.zeros(600))


def test_rejects_bad_input() -> None:
    s = _shots()
    d, corner, player = s.distance_ft, s.corner, s.player
    with pytest.raises(ValueError, match="equal length"):
        AdjustedDesign(d[:-1], corner, player, n_players=12)
    with pytest.raises(ValueError, match="equal length"):
        AdjustedDesign(d, corner[:-1], player, n_players=12)
    with pytest.raises(ValueError, match="empty"):
        AdjustedDesign([], [], np.array([], dtype=np.int64), n_players=12)
    with pytest.raises(ValueError, match="distance_ft"):
        AdjustedDesign(np.where(corner, np.nan, d), corner, player, n_players=12)
    for codes in (player - 1, player + 1, player.astype(np.float64)):
        with pytest.raises(ValueError, match="player"):
            AdjustedDesign(d, corner, codes, n_players=12)

    design = s.design()
    for sd in (0.0, -0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="sd must"):
            design.fit(s.made, sd=sd)
    for sd_slope in (-0.01, math.nan, math.inf):
        with pytest.raises(ValueError, match="sd_slope must"):
            design.fit(s.made, sd=0.3, sd_slope=sd_slope)
    with pytest.raises(ValueError, match="made"):
        design.fit(s.made[:-1], sd=0.3)
    with pytest.raises(ValueError, match="made"):
        design.fit(np.where(s.made, 2, 0), sd=0.3)
    with pytest.raises(ValueError, match="weight"):
        design.fit(s.made, sd=0.3, weight=np.ones(599))
    for bad in (-1.0, math.nan, math.inf):
        w = np.ones(600)
        w[0] = bad
        with pytest.raises(ValueError, match="weight"):
            design.fit(s.made, sd=0.3, weight=w)
    other = s.design(n_players=13).fit(s.made, sd=0.3)
    with pytest.raises(ValueError, match="start"):
        design.fit(s.made, sd=0.3, start=other)


def _cv_data(skill_sd: float, n_games: int = 1500, n_shooters: int = 150, seed: int = 3) -> Any:
    s = synthetic_shots(
        n_games=n_games, shots_per_game=40, n_shooters=n_shooters, skill_sd=skill_sd, seed=seed
    )
    use = s.is_three & (s.distance_ft < 34.0)
    return (
        s.distance_ft[use],
        corner_three(s.y_ft[use]),
        s.made[use],
        s.shooter[use],
        s.game[use],
    )


def test_grids() -> None:
    assert SD_GRID == (0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
    assert SD_SLOPE_GRID == (0.0, 0.01, 0.02, 0.03, 0.05)


def test_weighted_quantile_hand_cases() -> None:
    assert weighted_quantile([3.0, 1.0, 2.0], [1, 1, 2], 0.5) == 2.0
    assert weighted_quantile([1.0, 2.0], [1, 1], 0.5) == 1.0  # the share reaches one half at 1.0
    assert weighted_quantile([1.0, 9.0], [1, 0], 0.9) == 1.0
    assert weighted_quantile([5.0, 1.0, 9.0], [1, 1, 1], 1.0) == 9.0
    assert weighted_quantile([4.0], [2.5], 0.01) == 4.0
    assert weighted_quantile([0.0, 9.0, 3.0], [0, 1, 1], 0.1) == 3.0  # zero weight is never chosen


def test_weighted_quantile_counts_a_rounding_tie_as_reached() -> None:
    # Cumulative sums of 0.1 are 0.1, 0.2, 0.30000000000000004: still the third value at q = 0.3.
    assert weighted_quantile(np.arange(10.0), np.full(10, 0.1), 0.3) == 2.0
    assert weighted_quantile(np.arange(10.0), np.full(10, 0.1), 0.7) == 6.0
    assert weighted_quantile(np.arange(10.0), np.full(10, 0.1), 0.9) == 8.0
    assert weighted_quantile(np.arange(3.0), [1 / 3, 1 / 3, 1 / 3], 2 / 3) == 1.0


def test_weighted_quantile_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="NaN"):
        weighted_quantile([1.0, math.nan], [1, 1], 0.5)
    with pytest.raises(ValueError, match="weights"):
        weighted_quantile([1.0, 2.0], [1, -1], 0.5)
    with pytest.raises(ValueError, match="weights"):
        weighted_quantile([1.0, 2.0], [0, 0], 0.5)
    with pytest.raises(ValueError, match="weights"):
        weighted_quantile([1.0, 2.0], [1, math.nan], 0.5)
    for q in (0.0, -0.1, 1.1, math.nan):
        with pytest.raises(ValueError, match="q"):
            weighted_quantile([1.0, 2.0], [1, 1], q)
    with pytest.raises(ValueError, match="same length"):
        weighted_quantile([1.0, 2.0], [1], 0.5)


def test_reference_intercept_weights_players_by_attempts() -> None:
    s = _shots()
    fit = s.design().fit(s.made, sd=0.3)
    counts = np.bincount(s.player, minlength=12)
    ref = reference_intercept(fit, counts, 0.5)
    assert ref in fit.player_intercept
    below = counts[fit.player_intercept <= ref].sum() / counts.sum()
    strictly_below = counts[fit.player_intercept < ref].sum() / counts.sum()
    assert below >= 0.5 > strictly_below
    one_player = np.zeros(12)
    one_player[7] = 5
    assert reference_intercept(fit, one_player, 0.9) == fit.player_intercept[7]


def test_folds_keep_games_whole_and_are_reproducible() -> None:
    game = np.repeat(
        np.array([10, 3, 8, 5, 1, 7, 2, 9, 4, 6, 0]), [3, 5, 1, 4, 2, 6, 3, 2, 5, 4, 1]
    )
    folds = game_folds(game, n_folds=4, seed=7)
    assert folds.shape == game.shape and folds.dtype == np.int64
    for g in np.unique(game):
        assert len(np.unique(folds[game == g])) == 1
    per_fold = np.bincount(folds[np.unique(game, return_index=True)[1]], minlength=4)
    assert per_fold.tolist() == [3, 3, 3, 2]  # 11 games dealt round-robin
    np.testing.assert_array_equal(folds, game_folds(game, n_folds=4, seed=7))
    assert not np.array_equal(folds, game_folds(game, n_folds=4, seed=8))
    # Reordering the rows does not change a game's fold.
    order = np.random.default_rng(0).permutation(len(game))
    np.testing.assert_array_equal(game_folds(game[order], n_folds=4, seed=7), folds[order])
    # String labels fold the same way as the sorted integers they stand for.
    labels = np.array([f"g{g:02d}" for g in game])
    np.testing.assert_array_equal(game_folds(labels, n_folds=4, seed=7), folds)


def test_folds_reject_bad_input() -> None:
    game = np.repeat(np.arange(6), 3)
    with pytest.raises(ValueError, match="n_folds"):
        game_folds(game, n_folds=1, seed=0)
    with pytest.raises(ValueError, match="n_folds"):
        game_folds(game, n_folds=7, seed=0)
    with pytest.raises(ValueError, match="game"):
        game_folds(game.reshape(2, 9), n_folds=3, seed=0)


def test_cv_picks_small_sd_without_skill_and_larger_sd_with_it() -> None:
    flat = choose_sd(*_cv_data(0.0), n_players=150, seed=1)
    skilled = choose_sd(*_cv_data(0.4), n_players=150, seed=1)
    assert isinstance(flat, CvResult) and flat.grid == SD_GRID and len(flat.log_loss) == 6
    assert flat.best <= 0.1
    assert skilled.best >= 0.3
    assert flat.best in flat.grid
    assert skilled.log_loss[skilled.grid.index(skilled.best)] == min(skilled.log_loss)
    assert all(0.3 < v < 0.8 for v in skilled.log_loss)


def _slope_data(slope_sd: float, seed: int) -> Any:
    """Shots as in ``_cv_data``, with outcomes redrawn under a per-player distance slope."""
    d, c, _, p, g = _cv_data(0.0, seed=seed)
    rng = np.random.default_rng(seed + 100)
    slope = rng.normal(0.0, slope_sd, 150)
    eta = 1.4 - 0.08 * d + slope[p] * (d - SLOPE_CENTER_FT)
    return d, c, rng.random(len(d)) < 1.0 / (1.0 + np.exp(-eta)), p, g


def test_cv_slope_choice_follows_the_true_slope_spread() -> None:
    for seed in (4, 5):
        flat = choose_sd_slope(*_slope_data(0.0, seed), n_players=150, sd=0.05, seed=1)
        assert isinstance(flat, CvResult) and flat.grid == SD_SLOPE_GRID
        assert len(flat.log_loss) == 5
        assert flat.best <= 0.02
        assert flat.log_loss[0] < flat.log_loss[-1]
        sloped = choose_sd_slope(*_slope_data(0.1, seed), n_players=150, sd=0.05, seed=1)
        assert sloped.best == 0.05
        assert sloped.log_loss[-1] < sloped.log_loss[0]


def test_cv_slope_grid_zero_means_no_slopes(monkeypatch: pytest.MonkeyPatch) -> None:
    import hoopopt.shots.adjusted as mod

    seen: list[tuple[float, float]] = []
    real = mod._pooled_log_loss

    def spy(design: Any, made: Any, folds: Any, *, sd: float, sd_slope: float) -> float:
        seen.append((sd, sd_slope))
        return float(real(design, made, folds, sd=sd, sd_slope=sd_slope))

    monkeypatch.setattr(mod, "_pooled_log_loss", spy)
    choose_sd_slope(*_cv_data(0.2, n_games=400), n_players=150, sd=0.2, grid=(0.0, 0.02), seed=1)
    assert seen == [(0.2, 0.0), (0.2, 0.02)]


def test_ties_go_to_the_smaller_sd(monkeypatch: pytest.MonkeyPatch) -> None:
    import hoopopt.shots.adjusted as mod

    monkeypatch.setattr(mod, "_pooled_log_loss", lambda *a, **k: 0.5)
    data = _cv_data(0.0, n_games=300)
    assert choose_sd(*data, n_players=150, seed=1).best == 0.05
    # A grid given out of order still returns its smallest tied value.
    assert choose_sd(*data, n_players=150, grid=(0.3, 0.1, 0.2), seed=1).best == 0.1
    assert choose_sd_slope(*data, n_players=150, sd=0.2, seed=1).best == 0.0
    # A strictly lower loss at a larger value still wins.
    monkeypatch.setattr(mod, "_pooled_log_loss", lambda d, m, f, *, sd, sd_slope: 1.0 - sd)
    assert choose_sd(*data, n_players=150, seed=1).best == 0.5


def test_cv_pools_held_out_loss_over_shots_not_folds() -> None:
    d, c, m, p, g = _cv_data(0.3, n_games=300)
    result = choose_sd(d, c, m, p, g, n_players=150, grid=(0.2,), n_folds=3, seed=9)
    folds = game_folds(g, n_folds=3, seed=9)
    design = AdjustedDesign(d, c, p, n_players=150)
    total = 0.0
    for k in range(3):
        fit = design.fit(m, sd=0.2, weight=(folds != k).astype(np.float64))
        q = np.clip(fit.predict(d[folds == k], c[folds == k], p[folds == k]), 1e-15, 1 - 1e-15)
        y = m[folds == k]
        total -= float(np.sum(np.where(y, np.log(q), np.log1p(-q))))
    assert result.log_loss[0] == pytest.approx(total / len(m), abs=1e-12)


def test_cv_handles_a_player_seen_in_one_fold_only() -> None:
    d, c, m, p, g = _cv_data(0.3, n_games=300)
    # Player 149 shoots in a single game, so in the fold that holds it out it has no fitting shots.
    p = p.copy()
    p[p == 149] = 0
    p[np.flatnonzero(g == g[0])[:3]] = 149
    folds = game_folds(g, n_folds=5, seed=2)
    assert len(np.unique(folds[p == 149])) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = choose_sd(d, c, m, p, g, n_players=150, n_folds=5, seed=2)
    assert np.isfinite(result.log_loss).all()
    # In the fold that holds player 149 out, the player is predicted from the population curve.
    held = folds == folds[p == 149][0]
    fit = AdjustedDesign(d, c, p, n_players=150).fit(m, sd=0.2, weight=(~held).astype(np.float64))
    assert fit.player_intercept[149] == 0.0
    rows = p == 149
    np.testing.assert_array_equal(
        fit.predict(d[rows], c[rows], p[rows]), fit.make_rate(d[rows], corner=c[rows])
    )
    # A player code with no shots at all is fine too.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        choose_sd(d, c, m, p, g, n_players=160, grid=(0.2,), seed=2)


def test_cv_rejects_bad_input() -> None:
    d, c, m, p, g = _cv_data(0.0, n_games=300)
    with pytest.raises(ValueError, match="grid"):
        choose_sd(d, c, m, p, g, n_players=150, grid=(), seed=1)
    with pytest.raises(ValueError, match="sd"):
        choose_sd(d, c, m, p, g, n_players=150, grid=(0.0, 0.1), seed=1)
    with pytest.raises(ValueError, match="grid"):
        choose_sd_slope(d, c, m, p, g, n_players=150, sd=0.1, grid=(-0.01,), seed=1)
    with pytest.raises(ValueError, match="equal length"):
        choose_sd(d, c, m, p, g[:-1], n_players=150, seed=1)
    with pytest.raises(ValueError, match="equal length"):
        choose_sd(d, c, m[:-1], p, g, n_players=150, seed=1)
