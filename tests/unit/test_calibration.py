import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from hoopopt.shots.adjusted import DEFAULT_KNOTS_FT, AdjustedDesign, AdjustedFit
from hoopopt.shots.calibration import (
    BEYOND,
    accuracy_margin,
    line_radius,
    order_percentile,
    radius_grid,
    rate_just_beyond,
    required_rate,
    shooter_curves,
    summarize_line,
)

RADII = np.array([25.0, 26.0, 27.0, 28.0, 29.0])


def _fit(intercept: Any, slope: Any = None) -> AdjustedFit:
    """Hand-set coefficients with a curved distance term and a large corner term."""
    u = np.asarray(intercept, dtype=np.float64)
    return AdjustedFit(
        knots_ft=DEFAULT_KNOTS_FT,
        beta=np.array([-0.4, -0.06, 0.3, -0.2, -0.5, 0.8]),
        player_intercept=u,
        player_slope=np.zeros(len(u)) if slope is None else np.asarray(slope, dtype=np.float64),
        sd=0.3,
        sd_slope=0.0 if slope is None else 0.03,
        n_iter=1,
    )


def _design(n: int = 4000, n_players: int = 7, seed: int = 1) -> AdjustedDesign:
    """Corner and other threes over the same distances, about 30% from the corner."""
    rng = np.random.default_rng(seed)
    return AdjustedDesign(
        rng.uniform(22.0, 34.0, n),
        rng.random(n) < 0.3,
        rng.integers(0, n_players, n),
        n_players=n_players,
    )


def _one_shot_each(n_players: int) -> AdjustedDesign:
    return AdjustedDesign(
        np.linspace(24.0, 33.0, n_players),
        np.zeros(n_players, dtype=bool),
        np.arange(n_players),
        n_players=n_players,
    )


def test_radius_grid_holds_the_exact_decimal_radii() -> None:
    grid = radius_grid()
    assert grid.tolist() == [float(f"{2500 + 5 * i}e-2") for i in range(161)]
    assert (grid[0], grid[-1]) == (25.0, 33.0)
    assert 29.0 in grid
    assert radius_grid(0.0, 0.4, 0.1).tolist() == [0.0, 0.1, 0.2, 0.3, 0.4]  # 3 * 0.1 is not 0.3


def test_radius_grid_other_ranges() -> None:
    assert radius_grid(25.0, 32.0)[-1] == 32.0
    assert radius_grid(25.0, 26.0, 0.25).tolist() == [25.0, 25.25, 25.5, 25.75, 26.0]
    for args in ((25.0, 33.0, 0.3), (33.0, 25.0, 0.05), (25.0, 33.0, 0.0), (25.0, math.nan, 0.05)):
        with pytest.raises(ValueError, match="step_ft"):
            radius_grid(*args)


def test_line_is_the_last_crossing() -> None:
    assert line_radius(RADII, [1.2, 0.9, 1.1, 0.95, 0.9], 1.0) == 28.0


def test_line_beyond_when_the_last_radius_is_above_target() -> None:
    assert line_radius(RADII, [0.9, 0.9, 0.9, 0.9, 1.01], 1.0) == math.inf
    assert math.inf == BEYOND


def test_line_at_the_first_radius() -> None:
    assert line_radius(RADII, [0.9] * 5, 1.0) == 25.0


def test_value_equal_to_target_counts() -> None:
    assert line_radius(RADII, [1.2, 1.1, 1.0, 0.9, 0.8], 1.0) == 27.0
    assert line_radius(RADII, [1.2, 1.1, 1.0 + 5e-13, 0.9, 0.8], 1.0) == 27.0
    assert line_radius(RADII, [1.2, 1.1, 1.0 + 1e-11, 0.9, 0.8], 1.0) == 28.0


def test_line_radius_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="NaN"):
        line_radius(RADII, [1.2, math.nan, 1.0, 0.9, 0.8], 1.0)
    with pytest.raises(ValueError, match="NaN"):
        line_radius(RADII, [0.9] * 5, math.nan)
    for radii in ([25.0, 25.0], [26.0, 25.0], [25.0, math.nan]):
        with pytest.raises(ValueError, match="increasing"):
            line_radius(radii, [1.0, 0.9], 1.0)
    for radii, value in ((RADII, [0.9] * 4), ([], []), ([RADII], [[0.9] * 5])):
        with pytest.raises(ValueError, match="length"):
            line_radius(radii, value, 1.0)


def test_order_percentile_hand_cases() -> None:
    assert order_percentile([1, 2, 3, 4], 0.5) == 2
    assert order_percentile([3, 1, 4, 2], 0.51) == 3
    assert order_percentile([3, 1, 2], 0.0) == 1
    assert order_percentile([1, 2, math.inf, math.inf], 0.975) == math.inf
    with pytest.raises(ValueError, match="NaN"):
        order_percentile([1, math.nan], 0.5)


def test_order_percentile_rejects_bad_input() -> None:
    for q in (-0.1, 1.1, math.nan):
        with pytest.raises(ValueError, match="q must"):
            order_percentile([1.0, 2.0], q)
    for draws in ([], [[1.0, 2.0]]):
        with pytest.raises(ValueError, match="draws"):
            order_percentile(draws, 0.5)


def test_interval_is_the_25th_and_975th_of_1000_draws() -> None:
    # (1 - 0.95) / 2 is slightly above 0.025 in floating point, which must not select the 26th.
    draws = np.random.default_rng(0).permutation(np.arange(1.0, 1001.0))
    e = summarize_line(draws, max_line_ft=2000.0)
    assert (e.low_ft, e.median_ft, e.high_ft) == (25.0, 500.0, 975.0)
    narrower = summarize_line(draws, max_line_ft=2000.0, level=0.9)
    assert (narrower.low_ft, narrower.high_ft) == (50.0, 950.0)


def test_median_beyond_gives_the_fallback() -> None:
    e = summarize_line([30.0, 31.0, math.inf, math.inf, math.inf], max_line_ft=33.0)
    assert (e.placed_ft, e.at_least, e.share_beyond) == (33.0, True, 0.6)
    assert e.median_ft == math.inf


def test_median_inside_is_placed() -> None:
    e = summarize_line([30.0, 31.0, 32.0, math.inf, math.inf], max_line_ft=33.0)
    assert (e.placed_ft, e.at_least) == (32.0, False)
    assert (e.low_ft, e.high_ft, e.share_beyond) == (30.0, math.inf, 0.4)


def test_rate_just_beyond_averages_the_band() -> None:
    def linear(d: NDArray[np.float64]) -> NDArray[np.float64]:
        return 0.9 - 0.02 * d

    np.testing.assert_allclose(rate_just_beyond(linear, RADII), linear(RADII + 0.5), atol=1e-14)
    wide = rate_just_beyond(linear, RADII, band_ft=3.0)
    np.testing.assert_allclose(wide, linear(RADII + 1.5), atol=1e-14)


def test_rate_just_beyond_uses_the_band_midpoints() -> None:
    def square(d: NDArray[np.float64]) -> NDArray[np.float64]:
        return d**2

    got = rate_just_beyond(square, [25.0, 30.0], n_sub=4)
    expected = [np.mean([(r + s) ** 2 for s in (0.125, 0.375, 0.625, 0.875)]) for r in (25, 30)]
    np.testing.assert_allclose(got, expected, rtol=1e-14)


def test_rate_just_beyond_rejects_a_bad_band() -> None:
    for kwargs in ({"band_ft": 0.0}, {"band_ft": math.nan}, {"n_sub": 0}):
        with pytest.raises(ValueError, match="band_ft"):
            rate_just_beyond(np.sqrt, RADII, **kwargs)  # type: ignore[arg-type]


def test_e_ref_is_three_times_the_weighted_mean_rate() -> None:
    design = _design()
    u = np.array([-0.5, -0.3, -0.1, 0.0, 0.2, 0.4, 0.6])
    fit = _fit(u)
    w = np.random.default_rng(2).integers(0, 4, design.n).astype(np.float64)
    got = shooter_curves(fit, design, radii_ft=RADII, weight=w)
    # Seven players with about equal attempts: the 4th is the median and the 7th is the 90th.
    assert got.intercept.tolist() == [0.0, 0.6]
    for k, shooter in enumerate((0.0, 0.6)):
        rate = [
            fit.make_rate(d, intercept=shooter, corner=c).item()
            for d, c in zip(design.distance_ft, design.corner, strict=True)
        ]
        assert got.e_ref[k] == pytest.approx(3.0 * np.average(rate, weights=w), rel=1e-12)


def test_curves_are_above_the_break_for_each_reference_shooter() -> None:
    fit = _fit([-0.5, -0.3, -0.1, 0.0, 0.2, 0.4, 0.6])
    got = shooter_curves(fit, _design(), radii_ft=RADII, quantiles=(0.9, 0.5), base_ft=33.0)
    assert got.quantiles == (0.9, 0.5)
    assert got.radii_ft.tolist() == RADII.tolist()
    assert got.rate.shape == (2, 5)
    for k, shooter in enumerate((0.6, 0.0)):
        for j, r in enumerate(RADII):
            band = r + (np.arange(20) + 0.5) / 20
            expected = np.mean(fit.make_rate(band, intercept=shooter, corner=False))
            assert got.rate[k, j] == pytest.approx(expected, rel=1e-12)
        at_base = fit.make_rate(33.0, intercept=shooter, corner=False)
        assert got.rate_at_base[k] == pytest.approx(at_base, rel=1e-12)


def test_base_defaults_to_33_5_ft() -> None:
    fit = _fit([0.1])
    got = shooter_curves(fit, _one_shot_each(1), radii_ft=RADII, quantiles=(0.5,))
    assert got.rate_at_base[0] == pytest.approx(fit.make_rate(33.5, intercept=0.1), rel=1e-12)


def test_attempts_are_sums_of_shot_weights() -> None:
    fit, design = _fit([-0.2, 0.0, 0.3]), _one_shot_each(3)
    for weight, median in ((None, 0.0), ([3.0, 1.0, 1.0], -0.2), ([1.0, 1.0, 3.0], 0.3)):
        got = shooter_curves(fit, design, radii_ft=RADII, quantiles=(0.5,), weight=weight)
        assert got.intercept[0] == median


@pytest.mark.parametrize("slope", [None, [0.0, 0.0, 0.0]])
def test_zero_weight_player_is_never_the_reference(slope: Any) -> None:
    # Player 1 sits in the middle of the three and has no weight, so the other two split it.
    fit, design = _fit([-0.2, 0.0, 0.3], slope), _one_shot_each(3)
    weight = [1.0, 0.0, 1.0]
    got = shooter_curves(fit, design, radii_ft=RADII, quantiles=(0.01, 0.5, 0.51), weight=weight)
    at_base = fit.make_rate(33.5, intercept=np.array([-0.2, -0.2, 0.3]))
    np.testing.assert_allclose(got.rate_at_base, at_base, rtol=1e-12)


def _by_player(
    fit: AdjustedFit, design: AdjustedDesign, weight: NDArray[np.float64], base_ft: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each player's own curve plus rate at base (P, R + 1), and average over all shots (P,)."""
    own, average = [], []
    for u, v in zip(fit.player_intercept, fit.player_slope, strict=True):
        bands = [r + (np.arange(20) + 0.5) / 20 for r in RADII] + [np.array([base_ft])]
        own.append([fit.make_rate(b, intercept=u, slope=v).mean() for b in bands])
        shots = fit.make_rate(design.distance_ft, intercept=u, slope=v, corner=design.corner)
        average.append(np.average(shots, weights=weight))
    return np.array(own), np.array(average)


def test_slopes_take_the_quantile_over_players_at_each_radius() -> None:
    design = _design(n_players=5)
    # Player 4 is the best at 25 ft and the worst at 33.5 ft, so the median changes hands.
    fit = _fit([-0.1, -0.05, 0.0, 0.05, 0.1], [0.04, 0.02, 0.0, -0.03, -0.09])
    weight = np.random.default_rng(3).integers(0, 3, design.n).astype(np.float64)
    got = shooter_curves(fit, design, radii_ft=RADII, weight=weight)
    own, average = _by_player(fit, design, weight, 33.5)
    # Five players with about equal attempts: the 3rd is the median and the 5th is the 90th.
    expected = np.sort(own, axis=0)[[2, 4]]
    assert len(set(np.argsort(own, axis=0)[2])) > 1
    np.testing.assert_allclose(got.rate, expected[:, :-1], rtol=1e-12)
    np.testing.assert_allclose(got.rate_at_base, expected[:, -1], rtol=1e-12)
    np.testing.assert_allclose(got.e_ref, 3.0 * np.sort(average)[[2, 4]], atol=1e-4)
    assert np.isnan(got.intercept).all()


def test_slopes_weight_players_by_attempts() -> None:
    fit, design = _fit([-0.2, 0.0, 0.3], [0.01, 0.0, -0.01]), _one_shot_each(3)
    got = shooter_curves(
        fit, design, radii_ft=RADII, quantiles=(0.5,), weight=np.array([1.0, 1.0, 3.0])
    )
    own, average = _by_player(fit, design, np.array([1.0, 1.0, 3.0]), 33.5)
    np.testing.assert_allclose(got.rate[0], own[2, :-1], rtol=1e-12)
    np.testing.assert_allclose(got.rate_at_base[0], own[2, -1], rtol=1e-12)
    np.testing.assert_allclose(got.e_ref[0], 3.0 * average[2], rtol=1e-12)


def test_zero_slopes_agree_with_the_intercept_definition() -> None:
    design, u = _design(), [-0.5, -0.3, -0.1, 0.0, 0.2, 0.4, 0.6]
    plain = shooter_curves(_fit(u), design, radii_ft=RADII)
    sloped = shooter_curves(_fit(u, np.zeros(7)), design, radii_ft=RADII)
    np.testing.assert_allclose(sloped.rate, plain.rate, rtol=1e-12)
    np.testing.assert_allclose(sloped.rate_at_base, plain.rate_at_base, rtol=1e-12)
    np.testing.assert_allclose(sloped.e_ref, plain.e_ref, atol=1e-4)


def test_shooter_curves_rejects_bad_input() -> None:
    fit, design = _fit([-0.2, 0.0, 0.3]), _one_shot_each(3)
    for weight in ([1.0, 1.0], [1.0, -1.0, 1.0], [1.0, math.nan, 1.0], [0.0, 0.0, 0.0]):
        with pytest.raises(ValueError, match="weight must hold 3"):
            shooter_curves(fit, design, radii_ft=RADII, weight=weight)
    two_shots = AdjustedDesign([25.0] * 4, [False] * 4, [0, 1, 2, 2], n_players=3)
    with pytest.raises(ValueError, match="weight must hold 4"):  # player 2 still sums to 1
        shooter_curves(fit, two_shots, radii_ft=RADII, weight=[1.0, 1.0, 2.0, -1.0])
    with pytest.raises(ValueError, match="radii_ft"):
        shooter_curves(fit, design, radii_ft=[[25.0, 26.0]])
    with pytest.raises(ValueError, match="same knots and players"):
        shooter_curves(_fit([0.0, 0.1]), design, radii_ft=RADII)
    other = AdjustedDesign([25.0] * 3, [False] * 3, [0, 1, 2], n_players=3, knots_ft=(23.75, 33.0))
    with pytest.raises(ValueError, match="same knots and players"):
        shooter_curves(fit, other, radii_ft=RADII)


def test_required_rate_and_margin() -> None:
    assert required_rate(1.08, alpha=0.9, points=4) == pytest.approx(0.243)
    assert required_rate([1.08, 1.2], alpha=1.0, points=6) == pytest.approx([0.18, 0.2])
    # The margin is in percentage points.
    assert accuracy_margin(0.312, 1.08, alpha=0.9) == pytest.approx(6.9)
    assert accuracy_margin(0.2, 1.08, alpha=0.9) == pytest.approx(-4.3)
    assert accuracy_margin(0.2, 1.0, alpha=0.9, points=5) == pytest.approx(2.0)


def test_margin_matches_each_shooter_to_its_own_e_ref() -> None:
    # Two shooters and two radii: a plain broadcast would pair e_ref with the radii.
    rate, e_ref = np.array([[0.35, 0.30], [0.40, 0.36]]), np.array([1.0, 1.2])
    expected = [[10.0, 5.0], [10.0, 6.0]]
    np.testing.assert_allclose(accuracy_margin(rate, e_ref, alpha=1.0), expected)
    draws = accuracy_margin(np.stack([rate, rate]), np.stack([e_ref, e_ref]), alpha=1.0)
    np.testing.assert_allclose(draws, [expected, expected])
    np.testing.assert_allclose(accuracy_margin(rate[:, 0], e_ref, alpha=1.0), [10.0, 10.0])
    with pytest.raises(ValueError, match="e_ref"):
        accuracy_margin(rate, [1.0, 1.1, 1.2], alpha=1.0)
