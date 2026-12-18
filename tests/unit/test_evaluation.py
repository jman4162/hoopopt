import math
from collections.abc import Iterator
from dataclasses import fields, replace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from hoopopt.data.synthetic import synthetic_shots
from hoopopt.shots import evaluation
from hoopopt.shots.adjusted import DEFAULT_KNOTS_FT, AdjustedDesign, AdjustedFit, corner_three
from hoopopt.shots.calibration import ShooterCurves, shooter_curves
from hoopopt.shots.evaluation import (
    BandCheck,
    RecoveryBias,
    band_reliability,
    brier,
    log_loss,
    paired_difference,
    recovery_bias,
)

BANDS = ((0.0, 28.0), (28.0, 32.0), (32.0, 34.0))


def test_log_loss_and_brier_hand_values() -> None:
    p, made = [0.25, 0.25, 0.9], [1, 0, 1]
    np.testing.assert_allclose(log_loss(p, made), [1.386294, 0.287682, 0.105361], atol=1e-6)
    np.testing.assert_allclose(brier(p, made), [0.5625, 0.0625, 0.01], atol=1e-12)
    flags = np.array([True, False, True])
    np.testing.assert_array_equal(log_loss(p, flags), log_loss(p, made))
    np.testing.assert_array_equal(brier(p, flags), brier(p, made))


def test_log_loss_rejects_rates_of_zero_or_one_that_are_wrong() -> None:
    for p, made in ((0.0, 1), (1.0, 0), (0.0, 0), (1.0, 1), (-0.1, 0), (1.1, 1), (math.nan, 1)):
        with pytest.raises(ValueError, match="p must"):
            log_loss([0.5, p], [1, made])


def test_brier_takes_the_closed_interval() -> None:
    np.testing.assert_array_equal(brier([0.0, 1.0, 1.0], [1, 1, 0]), [1.0, 0.0, 1.0])
    for p in (-0.1, 1.1, math.nan):
        with pytest.raises(ValueError, match="p must"):
            brier([p], [1])


@pytest.mark.parametrize("score", [log_loss, brier])
def test_scores_reject_bad_outcomes_and_shapes(score: Any) -> None:
    for made in ([1, 2], [1, math.nan], [0.5, 1]):
        with pytest.raises(ValueError, match="made must"):
            score([0.5, 0.5], made)
    for made in ([1], [[1, 0]]):
        with pytest.raises(ValueError, match="made must"):
            score([0.5, 0.5], made)


def test_hold_out_player_the_fit_never_saw_is_scored_with_intercept_zero() -> None:
    fit = _hand_fit([-0.6, 0.5])
    distance, corner, made = np.array([25.0, 23.0, 31.0]), np.array([False, True, False]), [1, 0, 1]
    got = log_loss(fit.predict(distance, corner, np.array([-1, -1, -1])), made)
    p = [fit.make_rate(d, corner=c).item() for d, c in zip(distance, corner, strict=True)]
    np.testing.assert_allclose(got, [-math.log(p[0]), -math.log(1 - p[1]), -math.log(p[2])])


def test_paired_difference_of_equal_losses_is_zero() -> None:
    loss = np.random.default_rng(0).random(60)
    got = paired_difference(loss, loss, np.arange(60) // 6, n_boot=50, seed=1)
    assert (got.estimate, got.low, got.high) == (0.0, 0.0, 0.0)


def test_paired_difference_is_negative_when_the_first_model_is_better() -> None:
    rng = np.random.default_rng(0)
    loss_b = rng.random(600)
    loss_a = loss_b - 0.1 + rng.normal(0.0, 0.1, 600)
    cluster = np.arange(600) // 6
    better = paired_difference(loss_a, loss_b, cluster, n_boot=200, seed=1)
    assert better.estimate == pytest.approx(float(np.mean(loss_a - loss_b)), abs=1e-12)
    assert better.low < better.estimate < better.high < 0.0
    worse = paired_difference(loss_b, loss_a, cluster, n_boot=200, seed=1)
    # The same resamples with the sign flipped; order statistics differ by at most one rank.
    assert worse.estimate == pytest.approx(-better.estimate, abs=1e-12)
    assert 0.0 < worse.low < worse.estimate < worse.high


def test_paired_difference_resamples_whole_clusters() -> None:
    # 100 games of 40 shots; every shot of a game has the same difference.
    effect = np.random.default_rng(3).normal(0.0, 1.0, 100)
    cluster = np.repeat(np.arange(100), 40)
    got = paired_difference(effect[cluster], np.zeros(4000), cluster, n_boot=4000, seed=2)
    width = 2 * 1.96 * effect.std() / math.sqrt(100)
    assert got.high - got.low == pytest.approx(width, rel=0.1)
    # Drawing shots one by one would give an interval sqrt(40) times narrower.


def test_paired_difference_weights_shots_not_clusters() -> None:
    # 50 games of 10 shots at 0 and 50 of 1 shot at 1: 0.09 per shot, 0.5 per game.
    cluster = np.concatenate([np.repeat(np.arange(50), 10), np.arange(50, 100)])
    loss_a = (cluster >= 50).astype(np.float64)
    got = paired_difference(loss_a, np.zeros(len(cluster)), cluster, n_boot=500, seed=2)
    assert got.estimate == pytest.approx(50 / 550)
    assert 0.04 < got.low < got.estimate < got.high < 0.18


def test_paired_difference_interval_is_order_statistics_of_the_draws() -> None:
    # Two games, of 3 shots at 1 and 1 shot at 0. A draw is 1, 3/4 or 0, never between them.
    draw = paired_difference(
        [1.0, 1.0, 1.0, 0.0], [0.0] * 4, ["a", "a", "a", "b"], n_boot=40, seed=4
    )
    assert (draw.estimate, draw.low, draw.high) == (0.75, 0.0, 1.0)
    # With two draws the bounds are the draws themselves; interpolation would fall in between.
    bounds = set()
    for seed in range(30):
        got = paired_difference([1.0, 1.0, 1.0, 0.0], [0.0] * 4, [7, 7, 7, 2], n_boot=2, seed=seed)
        bounds |= {got.low, got.high}
    assert bounds == {0.0, 0.75, 1.0}


def test_paired_difference_is_reproducible_and_seed_sensitive() -> None:
    rng = np.random.default_rng(0)
    a, b, cluster = rng.random(300), rng.random(300), np.arange(300) // 5
    first = paired_difference(a, b, cluster, n_boot=100, seed=1)
    assert first == paired_difference(a, b, cluster, n_boot=100, seed=1)
    assert first != paired_difference(a, b, cluster, n_boot=100, seed=2)


def test_paired_difference_rejects_bad_input() -> None:
    ok, cluster = [0.1, 0.2], [0, 1]
    for a, b, c in (([0.1], ok, cluster), (ok, [0.1], cluster), (ok, ok, [0]), ([], [], [])):
        with pytest.raises(ValueError, match="equal length"):
            paired_difference(a, b, c, n_boot=2, seed=1)
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError, match="finite"):
            paired_difference([0.1, bad], ok, cluster, n_boot=2, seed=1)
    with pytest.raises(ValueError, match="n_boot"):
        paired_difference(ok, ok, cluster, n_boot=0, seed=1)


def test_band_reliability_covers_the_truth_and_flags_a_biased_model() -> None:
    rng = np.random.default_rng(5)

    def checks(per_band: int, error: float, seed: int) -> list[BandCheck]:
        distance = np.repeat([26.0, 30.0, 33.0], per_band)
        truth = np.repeat([0.37, 0.33, 0.30], per_band)
        made = rng.random(len(truth)) < truth
        draws = [truth + error] * 200
        return band_reliability(distance, made, draws, bands_ft=BANDS, seed=seed)

    # With the true rates, 95% intervals hold the observed makes in about 95% of 600 bands.
    inside = [check.inside for seed in range(200) for check in checks(300, 0.0, seed)]
    assert 0.92 < np.mean(inside) < 0.98
    biased = checks(3000, 0.10, seed=1)
    assert [check.inside for check in biased] == [False, False, False]
    assert all(check.observed < check.predicted_low for check in biased)
    assert [(check.low_ft, check.high_ft) for check in biased] == list(BANDS)
    assert [check.attempts for check in biased] == [3000, 3000, 3000]


def test_bands_are_half_open_and_shots_outside_them_are_ignored() -> None:
    distance = [0.0, 27.99, 28.0, 31.99, 32.0, 33.99, 34.0, 50.0]
    made = [1, 0, 1, 1, 0, 1, 1, 1]
    # Rates of 0 and 1 leave no chance: a draw's simulated makes are its sum of rates.
    p = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    got = band_reliability(distance, made, [p], bands_ft=BANDS, seed=1)
    assert [c.attempts for c in got] == [2, 2, 2]
    assert [c.observed for c in got] == [1, 2, 1]
    assert [c.expected for c in got] == [2.0, 1.0, 0.0]
    assert [(c.predicted_low, c.predicted_high) for c in got] == [(2, 2), (1, 1), (0, 0)]


def test_band_bounds_are_order_statistics_and_count_as_inside() -> None:
    # Draw k makes the first k of 50 shots: the simulated makes are 1, 2, ..., 50.
    order = np.random.default_rng(0).permutation(np.arange(1, 51))
    draws = [(np.arange(50) < k).astype(np.float64) for k in order]
    distance = np.full(50, 30.0)
    inside = {}
    for observed in (0, 1, 2, 3, 48, 49, 50):
        made = np.arange(50) < observed
        (check,) = band_reliability(distance, made, draws, bands_ft=[(28.0, 32.0)], seed=1)
        # ceil(0.025 * 50) = ceil(1.25) = 2 and ceil(0.975 * 50) = ceil(48.75) = 49.
        assert (check.predicted_low, check.predicted_high) == (2, 49)
        assert check.expected == pytest.approx(25.5)
        assert check.observed == observed
        inside[observed] = check.inside
    assert [k for k, within in inside.items() if within] == [2, 3, 48, 49]


def test_band_interval_covers_both_chance_and_the_spread_of_the_draws() -> None:
    n = 400
    distance, made = np.full(n, 30.0), np.arange(n) < 160

    def width(rates: list[float]) -> int:
        draws = [np.full(n, r) for r in rates]
        (check,) = band_reliability(distance, made, draws, bands_ft=[(28.0, 32.0)], seed=3)
        assert check.expected == pytest.approx(n * float(np.mean(rates)))
        return check.predicted_high - check.predicted_low

    chance = 1.96 * math.sqrt(n * 0.4 * 0.6)
    assert width([0.4] * 2000) == pytest.approx(2 * chance, rel=0.1)
    # Normal draws of the rate with sd 0.05 add a spread of 20 makes to the 9.8 from chance.
    rates = (0.4 + 0.05 * np.random.default_rng(1).standard_normal(2000)).tolist()
    both = 1.96 * math.sqrt(n * 0.4 * 0.6 + (0.05 * n) ** 2)
    assert width(rates) == pytest.approx(2 * both, rel=0.1)


def test_band_reliability_reads_a_generator_and_repeats_with_the_seed() -> None:
    distance = np.repeat([26.0, 30.0, 33.0], 200)
    made = np.arange(600) % 3 == 0

    def draws() -> Iterator[NDArray[np.float64]]:
        for k in range(50):
            yield np.full(600, 0.30 + 0.001 * k)

    first = band_reliability(distance, made, draws(), bands_ft=BANDS, seed=1)
    assert first == band_reliability(distance, made, list(draws()), bands_ft=BANDS, seed=1)
    assert first != band_reliability(distance, made, draws(), bands_ft=BANDS, seed=2)


def test_band_reliability_rejects_bad_input() -> None:
    distance, made, p = [26.0, 30.0, 33.0], [1, 0, 1], np.full(3, 0.4)
    with pytest.raises(ValueError, match=r"no shots.*\[34, 40\)"):
        band_reliability(distance, made, [p], bands_ft=[(0.0, 28.0), (34.0, 40.0)], seed=1)
    with pytest.raises(ValueError, match="p_draws"):
        band_reliability(distance, made, [], bands_ft=BANDS, seed=1)
    for bad in (np.full(2, 0.4), np.full((3, 1), 0.4), np.array([0.4, math.nan, 0.4]), p + 1.0):
        with pytest.raises(ValueError, match="draw 1"):
            band_reliability(distance, made, [p, bad], bands_ft=BANDS, seed=1)
    with pytest.raises(ValueError, match="distance_ft"):
        band_reliability([26.0, math.nan, 33.0], made, [p], bands_ft=BANDS, seed=1)
    for outcomes in ([1, 0], [1, 2, 0]):
        with pytest.raises(ValueError, match="made must"):
            band_reliability(distance, outcomes, [p], bands_ft=BANDS, seed=1)


def _hand_fit(intercept: Any, *, sd: float = 0.3, sd_slope: float = 0.0) -> AdjustedFit:
    u = np.asarray(intercept, dtype=np.float64)
    return AdjustedFit(
        knots_ft=DEFAULT_KNOTS_FT,
        beta=np.array([-0.4, -0.06, 0.3, -0.2, -0.5, 0.3]),
        player_intercept=u,
        player_slope=np.zeros(len(u)),
        sd=sd,
        sd_slope=sd_slope,
        n_iter=1,
    )


def _small_design(n: int = 1200, seed: int = 1) -> AdjustedDesign:
    """Five players with 1/2, 1/4, 1/8 and 1/8 of the shots, and none for the last one."""
    rng = np.random.default_rng(seed)
    return AdjustedDesign(
        rng.uniform(22.0, 34.0, n),
        rng.random(n) < 0.3,
        np.array([0, 0, 0, 0, 1, 1, 2, 3])[np.arange(n) % 8],
        n_players=5,
    )


def _fitted(**kwargs: Any) -> tuple[AdjustedDesign, AdjustedFit]:
    """Synthetic threes closer than 34 ft, fit with the sd of the simulated skill."""
    s = synthetic_shots(**kwargs)
    s = s.select(s.is_three & (s.distance_ft < 34.0))
    n_players = int(s.shooter.max()) + 1
    design = AdjustedDesign(s.distance_ft, corner_three(s.y_ft), s.shooter, n_players=n_players)
    return design, design.fit(s.made, sd=kwargs["skill_sd"])


def test_recovery_bias_is_reproducible_and_seed_sensitive() -> None:
    design, fit = _small_design(), _hand_fit([-0.3, 0.0, 0.2, 0.4, 0.0])

    def run(seed: int) -> RecoveryBias:
        return recovery_bias(design, fit, radii_ft=[30.0, 32.0], n_sim=5, seed=seed)

    first, again, other = run(1), run(1), run(2)
    for field in fields(RecoveryBias):
        a, b = getattr(first, field.name), getattr(again, field.name)
        np.testing.assert_array_equal(a, b, err_msg=field.name)
    for name in ("rate", "rate_se", "e_ref", "margin", "margin_se"):
        assert np.all(np.asarray(getattr(first, name)) != getattr(other, name)), name


class _Recorded:
    """What ``recovery_bias`` simulated: outcomes, refits and true shooters, in order."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.made: list[NDArray[np.float64]] = []
        self.kwargs: list[dict[str, Any]] = []
        self.refits: list[AdjustedFit] = []
        self.truths: list[AdjustedFit] = []
        original = AdjustedDesign.fit

        def fit(design: AdjustedDesign, made: Any, **kwargs: Any) -> AdjustedFit:
            self.made.append(np.asarray(made, dtype=np.float64))
            self.kwargs.append(kwargs)
            self.refits.append(original(design, made, **kwargs))
            return self.refits[-1]

        def curves(shooter: AdjustedFit, *args: Any, **kwargs: Any) -> ShooterCurves:
            if not any(shooter is refit for refit in self.refits):
                self.truths.append(shooter)
            return shooter_curves(shooter, *args, **kwargs)

        monkeypatch.setattr(AdjustedDesign, "fit", fit)
        monkeypatch.setattr(evaluation, "shooter_curves", curves)


def test_true_players_are_redrawn_with_the_preregistered_spread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    design, fit = _small_design(), _hand_fit([-0.3, 0.0, 0.2, 0.4, 0.0])
    seen = _Recorded(monkeypatch)
    n_sim = 500
    recovery_bias(design, fit, radii_ft=[30.0], n_sim=n_sim, seed=3)
    assert len(seen.truths) == len(seen.refits) == n_sim
    information = np.zeros(5)
    for d, c, k in zip(design.distance_ft, design.corner, design.player, strict=True):
        p = fit.make_rate(d, intercept=fit.player_intercept[k], corner=c).item()
        information[k] += p * (1 - p)
    sd = np.sqrt(1.0 / (information + 1.0 / 0.3**2))
    assert sd[4] == pytest.approx(0.3) and sd[0] < 0.1  # no shots, and about 600
    drawn = np.array([t.player_intercept for t in seen.truths])
    assert np.all(np.abs(drawn.mean(axis=0) - fit.player_intercept) < 4 * sd / math.sqrt(n_sim))
    np.testing.assert_allclose(drawn.std(axis=0), sd, rtol=0.12)
    off_diagonal = np.corrcoef(drawn.T)[~np.eye(5, dtype=bool)]
    assert np.abs(off_diagonal).max() < 0.2
    for truth in seen.truths:
        np.testing.assert_array_equal(truth.beta, fit.beta)


def test_outcomes_follow_the_true_rates_and_the_refit_keeps_sd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    design, fit = _small_design(), _hand_fit([-0.3, 0.0, 0.2, 0.4, 0.0], sd=0.17)
    seen = _Recorded(monkeypatch)
    recovery_bias(design, fit, radii_ft=[30.0], n_sim=300, seed=3)
    z = []
    for made, truth in zip(seen.made, seen.truths, strict=True):
        p = truth.predict(design.distance_ft, design.corner, design.player)
        # Each group's makes, standardized: players, corner, and near and far shots.
        groups = [design.player == k for k in range(4)]
        groups += [design.corner, design.distance_ft < 27.0, design.distance_ft >= 30.0]
        z.append([(made - p)[g].sum() / math.sqrt((p * (1 - p))[g].sum()) for g in groups])
    scores = np.array(z)
    assert np.abs(scores.mean(axis=0)).max() < 4 / math.sqrt(300)
    np.testing.assert_allclose(scores.std(axis=0), 1.0, atol=0.2)
    assert {k["sd"] for k in seen.kwargs} == {0.17}
    assert all(k.get("sd_slope", 0.0) == 0.0 and k.get("weight") is None for k in seen.kwargs)


def test_bias_is_refit_minus_truth_at_each_ones_own_reference_shooter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    design, fit = _small_design(), _hand_fit([-0.3, 0.0, 0.2, 0.4, 0.0])
    seen = _Recorded(monkeypatch)
    radii, alphas, n_sim = np.array([28.0, 30.0, 32.0]), (0.9, 1.0, 0.7), 12
    got = recovery_bias(
        design, fit, radii_ft=radii, alphas=alphas, quantile=0.8, n_sim=n_sim, seed=4
    )

    for truth in seen.truths:
        assert not np.any(truth.player_intercept == fit.player_intercept)

    def by_hand(f: AdjustedFit) -> tuple[NDArray[np.float64], float]:
        ranked = sorted(range(5), key=lambda k: f.player_intercept[k])
        share = np.cumsum([np.mean(design.player == k) for k in ranked])
        shooter = f.player_intercept[ranked[int(np.argmax(share >= 0.8 - 1e-9))]]
        band = [r + (np.arange(20) + 0.5) / 20 for r in radii]
        rate = np.array([f.make_rate(b, intercept=shooter).mean() for b in band])
        shots = f.make_rate(design.distance_ft, intercept=shooter, corner=design.corner)
        return rate, 3.0 * float(shots.mean())

    rate, e_ref, margin = [], [], []
    for refit, truth in zip(seen.refits, seen.truths, strict=True):
        (rate_fit, e_fit), (rate_true, e_true) = by_hand(refit), by_hand(truth)
        rate.append(rate_fit - rate_true)
        e_ref.append(e_fit - e_true)
        # Percentage points: 100 * (rate - alpha * e_ref / 4).
        margin.append([100 * (rate[-1] - a * e_ref[-1] / 4) for a in alphas])
    np.testing.assert_allclose(got.rate, np.mean(rate, axis=0), atol=1e-12)
    np.testing.assert_allclose(got.margin, np.mean(margin, axis=0), atol=1e-10)
    assert got.e_ref == pytest.approx(float(np.mean(e_ref)), abs=1e-12)
    spread = np.sqrt(np.sum((rate - np.mean(rate, axis=0)) ** 2, axis=0) / (n_sim - 1))
    np.testing.assert_allclose(got.rate_se, spread / math.sqrt(n_sim), rtol=1e-9)
    spread = np.sqrt(np.sum((margin - np.mean(margin, axis=0)) ** 2, axis=0) / (n_sim - 1))
    np.testing.assert_allclose(got.margin_se, spread / math.sqrt(n_sim), rtol=1e-9)
    assert got.radii_ft.tolist() == radii.tolist() and got.alphas == alphas
    assert got.rate.shape == got.rate_se.shape == (3,)
    assert got.margin.shape == got.margin_se.shape == (3, 3)


def test_failing_refit_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    design, fit = _small_design(), _hand_fit([-0.3, 0.0, 0.2, 0.4, 0.0])
    original, calls = AdjustedDesign.fit, []

    def third_fails(self: AdjustedDesign, *args: Any, **kwargs: Any) -> AdjustedFit:
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("the fit did not converge")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AdjustedDesign, "fit", third_fails)
    with pytest.raises(RuntimeError, match="simulation 2 failed: the fit did not converge"):
        recovery_bias(design, fit, radii_ft=[30.0], n_sim=5, seed=1)


def test_recovery_bias_rejects_bad_input() -> None:
    design, fit = _small_design(), _hand_fit([-0.3, 0.0, 0.2, 0.4, 0.0])
    with pytest.raises(ValueError, match="player slopes"):
        recovery_bias(design, replace(fit, sd_slope=0.03), radii_ft=[30.0], n_sim=2, seed=1)
    with pytest.raises(ValueError, match="n_sim"):
        recovery_bias(design, fit, radii_ft=[30.0], n_sim=1, seed=1)
    with pytest.raises(ValueError, match="same knots and players"):
        recovery_bias(design, _hand_fit([0.0] * 6), radii_ft=[30.0], n_sim=2, seed=1)


def test_recovery_bias_is_positive_at_depth_when_better_shooters_go_deep() -> None:
    design, fit = _fitted(n_games=600, n_shooters=150, skill_sd=0.3, deep_selection=4.0, seed=11)
    got = recovery_bias(design, fit, radii_ft=[32.0], n_sim=200, seed=20261218)
    assert got.rate[0] > 2 * got.rate_se[0]


def test_recovery_bias_is_small_without_selection() -> None:
    design, fit = _fitted(n_games=600, n_shooters=150, skill_sd=0.3, deep_selection=0.0, seed=11)
    got = recovery_bias(design, fit, radii_ft=np.arange(25.0, 34.0), n_sim=200, seed=20261218)
    assert np.abs(got.rate).max() < 0.005
