import warnings

import numpy as np
import pytest

from hoopopt.data.synthetic import synthetic_shots, true_make_probability
from hoopopt.shots.binned import (
    bootstrap_bin_rates,
    fit_bins,
    max_supported_line_ft,
    support_limit_ft,
)


def test_recovery_on_synthetic() -> None:
    s = synthetic_shots(n_games=800, seed=3)
    t = fit_bins(s.distance_ft, s.made, min_support=500)
    mids = (t.lower_ft + np.minimum(t.upper_ft, t.lower_ft + 1)) / 2
    cover = (t.cred_low <= true_make_probability(mids)) & (
        true_make_probability(mids) <= t.cred_high
    )
    assert cover[t.supported].mean() >= 0.85


def test_bin_edges_and_overflow_and_float_noise() -> None:
    t = fit_bins(np.array([31.999999999999996, 60.0, 49.9]), np.array([True, False, True]))
    assert len(t.lower_ft) == 51 and np.isinf(t.upper_ft[-1])
    assert t.attempts[32] == 1 and t.attempts[50] == 1 and t.attempts[49] == 1


def test_empty_region_is_nan_without_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = fit_bins(np.array([0.5, 0.5, 10.5]), np.array([True, False, True]), window_bins=2)
    assert np.isnan(t.raw_rate[5]) and np.isnan(t.smoothed_rate[5]) and not t.supported[5]
    assert t.raw_rate[0] == 0.5
    empty = t.attempts == 0
    assert np.isnan(t.smoothed_rate[empty]).all() and np.isnan(t.cred_low[empty]).all()
    assert np.isfinite(t.smoothed_rate[~empty]).all()


def test_zero_attempt_bin_between_data_gets_nan_rate_but_keeps_prior() -> None:
    # Bins 10 and 12 have data; bin 11 has none but its window (9..13) does.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = fit_bins(np.array([10.5, 10.5, 12.5, 12.5]), np.array([True, False, True, True]))
    assert t.attempts[11] == 0
    assert np.isnan(t.smoothed_rate[11])
    assert np.isnan(t.cred_low[11]) and np.isnan(t.cred_high[11])
    assert t.prior_mean[11] == pytest.approx((3 + 0.5) / (4 + 1))
    assert np.isfinite(t.smoothed_rate[[10, 12]]).all()
    assert np.isfinite(t.cred_low[[10, 12]]).all() and np.isfinite(t.cred_high[[10, 12]]).all()
    assert np.isnan(t.prior_mean[20])  # empty window


def test_smoothing_sits_between_raw_and_prior() -> None:
    s = synthetic_shots(seed=4)
    t = fit_bins(s.distance_ft, s.made)
    ok = t.attempts > 0
    lo = np.minimum(t.raw_rate, t.prior_mean)[ok] - 1e-12
    hi = np.maximum(t.raw_rate, t.prior_mean)[ok] + 1e-12
    assert np.all((lo <= t.smoothed_rate[ok]) & (t.smoothed_rate[ok] <= hi))
    assert np.all(
        (t.cred_low[ok] <= t.smoothed_rate[ok]) & (t.smoothed_rate[ok] <= t.cred_high[ok])
    )


def test_nan_distance_rejected() -> None:
    with pytest.raises(ValueError):
        fit_bins(np.array([np.nan]), np.array([True]))


def test_support_limit_requires_contiguity() -> None:
    d = np.concatenate(
        [np.full(300, 30.5), np.full(250, 31.5), np.full(199, 32.5), np.full(500, 33.5)]
    )
    t = fit_bins(d, np.zeros(d.size, bool), min_support=200)
    assert np.all(np.isfinite(t.cred_low[t.supported]))
    assert np.all(np.isfinite(t.cred_high[t.supported]))
    assert support_limit_ft(t, start_ft=30.0) == 32.0
    assert max_supported_line_ft(t, start_ft=30.0) == 31.0


def test_support_limit_none_when_first_bin_unsupported() -> None:
    t = fit_bins(np.full(5, 30.5), np.zeros(5, bool), min_support=200)
    assert support_limit_ft(t, start_ft=30.0) is None
    assert max_supported_line_ft(t, start_ft=30.0) is None


def test_bootstrap_reproducible_and_nan_safe() -> None:
    s = synthetic_shots(seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = bootstrap_bin_rates(s.distance_ft, s.made, s.game, n_boot=50, seed=9)
    b = bootstrap_bin_rates(s.distance_ft, s.made, s.game, n_boot=50, seed=9)
    assert a.shape == (50, 51) and np.array_equal(a, b, equal_nan=True)
    assert np.isnan(a[:, (fit_bins(s.distance_ft, s.made).attempts == 0)]).all()


def test_with_bootstrap_fills_bounds_without_warnings() -> None:
    s = synthetic_shots(seed=5)
    t = fit_bins(s.distance_ft, s.made)
    draws = bootstrap_bin_rates(s.distance_ft, s.made, s.game, n_boot=50, seed=9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tb = t.with_bootstrap(draws)
    assert t.boot_low is None and tb.boot_low is not None and tb.boot_high is not None
    ok = t.attempts > 0
    assert np.all(tb.boot_low[ok] <= tb.boot_high[ok])
    assert np.isnan(tb.boot_low[~ok]).all()
    # Empty bins carry NaN in both the smoothed fit and the bootstrap bounds.
    assert np.array_equal(np.isnan(t.smoothed_rate), np.isnan(tb.boot_low))


def test_with_bootstrap_uses_only_draws_with_attempts() -> None:
    t = fit_bins(np.array([0.5]), np.array([True]), max_ft=2.0)
    draws = np.array([[0.2, np.nan, np.nan], [0.4, np.nan, np.nan], [np.nan, np.nan, np.nan]])
    tb = t.with_bootstrap(draws, level=0.5)
    assert tb.boot_low is not None and tb.boot_high is not None
    assert tb.boot_low[0] == pytest.approx(0.25) and tb.boot_high[0] == pytest.approx(0.35)
    assert np.isnan(tb.boot_low[1:]).all() and np.isnan(tb.boot_high[1:]).all()


def test_cluster_bootstrap_wider_than_iid_when_games_correlate() -> None:
    s = synthetic_shots(n_games=200, seed=6, game_sd=1.5)
    by_game = bootstrap_bin_rates(s.distance_ft, s.made, s.game, n_boot=200, seed=1)[:, 2]
    iid = bootstrap_bin_rates(s.distance_ft, s.made, np.arange(len(s)), n_boot=200, seed=1)[:, 2]
    assert np.nanstd(by_game) > 1.2 * np.nanstd(iid)


def test_all_miss_window_has_finite_bounds() -> None:
    # 300 misses at 60 ft fill overflow bin 50; its window pools 300 attempts, 0 makes.
    # prior m = (0 + 0.5) / (300 + 1) = 0.5/301
    # alpha = 0 + 20 * 0.5/301 = 10/301; beta = 300 + 20 - 10/301; alpha + beta = 320
    # smoothed = alpha / 320 = 1 / (32 * 301) = 1/9632
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = fit_bins(np.full(300, 60.0), np.zeros(300, bool))
    assert t.prior_mean[50] == pytest.approx(0.5 / 301)
    assert t.smoothed_rate[50] == pytest.approx(1 / 9632)
    assert np.isfinite(t.cred_low[50]) and np.isfinite(t.cred_high[50])
    assert 0 <= t.cred_low[50] <= t.smoothed_rate[50] <= t.cred_high[50] < 1


def test_all_make_window_has_finite_bounds() -> None:
    # Mirror case: pooled 300 attempts, 300 makes. m = 300.5/301.
    # alpha = 300 + 20 * 300.5/301 = 320 - 10/301; beta = 10/301; alpha + beta = 320
    # smoothed = 1 - (10/301)/320 = 1 - 1/9632
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = fit_bins(np.full(300, 60.0), np.ones(300, bool))
    assert t.prior_mean[50] == pytest.approx(300.5 / 301)
    assert t.smoothed_rate[50] == pytest.approx(1 - 1 / 9632)
    assert np.isfinite(t.cred_low[50]) and np.isfinite(t.cred_high[50])
    assert 0 < t.cred_low[50] <= t.smoothed_rate[50] <= t.cred_high[50] <= 1


def _raw_rate_bootstrap(
    distance_ft: np.ndarray, made: np.ndarray, cluster: np.ndarray, *, n_boot: int, seed: int
) -> np.ndarray:
    """The estimator bootstrap_bin_rates used before it smoothed each draw: raw rates per
    bin over the same seeded multinomial cluster weights."""
    idx = np.minimum(np.floor(distance_ft + 1e-9).astype(np.int64), 50)
    _, code = np.unique(cluster, return_inverse=True)
    n_clusters = int(code.max()) + 1
    att = np.zeros((n_clusters, 51))
    mk = np.zeros((n_clusters, 51))
    np.add.at(att, (code, idx), 1.0)
    np.add.at(mk, (code, idx), made.astype(np.float64))
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=n_boot)
    num, den = w @ mk, w @ att
    out = np.full((n_boot, 51), np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _sparse_all_miss_bin() -> tuple[np.ndarray, np.ndarray]:
    """The review's repro: 0 of 6 at 40 ft, with 3 of 15 (20%) in each bin 38, 39, 41, 42."""
    d, m = [np.full(6, 40.5)], [np.zeros(6, bool)]
    for ft in (38, 39, 41, 42):
        d.append(np.full(15, ft + 0.5))
        m.append(np.arange(15) < 3)
    return np.concatenate(d), np.concatenate(m)


def test_bootstrap_bounds_bracket_the_smoothed_rate_of_an_all_miss_bin() -> None:
    d, m = _sparse_all_miss_bin()
    t = fit_bins(d, m)
    assert t.raw_rate[40] == 0.0 and t.smoothed_rate[40] == pytest.approx(0.144, abs=1e-3)
    clusters = np.arange(len(d))  # one shot per game
    old = t.with_bootstrap(_raw_rate_bootstrap(d, m, clusters, n_boot=500, seed=0))
    assert old.boot_low[40] == old.boot_high[40] == 0.0  # the bug: [0, 0] around 0.144
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        draws = bootstrap_bin_rates(d, m, clusters, n_boot=500, seed=0)
        tb = t.with_bootstrap(draws)
    assert tb.boot_low is not None and tb.boot_high is not None
    assert 0.0 < tb.boot_low[40] <= t.smoothed_rate[40] <= tb.boot_high[40] < 1.0
    finite = np.isfinite(draws[:, 40])
    assert finite.any() and (draws[finite, 40] > 0).all()


def test_bootstrap_bounds_of_dense_bins_stay_close_to_the_raw_rate_bounds() -> None:
    s = synthetic_shots(seed=5)
    t = fit_bins(s.distance_ft, s.made)
    dense = t.attempts >= 1000
    assert dense.sum() >= 5
    new = t.with_bootstrap(bootstrap_bin_rates(s.distance_ft, s.made, s.game, n_boot=400, seed=2))
    old = t.with_bootstrap(_raw_rate_bootstrap(s.distance_ft, s.made, s.game, n_boot=400, seed=2))
    assert new.boot_low is not None and old.boot_low is not None
    assert new.boot_high is not None and old.boot_high is not None
    np.testing.assert_allclose(new.boot_low[dense], old.boot_low[dense], atol=0.003)
    np.testing.assert_allclose(new.boot_high[dense], old.boot_high[dense], atol=0.003)
    # With no prior weight the smoothed draw is the raw rate, draw for draw.
    no_prior = bootstrap_bin_rates(
        s.distance_ft, s.made, s.game, n_boot=50, seed=2, prior_strength=0.0
    )
    raw = _raw_rate_bootstrap(s.distance_ft, s.made, s.game, n_boot=50, seed=2)
    np.testing.assert_allclose(no_prior, raw, rtol=1e-12, equal_nan=True)


def test_one_cluster_draw_equals_the_fitted_smoothed_rate() -> None:
    # One cluster: every multinomial draw keeps the whole sample once.
    s = synthetic_shots(seed=7)
    for k, w in ((20.0, 2), (5.0, 1)):
        t = fit_bins(s.distance_ft, s.made, prior_strength=k, window_bins=w)
        draws = bootstrap_bin_rates(
            s.distance_ft,
            s.made,
            np.zeros(len(s)),
            n_boot=3,
            seed=0,
            prior_strength=k,
            window_bins=w,
        )
        for row in draws:
            np.testing.assert_allclose(row, t.smoothed_rate, rtol=1e-12, equal_nan=True)


def test_bootstrap_is_deterministic_under_a_seed() -> None:
    d, m = _sparse_all_miss_bin()
    c = np.arange(len(d)) // 3
    a = bootstrap_bin_rates(d, m, c, n_boot=200, seed=11)
    b = bootstrap_bin_rates(d, m, c, n_boot=200, seed=11)
    other = bootstrap_bin_rates(d, m, c, n_boot=200, seed=12)
    assert np.array_equal(a, b, equal_nan=True)
    assert not np.array_equal(a, other, equal_nan=True)
