"""Binned make-rate model with neighbor-pooled smoothing, cluster bootstrap and support.

Distances are binned into ``bin_width_ft`` bins from 0 to ``max_ft``, plus one open-ended
overflow bin. A bin with no attempts has NaN raw rate, smoothed rate and credible bounds,
and a bootstrap draw with no attempts in a bin gives NaN for that bin. None of these is
reported as zero.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import beta as beta_dist

EDGE_EPS = 1e-9


@dataclass(frozen=True)
class BinTable:
    """Per-bin counts, rates and uncertainty. The last bin is open-ended (``upper_ft = inf``)."""

    lower_ft: NDArray[np.float64]
    upper_ft: NDArray[np.float64]
    attempts: NDArray[np.int64]
    makes: NDArray[np.int64]
    raw_rate: NDArray[np.float64]
    prior_mean: NDArray[np.float64]
    smoothed_rate: NDArray[np.float64]
    cred_low: NDArray[np.float64]
    cred_high: NDArray[np.float64]
    supported: NDArray[np.bool_]
    min_support: int
    prior_strength: float
    window_bins: int
    boot_low: NDArray[np.float64] | None = None
    boot_high: NDArray[np.float64] | None = None

    def with_bootstrap(self, draws: NDArray[np.float64], level: float = 0.95) -> BinTable:
        """Return a copy with percentile bounds from ``draws`` of shape (n_boot, n_bins).

        Each bin's percentiles use only the draws in which that bin has attempts (NaN draws
        are dropped per bin). For a sparse bin, the draws that resample no attempts there are
        left out, so its bounds come from fewer draws and are narrower than an interval over
        all ``n_boot`` draws would be. A bin with no attempts in any draw gets NaN bounds.
        """
        if draws.ndim != 2 or draws.shape[1] != len(self.lower_ft):
            raise ValueError(f"draws must have shape (n_boot, {len(self.lower_ft)})")
        alpha = (1.0 - level) / 2.0
        low = np.full(draws.shape[1], np.nan)
        high = np.full(draws.shape[1], np.nan)
        has_data = ~np.all(np.isnan(draws), axis=0)
        if has_data.any():
            q = np.nanpercentile(draws[:, has_data], [100 * alpha, 100 * (1 - alpha)], axis=0)
            low[has_data], high[has_data] = q[0], q[1]
        return replace(self, boot_low=low, boot_high=high)


def _n_regular(bin_width_ft: float, max_ft: float) -> int:
    n = int(round(max_ft / bin_width_ft))
    if bin_width_ft <= 0 or n < 1:
        raise ValueError("bin_width_ft must be positive and max_ft at least one bin wide")
    return n


def _bin_index(
    distance_ft: NDArray[np.float64], bin_width_ft: float, n_regular: int
) -> NDArray[np.int64]:
    if not np.all(np.isfinite(distance_ft)):
        raise ValueError("distance_ft contains NaN or infinite values")
    if np.any(distance_ft < 0):
        raise ValueError("distance_ft contains negative values")
    idx = np.floor(distance_ft / bin_width_ft + EDGE_EPS).astype(np.int64)
    return np.minimum(idx, n_regular)


def _counts(
    distance_ft: ArrayLike, made: ArrayLike, bin_width_ft: float, max_ft: float
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    d = np.asarray(distance_ft, dtype=np.float64)
    m = np.asarray(made, dtype=bool)
    if d.shape != m.shape or d.ndim != 1:
        raise ValueError("distance_ft and made must be 1-D arrays of equal length")
    n_regular = _n_regular(bin_width_ft, max_ft)
    idx = _bin_index(d, bin_width_ft, n_regular)
    n_bins = n_regular + 1
    attempts = np.bincount(idx, minlength=n_bins).astype(np.int64)
    makes = np.bincount(idx, weights=m.astype(np.float64), minlength=n_bins).astype(np.int64)
    return idx, attempts, makes


def fit_bins(
    distance_ft: ArrayLike,
    made: ArrayLike,
    *,
    bin_width_ft: float = 1.0,
    max_ft: float = 50.0,
    prior_strength: float = 20.0,
    window_bins: int = 2,
    min_support: int = 200,
    credible_level: float = 0.95,
) -> BinTable:
    """Fit per-bin make rates with an empirical-Bayes beta smoother.

    The prior mean of bin ``i`` is the pooled neighbour rate, Jeffreys-adjusted:
    ``(pooled_makes + 0.5) / (pooled_attempts + 1)`` over bins ``i - window_bins`` to
    ``i + window_bins`` (the bin itself included), so it is never exactly 0 or 1. It is worth
    ``prior_strength`` pseudo-attempts.
    The posterior is ``Beta(makes + k*m, attempts - makes + k*(1-m))``; its mean is the
    smoothed rate and its quantiles are the credible bounds. A bin with no attempts of its own
    gets NaN smoothed rate and bounds, even when its neighbours have data; its ``prior_mean``
    still describes the window and is NaN only when the whole window is empty.
    ``supported`` means ``attempts >= min_support``.
    """
    _, attempts, makes = _counts(distance_ft, made, bin_width_ft, max_ft)
    n_bins = len(attempts)
    lower = np.arange(n_bins, dtype=np.float64) * bin_width_ft
    upper = lower + bin_width_ft
    upper[-1] = np.inf

    csum_a = np.concatenate([[0], np.cumsum(attempts)])
    csum_m = np.concatenate([[0], np.cumsum(makes)])
    i = np.arange(n_bins)
    lo = np.maximum(i - window_bins, 0)
    hi = np.minimum(i + window_bins + 1, n_bins)
    win_a = (csum_a[hi] - csum_a[lo]).astype(np.float64)
    win_m = (csum_m[hi] - csum_m[lo]).astype(np.float64)

    raw = np.full(n_bins, np.nan)
    np.divide(makes, attempts, out=raw, where=attempts > 0)
    prior = np.full(n_bins, np.nan)
    np.divide(win_m + 0.5, win_a + 1.0, out=prior, where=win_a > 0)

    smoothed = np.full(n_bins, np.nan)
    cred_low = np.full(n_bins, np.nan)
    cred_high = np.full(n_bins, np.nan)
    ok = attempts > 0  # implies win_a > 0, so prior is finite wherever ok
    if ok.any():
        a = makes[ok] + prior_strength * prior[ok]
        b = (attempts[ok] - makes[ok]) + prior_strength * (1.0 - prior[ok])
        smoothed[ok] = a / (a + b)
        tail = (1.0 - credible_level) / 2.0
        cred_low[ok] = beta_dist.ppf(tail, a, b)
        cred_high[ok] = beta_dist.ppf(1.0 - tail, a, b)

    return BinTable(
        lower_ft=lower,
        upper_ft=upper,
        attempts=attempts,
        makes=makes,
        raw_rate=raw,
        prior_mean=prior,
        smoothed_rate=smoothed,
        cred_low=cred_low,
        cred_high=cred_high,
        supported=attempts >= min_support,
        min_support=min_support,
        prior_strength=prior_strength,
        window_bins=window_bins,
    )


def bootstrap_bin_rates(
    distance_ft: ArrayLike,
    made: ArrayLike,
    cluster: ArrayLike,
    *,
    n_boot: int,
    seed: int,
    bin_width_ft: float = 1.0,
    max_ft: float = 50.0,
) -> NDArray[np.float64]:
    """Raw per-bin make rates over ``n_boot`` cluster-bootstrap resamples.

    Whole clusters (games) are resampled with multinomial weights from a seeded generator.
    Shape is ``(n_boot, n_bins)``; a bin with no resampled attempts is NaN.
    """
    idx, attempts_all, _ = _counts(distance_ft, made, bin_width_ft, max_ft)
    n_bins = len(attempts_all)
    m = np.asarray(made, dtype=bool)
    c = np.asarray(cluster)
    if c.shape != m.shape:
        raise ValueError("cluster must have the same length as made")
    uniq, code = np.unique(c, return_inverse=True)
    n_clusters = len(uniq)
    if n_clusters == 0:
        return np.full((n_boot, n_bins), np.nan)

    att = np.zeros((n_clusters, n_bins))
    mk = np.zeros((n_clusters, n_bins))
    np.add.at(att, (code, idx), 1.0)
    np.add.at(mk, (code, idx), m.astype(np.float64))

    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=n_boot)
    num = w @ mk
    den = w @ att
    out = np.full((n_boot, n_bins), np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def support_limit_ft(table: BinTable, *, start_ft: float) -> float | None:
    """Upper edge of the last supported bin in the unbroken run starting at ``start_ft``.

    Returns None if the bin containing ``start_ft`` is unsupported. The open-ended overflow
    bin is never included.
    """
    width = float(table.upper_ft[0] - table.lower_ft[0])
    i = int(np.floor(start_ft / width + EDGE_EPS))
    last_regular = len(table.lower_ft) - 2
    if i < 0 or i > last_regular or not table.supported[i]:
        return None
    while i + 1 <= last_regular and table.supported[i + 1]:
        i += 1
    return float(table.upper_ft[i])


def max_supported_line_ft(table: BinTable, *, start_ft: float) -> float | None:
    """Farthest line placement the data supports: ``support_limit_ft`` minus one bin width."""
    limit = support_limit_ft(table, start_ft=start_ft)
    if limit is None:
        return None
    return limit - float(table.upper_ft[0] - table.lower_ft[0])
