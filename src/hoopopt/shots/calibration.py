"""Line rule, reference-shooter curves, bootstrap and accuracy margin for a four-point line.

Implements Amendment 1 of ``experiments/multi_point/preregistration.md``. Distances and radii
are in feet from the rim center, rates are probabilities, values are points per attempt, and
``BEYOND`` (infinity) stands for a line farther out than every radius searched.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hoopopt.shots.adjusted import (
    _SHARE_TOL,
    AdjustedDesign,
    AdjustedFit,
    reference_intercept,
    weighted_quantile,
)

BEYOND = math.inf
BASE_FT = 33.5  # feet; the modeled rate here is where the what-if curves start

_VALUE_TOL = 1e-12  # points; a value this close above the target counts as equal to it
_LIMIT_TOL_FT = 1e-9  # a draw this close above the farthest radius is put down to rounding
_LOCATION_BIN_FT = 0.25


def radius_grid(
    start_ft: float = 25.0, stop_ft: float = 33.0, step_ft: float = 0.05
) -> NDArray[np.float64]:
    """Radii from ``start_ft`` to ``stop_ft``, both included, every ``step_ft`` (all in feet).

    Each radius is rounded to 10 decimals, so it equals the decimal literal: the default grid
    contains exactly 25.05, 29.0 and 33.0. Raises ``ValueError`` unless ``step_ft`` is positive
    and divides the range into whole steps.
    """
    n_steps = (stop_ft - start_ft) / step_ft if step_ft > 0 else math.nan
    if not (math.isfinite(n_steps) and n_steps >= 0 and abs(n_steps - round(n_steps)) < 1e-6):
        raise ValueError("step_ft must be positive and divide stop_ft - start_ft into whole steps")
    return np.asarray(np.round(start_ft + step_ft * np.arange(round(n_steps) + 1), 10))


def rate_just_beyond(
    rate: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    radii_ft: ArrayLike,
    *,
    band_ft: float = 1.0,
    n_sub: int = 20,
) -> NDArray[np.float64]:
    """Average of ``rate`` over the band from each radius ``r`` to ``r + band_ft`` (feet).

    The average is the mean of ``rate`` at the midpoints of ``n_sub`` equal slices of the band.
    ``rate`` maps a 1-D array of distances (feet) to make probabilities. It may return extra
    leading axes, one row per shooter for example, and the result keeps them:
    ``(..., *radii_ft.shape)``.
    """
    if not (math.isfinite(band_ft) and band_ft > 0 and n_sub >= 1):
        raise ValueError("band_ft must be positive and finite, and n_sub at least 1")
    offsets = band_ft * (np.arange(n_sub) + 0.5) / n_sub
    d = np.asarray(radii_ft, dtype=np.float64)[..., None] + offsets
    p = np.asarray(rate(d.ravel()), dtype=np.float64)
    return np.asarray(p.reshape(*p.shape[:-1], *d.shape).mean(axis=-1))


def _check_radii(r: NDArray[np.float64]) -> None:
    if r.ndim != 1 or len(r) == 0 or not np.all(np.isfinite(r)) or np.any(np.diff(r) <= 0):
        raise ValueError("radii_ft must be a non-empty 1-D array, finite and strictly increasing")


def line_radius(radii_ft: ArrayLike, value: ArrayLike, target: float) -> float:
    """Smallest radius (feet) whose value is at most ``target`` there and at every larger radius.

    ``value`` holds one value per radius, in the same unit as ``target`` (points per attempt). A
    value within 1e-12 above the target counts as meeting it. With several crossings the result
    is the last one. Returns ``BEYOND`` if the value at the largest radius is above the target.
    A result equal to the first radius means "that radius or closer". Raises ``ValueError`` for
    NaN values, radii that are not strictly increasing, and arrays of different length.
    """
    r = np.asarray(radii_ft, dtype=np.float64)
    v = np.asarray(value, dtype=np.float64)
    if r.ndim != 1 or r.shape != v.shape or len(r) == 0:
        raise ValueError("radii_ft and value must be non-empty 1-D arrays of equal length")
    _check_radii(r)
    if np.any(np.isnan(v)) or math.isnan(target):
        raise ValueError("value and target must not be NaN")
    above = np.flatnonzero(v > target + _VALUE_TOL)
    first = above[-1] + 1 if len(above) else 0
    return float(r[first]) if first < len(r) else BEYOND


def order_percentile(draws: ArrayLike, q: float) -> float:
    """The ``ceil(q * n)``-th smallest of ``n`` draws, or the smallest if that is 0.

    The result is always one of the draws, in their unit, with no interpolation. Infinite draws
    (``BEYOND``) are allowed and rank above every radius. ``q`` is a share from 0 to 1; a share
    within 1e-12 below ``q`` counts as reaching it, so ``q = (1 - 0.95) / 2`` picks the 25th of
    1,000 draws. Raises ``ValueError`` for NaN or -inf draws, no draws, or ``q`` outside [0, 1].
    """
    x = np.asarray(draws, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("draws must be a non-empty 1-D array")
    if np.any(np.isnan(x)):
        raise ValueError("draws must not contain NaN")
    if np.any(np.isneginf(x)):
        raise ValueError("draws must not contain -inf")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    rank = max(1, math.ceil((q - _SHARE_TOL) * len(x)))
    return float(np.sort(x)[rank - 1])


@dataclass(frozen=True)
class LineEstimate:
    """A line's bootstrap summary, in feet; infinity means beyond the range searched.

    ``low_ft`` and ``high_ft`` bound the percentile interval and ``share_beyond`` is the
    fraction of draws with no line in the range. ``placed_ft`` is where the line goes: the
    median, or the farthest radius searched if the median is infinite. In that case
    ``at_least`` is True and the line is reported as "at least this far". A line equal to the
    first radius searched means "that radius or closer".
    """

    median_ft: float
    low_ft: float
    high_ft: float
    share_beyond: float
    placed_ft: float
    at_least: bool


def summarize_line(draws_ft: ArrayLike, *, max_line_ft: float, level: float = 0.95) -> LineEstimate:
    """Median, percentile interval and placement of a line from its bootstrap draws.

    ``draws_ft`` holds one ``line_radius`` result per draw, in feet or ``BEYOND``.
    ``max_line_ft`` is the farthest radius searched, in feet. ``level`` is the interval's
    coverage, a fraction. Every draw counts; see ``order_percentile`` for the rule and the draws
    it rejects. Also raises ``ValueError`` if ``max_line_ft`` is NaN or a finite draw is more
    than 1e-9 ft beyond it, which means the draws come from a search with another limit.
    """
    draws = np.asarray(draws_ft, dtype=np.float64)
    median = order_percentile(draws, 0.5)
    if math.isnan(max_line_ft):
        raise ValueError("max_line_ft must not be NaN")
    if np.any(draws[np.isfinite(draws)] > max_line_ft + _LIMIT_TOL_FT):
        raise ValueError("draws_ft has a line beyond max_line_ft")
    at_least = math.isinf(median)
    return LineEstimate(
        median_ft=median,
        low_ft=order_percentile(draws, (1.0 - level) / 2.0),
        high_ft=order_percentile(draws, (1.0 + level) / 2.0),
        share_beyond=float(np.mean(np.isinf(draws))),
        placed_ft=float(max_line_ft) if at_least else median,
        at_least=at_least,
    )


@dataclass(frozen=True)
class ShooterCurves:
    """Make rates of the reference shooters, one row per entry of ``quantiles``.

    With Q quantiles and R radii: ``radii_ft`` (R,) is in feet. ``intercept`` (Q,) is the
    shooter's player intercept in log-odds, NaN when the fit has player slopes. ``rate`` (Q, R)
    is the mean make probability from each radius to 1 ft beyond it, above the break. ``e_ref``
    (Q,) is the shooter's expected points per three-point attempt. ``rate_at_base`` (Q,) is the
    make probability at the base distance, above the break.
    """

    radii_ft: NDArray[np.float64]
    quantiles: tuple[float, ...]
    intercept: NDArray[np.float64]
    rate: NDArray[np.float64]
    e_ref: NDArray[np.float64]
    rate_at_base: NDArray[np.float64]


def shooter_curves(
    fit: AdjustedFit,
    design: AdjustedDesign,
    *,
    radii_ft: ArrayLike,
    quantiles: Sequence[float] = (0.5, 0.9),
    weight: ArrayLike | None = None,
    base_ft: float = BASE_FT,
) -> ShooterCurves:
    """Make-rate curves and benchmark value of the reference shooters.

    ``design`` holds the fitted shots and ``weight`` counts each shot that many times (default
    1), as in ``AdjustedDesign.fit``. A player's attempts are the sum of their shots' weights;
    players with no weight are never the reference shooter. ``radii_ft`` and ``base_ft`` are in
    feet. Rates past the fit's last knot are extrapolated.

    Without player slopes (``fit.sd_slope == 0``) a reference shooter is an attempt-weighted
    quantile of the player intercepts. ``e_ref`` is 3 times the weighted mean of that shooter's
    modeled rate over all shot locations, corners included.

    With player slopes there is no single reference player. Each entry of ``rate`` and
    ``rate_at_base`` is the attempt-weighted quantile, over players, of their own rate at that
    distance. ``e_ref`` is 3 times the attempt-weighted quantile of each player's average
    modeled rate over all shot locations. That average uses a histogram of the locations in
    0.25 ft bins of distance, split by corner, with the rate taken at each bin's weighted mean
    distance.
    """
    if fit.knots_ft != design.knots_ft or len(fit.player_intercept) != design.n_players:
        raise ValueError("fit and design must have the same knots and players")
    radii = np.array(radii_ft, dtype=np.float64)
    if radii.ndim != 1:
        raise ValueError("radii_ft must be a 1-D array")
    w = np.ones(design.n) if weight is None else np.asarray(weight, dtype=np.float64)
    if w.shape != (design.n,) or not np.all(np.isfinite(w) & (w >= 0)) or not w.sum() > 0:
        raise ValueError(f"weight must hold {design.n} finite, non-negative values, not all zero")
    qs = tuple(float(q) for q in quantiles)
    attempts = np.bincount(design.player, weights=w, minlength=design.n_players)
    sloped = fit.sd_slope > 0

    # One row per shooter: the reference shooters, or with slopes every player with attempts.
    if sloped:
        shoots = attempts > 0
        intercept = fit.player_intercept[shoots]
        slope = fit.player_slope[shoots]
        distance, corner, shots = _location_histogram(design, w)
    else:
        intercept = np.array([reference_intercept(fit, attempts, q) for q in qs])
        slope = np.zeros(len(qs))
        distance, corner, shots = design.distance_ft, design.corner, w

    def rate_at(d: NDArray[np.float64], c: ArrayLike = False) -> NDArray[np.float64]:
        return fit.make_rate(d, intercept=intercept[:, None], slope=slope[:, None], corner=c)

    rate = rate_just_beyond(rate_at, radii)
    at_base = rate_at(np.array([base_ft]))
    average = (rate_at(distance, corner) @ shots / shots.sum())[:, None]
    if sloped:
        rate, at_base, average = (
            np.array([[weighted_quantile(col, attempts[shoots], q) for col in x.T] for q in qs])
            for x in (rate, at_base, average)
        )
    return ShooterCurves(
        radii_ft=radii,
        quantiles=qs,
        intercept=np.full(len(qs), np.nan) if sloped else intercept,
        rate=rate,
        e_ref=3.0 * average[:, 0],
        rate_at_base=at_base[:, 0],
    )


def _location_histogram(
    design: AdjustedDesign, weight: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    """Shot locations in 0.25 ft bins, split by corner, leaving out bins with no weight.

    Returns each bin's weighted mean distance (feet), its corner flag and its total weight.
    """
    cell = 2 * (design.distance_ft / _LOCATION_BIN_FT).astype(np.int64) + design.corner
    total = np.asarray(np.bincount(cell, weights=weight), dtype=np.float64)
    used = np.flatnonzero(total)
    distance = np.bincount(cell, weights=weight * design.distance_ft)[used] / total[used]
    return distance, used % 2 == 1, total[used]


@dataclass(frozen=True)
class CalibrationDraws:
    """Reference-shooter curves and fitted coefficients of every bootstrap draw.

    With B draws, Q quantiles, R radii and p shared coefficients: ``radii_ft`` (R,) is in feet.
    ``rate`` (B, Q, R), ``e_ref`` (B, Q) and ``rate_at_base`` (B, Q) are the ``ShooterCurves``
    fields of each draw: mean make probability over the 1 ft beyond each radius, points per
    attempt, and make probability at the base distance. ``beta`` (B, p) and
    ``player_intercept`` (B, n_players) are the ``AdjustedFit`` fields, on the log-odds scale.
    Player slopes are not kept.
    """

    radii_ft: NDArray[np.float64]
    quantiles: tuple[float, ...]
    rate: NDArray[np.float64]
    e_ref: NDArray[np.float64]
    rate_at_base: NDArray[np.float64]
    beta: NDArray[np.float64]
    player_intercept: NDArray[np.float64]

    def line_draws(self, *, alpha: float, quantile: float, points: int = 4) -> NDArray[np.float64]:
        """Line radius of each draw, in feet or ``BEYOND``: shape (B,).

        Applies ``line_radius`` to ``points`` times the make rate, against ``alpha`` times the
        same draw's ``e_ref``. ``alpha`` is a fraction and ``quantile`` picks the reference
        shooter. Raises ``ValueError`` if ``quantile`` is not one of ``quantiles``.
        """
        if quantile not in self.quantiles:
            raise ValueError(f"quantile {quantile} was not computed; choose from {self.quantiles}")
        q = self.quantiles.index(quantile)
        pairs = zip(points * self.rate[:, q], alpha * self.e_ref[:, q], strict=True)
        return np.array([line_radius(self.radii_ft, value, target) for value, target in pairs])


def bootstrap_calibration(
    design: AdjustedDesign,
    made: ArrayLike,
    cluster: ArrayLike,
    *,
    sd: float,
    sd_slope: float = 0.0,
    radii_ft: ArrayLike,
    quantiles: Sequence[float] = (0.5, 0.9),
    n_boot: int,
    seed: int,
    base_ft: float = BASE_FT,
) -> CalibrationDraws:
    """Refit the model and recompute the reference shooters on ``n_boot`` cluster resamples.

    ``made`` (0/1) and ``cluster`` hold one entry per shot of ``design``. ``cluster`` is the
    label resampled as a whole: the game in the main run, the player in sensitivity run 1. Each
    draw picks as many clusters as there are, with replacement, and counts each shot as often
    as its cluster was picked, both in ``AdjustedDesign.fit`` and in ``shooter_curves``. The
    penalties ``sd`` (log-odds) and ``sd_slope`` (log-odds per ft) stay fixed. ``radii_ft`` and
    ``base_ft`` are in feet. See ``CalibrationDraws`` for the results and their units.

    When players are resampled, a player picked k times keeps one intercept, fit to their shots
    counted k times. A player not picked has intercept 0 and is never the reference shooter.

    Read only the median shooter from a player-resampled run. A player picked k times is shrunk
    less than in the full-data fit and counts k times in the quantile, so the draws put an upper
    quantile's ``e_ref`` and ``rate`` too high. Resampling games shifts them the same way for
    another reason: it adds noise to every player's intercept, which widens their spread. On
    four synthetic data sets of the real size, either kind of cluster raised ``e_ref`` by 0.012
    to 0.022 points for the 0.9 quantile and changed it by less than 0.002 for the median. Two
    more data sets moved the median's by up to 0.0026.
    With games, the 95% interval of the 0.9 quantile's ``e_ref`` missed the full-data value,
    while its median line moved by at most 0.05 ft because ``rate`` and ``e_ref`` shift together.

    Weights are drawn one resample at a time from ``numpy.random.default_rng(seed)``. The same
    inputs and ``seed`` give the same draws, and a run with a larger ``n_boot`` starts with the
    draws of a smaller one. If a draw's fit raises, the run stops with that error and the number
    of the draw, counted from 0; leaving the draw out would bias the share of lines beyond the
    range. Raises ``ValueError`` before any fit if ``cluster`` does not hold one label per shot,
    if ``n_boot`` is less than 1, or if ``radii_ft`` is empty, not finite or not strictly
    increasing.
    """
    labels = np.asarray(cluster)
    if labels.shape != (design.n,):
        raise ValueError(f"cluster must hold {design.n} labels, one per shot")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    _check_radii(np.asarray(radii_ft, dtype=np.float64))
    distinct, code = np.unique(labels, return_inverse=True)
    share = np.full(len(distinct), 1.0 / len(distinct))
    full = design.fit(made, sd=sd, sd_slope=sd_slope)
    rng = np.random.default_rng(seed)

    fits: list[AdjustedFit] = []
    curves: list[ShooterCurves] = []
    for draw in range(n_boot):
        times_picked = rng.multinomial(len(distinct), share).astype(np.float64)
        weight = times_picked[code]
        try:
            fit = design.fit(made, sd=sd, sd_slope=sd_slope, weight=weight, start=full)
        except (RuntimeError, ValueError) as err:
            raise type(err)(f"bootstrap draw {draw} failed: {err}") from err
        fits.append(fit)
        curves.append(
            shooter_curves(
                fit,
                design,
                radii_ft=radii_ft,
                quantiles=quantiles,
                weight=weight,
                base_ft=base_ft,
            )
        )
    return CalibrationDraws(
        radii_ft=curves[0].radii_ft,
        quantiles=curves[0].quantiles,
        rate=np.stack([c.rate for c in curves]),
        e_ref=np.stack([c.e_ref for c in curves]),
        rate_at_base=np.stack([c.rate_at_base for c in curves]),
        beta=np.stack([f.beta for f in fits]),
        player_intercept=np.stack([f.player_intercept for f in fits]),
    )


def required_rate(e_ref: ArrayLike, *, alpha: float, points: int) -> NDArray[np.float64]:
    """Make probability at which a ``points``-point shot is worth ``alpha * e_ref``.

    ``e_ref`` is in points per attempt and ``alpha`` is a fraction. The result has the shape of
    ``e_ref``.
    """
    return np.asarray(alpha * np.asarray(e_ref, dtype=np.float64) / points)


def accuracy_margin(
    rate: ArrayLike, e_ref: ArrayLike, *, alpha: float, points: int = 4
) -> NDArray[np.float64]:
    """Modeled make rate minus the required rate, in percentage points.

    ``rate`` is a make probability and ``e_ref`` is in points per attempt; ``required_rate``
    gives the rate subtracted. A positive margin is how far shooters could fall short of the
    model before the shot is worth ``alpha * e_ref``. ``e_ref`` is a scalar, has the shape of
    ``rate``, or has that shape without the last axis, which is how ``ShooterCurves`` holds one
    ``e_ref`` per row of rates. Any other shape raises ``ValueError``.
    """
    p = np.asarray(rate, dtype=np.float64)
    need = required_rate(e_ref, alpha=alpha, points=points)
    if need.ndim > 0 and need.shape != p.shape:
        if need.shape != p.shape[:-1]:
            raise ValueError("e_ref must be a scalar or match rate, with or without its last axis")
        need = need[..., None]
    return np.asarray(100.0 * (p - need))
