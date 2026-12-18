"""Hold-out scores, reliability by distance band and the recovery check.

Implements "Hold-out check" and "Recovery check" of Amendment 1 in
``experiments/multi_point/preregistration.md``. Distances are in feet from the rim center and
rates are probabilities. Intervals are 95% order-statistic intervals (``order_percentile``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hoopopt.shots.adjusted import AdjustedDesign, AdjustedFit
from hoopopt.shots.calibration import accuracy_margin, order_percentile, shooter_curves

_LOW, _HIGH = 0.025, 0.975


def _checked_outcomes(made: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.float64]:
    y = np.asarray(made, dtype=np.float64)
    if y.shape != shape or not np.all((y == 0) | (y == 1)):
        raise ValueError(f"made must hold one 0 or 1 per shot, in an array of shape {shape}")
    return y


def log_loss(p: ArrayLike, made: ArrayLike) -> NDArray[np.float64]:
    """Log loss of each shot, in nats: ``-log(p)`` for a make and ``-log(1 - p)`` for a miss.

    ``p`` is the predicted make probability and ``made`` is 0 or 1, in arrays of one shape.
    Raises ``ValueError`` if any ``p`` is outside (0, 1). Rates of exactly 0 and 1 are refused
    because one wrong shot would make the loss infinite.
    """
    q = np.asarray(p, dtype=np.float64)
    y = _checked_outcomes(made, q.shape)
    if not np.all((q > 0) & (q < 1)):
        raise ValueError("p must be strictly between 0 and 1")
    return np.asarray(-np.where(y == 1, np.log(q), np.log1p(-q)))


def brier(p: ArrayLike, made: ArrayLike) -> NDArray[np.float64]:
    """Brier score of each shot: ``(p - made) ** 2``, from 0 (best) to 1.

    ``p`` is the predicted make probability, from 0 to 1, and ``made`` is 0 or 1, in arrays of
    one shape.
    """
    q = np.asarray(p, dtype=np.float64)
    y = _checked_outcomes(made, q.shape)
    if not np.all((q >= 0) & (q <= 1)):
        raise ValueError("p must be from 0 to 1")
    return np.asarray((q - y) ** 2)


@dataclass(frozen=True)
class Interval:
    """An estimate with the bounds of its 95% percentile interval, all in the same unit."""

    estimate: float
    low: float
    high: float


def paired_difference(
    loss_a: ArrayLike, loss_b: ArrayLike, cluster: ArrayLike, *, n_boot: int, seed: int
) -> Interval:
    """Mean of ``loss_a - loss_b`` over shots, with an interval from resampling clusters.

    ``loss_a`` and ``loss_b`` hold the losses of two models on the same shots, in one unit,
    which is also the unit of the result. A negative value means that model a is better.
    ``cluster`` is the label resampled as a whole, the game in the hold-out check. Each of the
    ``n_boot`` draws picks as many clusters as there are, with replacement, counts each shot as
    often as its cluster was picked, and takes the weighted mean difference over shots. The same
    ``seed`` gives the same interval.
    """
    a, b = np.asarray(loss_a, dtype=np.float64), np.asarray(loss_b, dtype=np.float64)
    labels = np.asarray(cluster)
    if a.ndim != 1 or len(a) == 0 or not (a.shape == b.shape == labels.shape):
        raise ValueError("loss_a, loss_b and cluster must be non-empty 1-D arrays of equal length")
    if not np.all(np.isfinite(a) & np.isfinite(b)):
        raise ValueError("loss_a and loss_b must be finite")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    difference = a - b
    distinct, code = np.unique(labels, return_inverse=True)
    n_clusters = len(distinct)
    total = np.bincount(code, weights=difference, minlength=n_clusters)
    shots = np.bincount(code, minlength=n_clusters)
    share = np.full(n_clusters, 1.0 / n_clusters)
    times_picked = np.random.default_rng(seed).multinomial(n_clusters, share, size=n_boot)
    draws = (times_picked @ total) / (times_picked @ shots)
    return Interval(
        estimate=float(difference.mean()),
        low=order_percentile(draws, _LOW),
        high=order_percentile(draws, _HIGH),
    )


@dataclass(frozen=True)
class BandCheck:
    """Observed and predicted makes of the shots from ``low_ft`` up to, but excluding, ``high_ft``.

    ``attempts`` and ``observed`` count the band's shots and makes. ``expected`` is the mean
    over draws of the summed make rates, in makes. ``predicted_low`` and ``predicted_high``
    bound the 95% predictive interval of the number of makes, and ``inside`` says whether
    ``observed`` is in it, bounds included.
    """

    low_ft: float
    high_ft: float
    attempts: int
    observed: int
    expected: float
    predicted_low: int
    predicted_high: int
    inside: bool


def band_reliability(
    distance_ft: ArrayLike,
    made: ArrayLike,
    p_draws: Iterable[NDArray[np.float64]],
    *,
    bands_ft: Sequence[tuple[float, float]],
    seed: int,
) -> list[BandCheck]:
    """Compare the makes in each distance band with a 95% predictive interval.

    ``distance_ft`` (feet) and ``made`` (0/1) hold one entry per shot. Each item of ``p_draws``
    holds every shot's make probability under one bootstrap draw; the items are read once, one
    at a time, so a generator works. For each draw, one make or miss per shot is simulated from
    that draw's rates and summed per band. The interval therefore covers both the spread of the
    draws and make/miss chance.

    ``bands_ft`` lists ``(low, high)`` pairs in feet. A band includes ``low`` and excludes
    ``high``. Shots outside every band are ignored. Results come in the order of ``bands_ft``,
    and the same ``seed`` gives the same results. Raises ``ValueError`` for a band with no
    shots, for no draws, and for a draw that does not hold one probability per shot.
    """
    d = np.asarray(distance_ft, dtype=np.float64)
    if d.ndim != 1 or not np.all(np.isfinite(d)):
        raise ValueError("distance_ft must be a 1-D array of finite values")
    y = _checked_outcomes(made, d.shape)
    members = [np.flatnonzero((d >= low) & (d < high)) for low, high in bands_ft]
    for (low, high), shots in zip(bands_ft, members, strict=True):
        if len(shots) == 0:
            raise ValueError(f"no shots in the band [{low:g}, {high:g}) ft")

    rng = np.random.default_rng(seed)
    expected: list[list[float]] = []
    simulated: list[list[int]] = []
    for draw, rates in enumerate(p_draws):
        p = np.asarray(rates, dtype=np.float64)
        if p.shape != d.shape or not np.all((p >= 0) & (p <= 1)):
            raise ValueError(f"draw {draw} of p_draws must hold {len(d)} probabilities")
        makes = rng.random(len(d)) < p
        expected.append([float(p[shots].sum()) for shots in members])
        simulated.append([int(makes[shots].sum()) for shots in members])
    if not simulated:
        raise ValueError("p_draws must hold at least one draw")

    checks = []
    for k, ((low, high), shots) in enumerate(zip(bands_ft, members, strict=True)):
        counts = [row[k] for row in simulated]
        observed = int(y[shots].sum())
        predicted_low = int(order_percentile(counts, _LOW))
        predicted_high = int(order_percentile(counts, _HIGH))
        checks.append(
            BandCheck(
                low_ft=float(low),
                high_ft=float(high),
                attempts=len(shots),
                observed=observed,
                expected=float(np.mean([row[k] for row in expected])),
                predicted_low=predicted_low,
                predicted_high=predicted_high,
                inside=predicted_low <= observed <= predicted_high,
            )
        )
    return checks


@dataclass(frozen=True)
class RecoveryBias:
    """Refit value minus true value, averaged over simulations.

    With R radii and A alphas: ``radii_ft`` (R,) is in feet. ``rate`` (R,) is the bias of the
    reference shooter's mean make probability over the 1 ft beyond each radius. ``e_ref`` is the
    bias of that shooter's benchmark, in points per attempt. ``margin`` (A, R) is the bias of the
    four-point accuracy margin, in percentage points. ``rate_se`` (R,) and ``margin_se`` (A, R)
    are the Monte Carlo standard errors of ``rate`` and ``margin``, in the same units.
    """

    radii_ft: NDArray[np.float64]
    alphas: tuple[float, ...]
    rate: NDArray[np.float64]
    rate_se: NDArray[np.float64]
    e_ref: float
    margin: NDArray[np.float64]
    margin_se: NDArray[np.float64]


def recovery_bias(
    design: AdjustedDesign,
    fit: AdjustedFit,
    *,
    radii_ft: ArrayLike,
    alphas: Sequence[float] = (0.9, 1.0),
    quantile: float = 0.5,
    n_sim: int = 200,
    seed: int,
) -> RecoveryBias:
    """How far a refit lands from the truth when ``fit`` describes the shooters.

    ``design`` holds the fitted shots and ``fit`` is the model fit to them. Each of the ``n_sim``
    simulations keeps the shots' locations and players and treats the spline and corner terms of
    ``fit`` as true. A player's true intercept (log-odds) is the fitted one plus a normal draw
    with variance ``1 / (sum of p * (1 - p) over the player's shots + 1 / fit.sd**2)``, which
    restores the spread that shrinkage removes. The true intercepts are redrawn in every
    simulation. One make or miss per shot is then drawn from the true rates, and the model is
    refit with ``fit.sd``.

    ``shooter_curves`` and ``accuracy_margin`` are applied to the true and to the refit
    coefficients alike, so each has its own reference shooter at ``quantile`` of the
    attempt-weighted intercepts. ``radii_ft`` is in feet and ``alphas`` are fractions. See
    ``RecoveryBias`` for the results and their units.

    The same ``seed`` gives the same result. If a refit raises, the run stops with that error and
    the number of the simulation, counted from 0. Raises ``ValueError`` if ``fit`` has player
    slopes or ``n_sim`` is under 2, which leaves the standard errors undefined.
    """
    if fit.sd_slope > 0:
        raise ValueError("recovery_bias needs a fit without player slopes")
    if n_sim < 2:
        raise ValueError("n_sim must be at least 2")
    if len(fit.player_intercept) != design.n_players or fit.knots_ft != design.knots_ft:
        raise ValueError("fit and design must have the same knots and players")

    def rates(f: AdjustedFit) -> NDArray[np.float64]:
        return f.predict(design.distance_ft, design.corner, design.player)

    def summary(f: AdjustedFit) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]:
        """Rate (R,), e_ref and margin (A, R) of the reference shooter of ``f``."""
        curves = shooter_curves(f, design, radii_ft=radii_ft, quantiles=(quantile,))
        margin = [accuracy_margin(curves.rate[0], curves.e_ref[0], alpha=a) for a in alphas]
        return curves.rate[0], float(curves.e_ref[0]), np.stack(margin)

    p = rates(fit)
    information = np.bincount(design.player, weights=p * (1.0 - p), minlength=design.n_players)
    spread = 1.0 / np.sqrt(information + 1.0 / fit.sd**2)
    rng = np.random.default_rng(seed)

    rate, e_ref, margin = [], [], []
    for sim in range(n_sim):
        intercept = fit.player_intercept + spread * rng.standard_normal(design.n_players)
        truth = replace(fit, player_intercept=intercept)
        made = rng.random(design.n) < rates(truth)
        true_rate, true_e_ref, true_margin = summary(truth)
        try:
            refit = design.fit(made, sd=fit.sd, start=fit)
        except (RuntimeError, ValueError) as err:
            raise type(err)(f"recovery simulation {sim} failed: {err}") from err
        refit_rate, refit_e_ref, refit_margin = summary(refit)
        rate.append(refit_rate - true_rate)
        e_ref.append(refit_e_ref - true_e_ref)
        margin.append(refit_margin - true_margin)

    def standard_error(errors: list[NDArray[np.float64]]) -> NDArray[np.float64]:
        return np.asarray(np.std(errors, axis=0, ddof=1) / np.sqrt(n_sim))

    return RecoveryBias(
        radii_ft=np.array(radii_ft, dtype=np.float64),
        alphas=tuple(float(a) for a in alphas),
        rate=np.mean(rate, axis=0),
        rate_se=standard_error(rate),
        e_ref=float(np.mean(e_ref)),
        margin=np.mean(margin, axis=0),
        margin_se=standard_error(margin),
    )
