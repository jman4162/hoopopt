"""Player-adjusted make-rate model for three-point attempts.

``logit P(make) = intercept + s(distance) + corner + player``, where ``s`` is a natural cubic
spline in shot distance and ``player`` is one intercept per player, shrunk toward zero by a
normal penalty. A distance slope per player can be added, shrunk the same way. Distances are
in feet from the rim center, coefficients are on the log-odds scale and rates are
probabilities.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit

ARC_FT = 23.75
CORNER_BREAK_Y_FT = math.sqrt(23.75**2 - 22.0**2)
DEFAULT_KNOTS_FT = (23.75, 25.5, 27.5, 30.0, 34.0)
SLOPE_CENTER_FT = 27.0
SD_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5)  # player intercept sd, log-odds
SD_SLOPE_GRID = (0.0, 0.01, 0.02, 0.03, 0.05)  # player slope sd, log-odds per ft

_RANK_TOL = 1e-10  # smallest eigenvalue, relative to the largest, that counts as determined
_ROUNDING = 1e-12  # relative rise of the objective that is put down to rounding
_MIN_STEP = 2.0**-40
_SHARE_TOL = 1e-12  # a cumulative share this close below q is put down to rounding
_PROB_FLOOR = 1e-15  # held-out probabilities are kept this far from 0 and 1 in the log loss


def _checked_knots(knots: Sequence[float]) -> NDArray[np.float64]:
    k = np.asarray(knots, dtype=np.float64)
    if k.ndim != 1 or len(k) < 2 or not np.all(np.isfinite(k)) or np.any(np.diff(k) <= 0):
        raise ValueError("knots must be at least two finite, strictly increasing values")
    return k


def natural_spline_basis(x: ArrayLike, knots: Sequence[float]) -> NDArray[np.float64]:
    """Natural cubic spline basis at ``x``, both in feet.

    Returns shape ``(*x.shape, len(knots) - 1)``, so ``(n, len(knots) - 1)`` for ``n``
    distances. There is no intercept column. The first column is ``x - knots[0]``, in feet. The
    rest are truncated cubics combined so that every column is linear outside the end knots.
    They are dimensionless: each cubic is divided by the squared distance between the end
    knots and by the distance from its knot to the last one. All columns are 0 at the first
    knot.
    """
    k = _checked_knots(knots)
    t = np.asarray(x, dtype=np.float64)[..., None] - k
    plus = np.maximum(t, 0.0)
    cubes = plus * plus * plus / (k[-1] - k[0]) ** 2
    # Beyond the last knot the cubic terms cancel in d[i], which leaves a quadratic with the same
    # leading coefficient for every i. The difference from the last d is therefore linear there.
    d = (cubes[..., :-1] - cubes[..., -1:]) / (k[-1] - k[:-1])
    curved = d[..., :-1] - d[..., -1:]
    return np.concatenate([t[..., :1], curved], axis=-1)


def corner_three(y_ft: ArrayLike) -> NDArray[np.bool_]:
    """Whether a three at height ``y_ft`` (feet from the rim toward half court) is a corner three.

    True at or below ``CORNER_BREAK_Y_FT`` (about 8.95 ft), where the corner line meets the
    arc. The caller passes three-point attempts only; a long two at the same height is also
    True.
    """
    return np.asarray(np.asarray(y_ft, dtype=np.float64) <= CORNER_BREAK_Y_FT, dtype=np.bool_)


def _spline_distance(distance_ft: ArrayLike) -> NDArray[np.float64]:
    """Distance as it enters the model, in feet: anything inside the arc counts as 23.75."""
    d = np.asarray(distance_ft, dtype=np.float64)
    if not np.all(np.isfinite(d)) or np.any(d < 0):
        raise ValueError("distance_ft must be finite and non-negative")
    return np.maximum(d, ARC_FT)


def _player_codes(player: ArrayLike, *, lowest: int, n_players: int) -> NDArray[np.int64]:
    codes = np.asarray(player)
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("player must hold integer codes")
    if np.any(codes < lowest) or np.any(codes >= n_players):
        raise ValueError(f"player codes must be between {lowest} and {n_players - 1}")
    return codes.astype(np.int64)


@dataclass(frozen=True)
class AdjustedFit:
    """Fitted coefficients, on the log-odds scale.

    ``beta`` holds the intercept, one value per spline column and the corner term. ``beta[1]``
    goes with the linear spline column and is in log-odds per ft; every other entry is in
    log-odds. ``player_intercept`` (log-odds) and ``player_slope`` have one value per player;
    the slope is in log-odds per ft about ``SLOPE_CENTER_FT`` and is all zeros when the fit has
    no slopes.
    ``sd`` (log-odds) and ``sd_slope`` (log-odds per ft) are the penalties' standard
    deviations. ``n_iter`` is the number of Newton steps taken.
    """

    knots_ft: tuple[float, ...]
    beta: NDArray[np.float64]
    player_intercept: NDArray[np.float64]
    player_slope: NDArray[np.float64]
    sd: float
    sd_slope: float
    n_iter: int

    def make_rate(
        self,
        distance_ft: ArrayLike,
        *,
        intercept: ArrayLike = 0.0,
        slope: ArrayLike = 0.0,
        corner: ArrayLike = False,
    ) -> NDArray[np.float64]:
        """Modeled make probability at ``distance_ft`` (feet) for a given shooter.

        ``intercept`` (log-odds) and ``slope`` (log-odds per ft about 27 ft) describe the
        shooter; 0 is the center of the player penalty. The arguments broadcast. Distances
        under 23.75 ft are treated as 23.75. Beyond the last knot the curve is linear in
        log-odds, which extrapolates past the fitted range.
        """
        d = _spline_distance(distance_ft)
        eta = self.beta[0] + natural_spline_basis(d, self.knots_ft) @ self.beta[1:-1]
        eta = eta + self.beta[-1] * np.asarray(corner, dtype=bool)
        eta = eta + np.asarray(intercept, dtype=np.float64)
        eta = eta + np.asarray(slope, dtype=np.float64) * (d - SLOPE_CENTER_FT)
        return np.asarray(expit(eta), dtype=np.float64)

    def predict(
        self, distance_ft: ArrayLike, corner: ArrayLike, player: ArrayLike
    ) -> NDArray[np.float64]:
        """Make probability of each shot, given its distance (feet), corner flag and player.

        ``player`` holds the codes used in the fit. Code -1 means the fit never saw the player:
        intercept 0 and slope 0.
        """
        codes = _player_codes(player, lowest=-1, n_players=len(self.player_intercept))
        if not (np.shape(distance_ft) == np.shape(corner) == codes.shape) or codes.ndim != 1:
            raise ValueError("distance_ft, corner and player must be 1-D arrays of equal length")
        # Code -1 indexes the appended zero.
        return self.make_rate(
            distance_ft,
            intercept=np.append(self.player_intercept, 0.0)[codes],
            slope=np.append(self.player_slope, 0.0)[codes],
            corner=corner,
        )


class AdjustedDesign:
    """Shot locations and shooters, prepared once so that many fits can reuse them.

    ``distance_ft`` is in feet, ``corner`` flags corner threes and ``player`` holds integer
    codes from 0 to ``n_players - 1``, one value per shot. A player may have no shots.
    ``knots_ft`` are the spline knots in feet.
    """

    n: int
    n_players: int
    player: NDArray[np.int64]
    distance_ft: NDArray[np.float64]
    corner: NDArray[np.bool_]
    knots_ft: tuple[float, ...]

    def __init__(
        self,
        distance_ft: ArrayLike,
        corner: ArrayLike,
        player: ArrayLike,
        *,
        n_players: int,
        knots_ft: Sequence[float] = DEFAULT_KNOTS_FT,
    ) -> None:
        d = np.array(distance_ft, dtype=np.float64)
        c = np.array(corner, dtype=bool)
        codes = _player_codes(player, lowest=0, n_players=n_players)
        if not (d.shape == c.shape == codes.shape) or d.ndim != 1:
            raise ValueError("distance_ft, corner and player must be 1-D arrays of equal length")
        if len(d) == 0:
            raise ValueError("the design is empty: it needs at least one shot")
        self.n, self.n_players = len(d), n_players
        self.distance_ft, self.corner, self.player = d, c, codes
        self.knots_ft = tuple(float(k) for k in _checked_knots(knots_ft))

        inside = _spline_distance(d)
        # One row per coefficient, so that products over the shots run along contiguous memory.
        x = np.vstack([np.ones(self.n), natural_spline_basis(inside, self.knots_ft).T, c])
        scale = np.sqrt(np.mean(x * x, axis=1))
        self._scale = np.where(scale > 0, scale, 1.0)
        self._x = x / self._scale[:, None]
        # What each player term multiplies: 1 for the intercept, feet past 27 for the slope.
        # Both are combinations of the first two rows of `x`: z = z_from_x @ x.
        self._z = np.vstack([np.ones(self.n), inside - SLOPE_CENTER_FT])
        self._z_from_x = np.zeros((2, len(x)))
        self._z_from_x[0, 0] = 1.0
        self._z_from_x[1, :2] = self.knots_ft[0] - SLOPE_CENTER_FT, self._scale[1]

    def _player_sums(self, rows: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sum each row of per-shot values by player: shape ``(len(rows), n_players)``."""
        return np.stack(
            [np.bincount(self.player, weights=row, minlength=self.n_players) for row in rows]
        )

    def fit(
        self,
        made: ArrayLike,
        *,
        sd: float,
        sd_slope: float = 0.0,
        weight: ArrayLike | None = None,
        start: AdjustedFit | None = None,
        tol: float = 1e-8,
        max_iter: int = 50,
    ) -> AdjustedFit:
        """Penalized maximum likelihood fit to one make (1) or miss (0) per shot.

        Minimizes the weighted negative log-likelihood plus ``sum(u**2) / (2 * sd**2)`` over
        player intercepts ``u`` (log-odds) and ``sum(v**2) / (2 * sd_slope**2)`` over player
        slopes ``v`` (log-odds per ft). ``sd_slope=0`` leaves the slopes out. ``weight`` counts
        each shot that many times (default 1). A player whose shots all have weight 0 gets
        intercept and slope exactly 0. ``start`` is an earlier fit on the same knots and
        players to begin from; it saves steps and leaves the answer unchanged.

        Newton's method stops after the first full step that moves no shot's log-odds by more
        than ``tol``. Raises ``RuntimeError`` if ``max_iter`` steps do not get there, which is
        also what happens when no finite optimum exists (for example, every shot was made).
        Raises ``ValueError`` if the weighted shots do not determine the intercept, spline and
        corner terms.
        """
        if not (math.isfinite(sd) and sd > 0):
            raise ValueError("sd must be positive and finite")
        if not (math.isfinite(sd_slope) and sd_slope >= 0):
            raise ValueError("sd_slope must be non-negative and finite")
        y = np.asarray(made, dtype=np.float64)
        if y.shape != (self.n,) or not np.all((y == 0) | (y == 1)):
            raise ValueError(f"made must hold {self.n} values, each 0 or 1")
        w = np.ones(self.n) if weight is None else np.asarray(weight, dtype=np.float64)
        if w.shape != (self.n,) or not np.all(np.isfinite(w) & (w >= 0)):
            raise ValueError(f"weight must hold {self.n} finite, non-negative values")
        _check_determined((self._x * w) @ self._x.T)

        # Per-player terms: the intercept, and the slope if it is used. `u` and `precision`
        # have one row per term; `z` has the term's value for every shot.
        n_terms = 2 if sd_slope > 0 else 1
        z = self._z[:n_terms]
        precision = np.array([sd, sd_slope][:n_terms])[:, None] ** -2.0
        gamma = np.zeros(len(self._x))
        u = np.zeros((n_terms, self.n_players))
        if start is not None:
            if start.knots_ft != self.knots_ft or len(start.player_intercept) != self.n_players:
                raise ValueError("start must come from a fit with the same knots and players")
            gamma = start.beta * self._scale
            u = np.stack([start.player_intercept, start.player_slope][:n_terms])
            u = np.where(self._player_sums(w[None])[0] > 0, u, 0.0)

        def log_odds(g: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(g @ self._x + np.sum(v[:, self.player] * z, axis=0))

        wy = w * y

        def objective(e: NDArray[np.float64], v: NDArray[np.float64]) -> float:
            # log(1 + exp(e)) = -log(expit(-e)), which takes about half the time of logaddexp.
            # It overflows to inf past e = 745; the step that led there is then halved.
            with np.errstate(divide="ignore", invalid="ignore"):
                loss = -(w @ np.log(expit(-e))) - wy @ e
            return float(loss + 0.5 * np.sum(precision * v * v))

        eta = log_odds(gamma, u)
        value = objective(eta, u)
        for n_iter in range(1, max_iter + 1):
            d_gamma, d_u = self._newton_step(eta, u, w, wy, precision)
            d_eta = log_odds(d_gamma, d_u)
            if np.max(np.abs(d_eta)) <= tol:
                return AdjustedFit(
                    knots_ft=self.knots_ft,
                    beta=(gamma + d_gamma) / self._scale,
                    player_intercept=u[0] + d_u[0],
                    player_slope=u[1] + d_u[1] if n_terms == 2 else np.zeros(self.n_players),
                    sd=float(sd),
                    sd_slope=float(sd_slope),
                    n_iter=n_iter,
                )
            step, limit = 1.0, value + _ROUNDING * (1.0 + abs(value))
            value = objective(eta + d_eta, u + d_u)
            while not value <= limit and step > _MIN_STEP:
                step /= 2.0
                value = objective(eta + step * d_eta, u + step * d_u)
            if not value <= limit:
                raise RuntimeError("the fit did not converge: no step lowers the objective")
            gamma, u, eta = gamma + step * d_gamma, u + step * d_u, eta + step * d_eta
        raise RuntimeError(f"the fit did not converge in {max_iter} Newton steps")

    def _newton_step(
        self,
        eta: NDArray[np.float64],
        u: NDArray[np.float64],
        w: NDArray[np.float64],
        wy: NDArray[np.float64],
        precision: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Newton step for the shared coefficients (scaled) and the player terms.

        The player block of the Hessian is one small matrix per player, so it is eliminated
        first, which leaves a dense system the size of the shared coefficients.
        """
        x, z, z_from_x = self._x, self._z[: len(u)], self._z_from_x[: len(u)]
        p = expit(eta)
        residual = w * p - wy
        x_h = x * (w * p * (1.0 - p))
        shared = x_h @ x.T
        grad_shared = x @ residual
        grad_player = self._player_sums(residual * z) + precision * u

        # cross: (players, terms, coefficients); player_block: (players, terms, terms)
        sums = [self._player_sums(x_h), *(self._player_sums(x_h * row) for row in z[1:])]
        cross = np.stack(sums).transpose(2, 0, 1)
        player_block = cross @ z_from_x.T + np.diag(precision[:, 0])
        solved = np.linalg.solve(player_block, np.dstack([cross, grad_player.T]))
        solved_cross, solved_grad = solved[:, :, :-1], solved[:, :, -1]
        reduced = shared - np.tensordot(cross, solved_cross, axes=([0, 1], [0, 1]))
        reduced_grad = grad_shared - np.tensordot(cross, solved_grad, axes=([0, 1], [0, 1]))
        try:
            d_shared = -np.linalg.solve(reduced, reduced_grad)
        except np.linalg.LinAlgError as err:
            raise RuntimeError("the fit did not converge: the Newton system is singular") from err
        return d_shared, -(solved_grad + solved_cross @ d_shared).T


def _check_determined(gram: NDArray[np.float64]) -> None:
    """Raise ``ValueError`` if a weighted Gram matrix of the shared columns is singular."""
    size = np.sqrt(np.diag(gram))
    if np.all(size > 0):
        eig = np.linalg.eigvalsh(gram / np.outer(size, size))
        if eig[0] > _RANK_TOL * eig[-1]:
            return
    raise ValueError("the weighted shots do not determine the intercept, spline and corner terms")


def game_folds(game: ArrayLike, *, n_folds: int, seed: int) -> NDArray[np.int64]:
    """Cross-validation fold, from 0 to ``n_folds - 1``, of each shot; games are never split.

    ``game`` holds one label per shot (integers or strings). The distinct games are sorted,
    permuted by ``numpy.random.default_rng(seed)`` and dealt round-robin, so fold sizes differ
    by at most one game. Reordering the rows does not change a game's fold.
    """
    labels = np.asarray(game)
    if labels.ndim != 1:
        raise ValueError("game must be a 1-D array with one label per shot")
    games, inverse = np.unique(labels, return_inverse=True)
    if not 2 <= n_folds <= len(games):
        raise ValueError(f"n_folds must be between 2 and the number of games ({len(games)})")
    fold_of_game = np.empty(len(games), dtype=np.int64)
    fold_of_game[np.random.default_rng(seed).permutation(len(games))] = np.arange(len(games))
    return np.asarray((fold_of_game % n_folds)[inverse.reshape(-1)], dtype=np.int64)


@dataclass(frozen=True)
class CvResult:
    """Outcome of a cross-validated choice of one shrinkage standard deviation.

    ``best`` is the grid value with the lowest pooled held-out log loss, the smallest value
    among exact ties. ``grid`` is the values tried, in the order given. ``log_loss`` is, for
    each, the sum of held-out log losses (natural log) over all folds divided by the number
    of shots.
    """

    best: float
    grid: tuple[float, ...]
    log_loss: tuple[float, ...]


def _pooled_log_loss(
    design: AdjustedDesign,
    made: NDArray[np.bool_],
    folds: NDArray[np.int64],
    *,
    sd: float,
    sd_slope: float,
) -> float:
    """Held-out log loss per shot (nats), pooled over folds; every shot counts once."""
    y = made.astype(np.float64)
    total = 0.0
    for k in range(int(np.max(folds)) + 1):
        held = folds == k
        fit = design.fit(y, sd=sd, sd_slope=sd_slope, weight=(~held).astype(np.float64))
        # A player with no weight in the fitting folds has intercept and slope 0 in `fit`.
        p = fit.predict(design.distance_ft[held], design.corner[held], design.player[held])
        p = np.clip(p, _PROB_FLOOR, 1.0 - _PROB_FLOOR)
        total -= float(np.sum(np.where(made[held], np.log(p), np.log1p(-p))))
    return total / design.n


def _cross_validate(
    distance_ft: ArrayLike,
    corner: ArrayLike,
    made: ArrayLike,
    player: ArrayLike,
    game: ArrayLike,
    *,
    n_players: int,
    knots_ft: Sequence[float],
    grid: Sequence[float],
    n_folds: int,
    seed: int,
    sds_for: Callable[[float], tuple[float, float]],
    what: str,
) -> CvResult:
    values = tuple(float(v) for v in grid)
    if not values:
        raise ValueError("grid must not be empty")
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"grid values ({what}) must be finite")
    design = AdjustedDesign(distance_ft, corner, player, n_players=n_players, knots_ft=knots_ft)
    y = np.asarray(made)
    labels = np.asarray(game)
    if y.shape != (design.n,) or labels.shape != (design.n,):
        raise ValueError("distance_ft, corner, made, player and game must have equal length")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("made must hold only 0 or 1")
    folds = game_folds(labels, n_folds=n_folds, seed=seed)
    losses = []
    for v in values:
        sd, sd_slope = sds_for(v)
        losses.append(_pooled_log_loss(design, y.astype(bool), folds, sd=sd, sd_slope=sd_slope))
    best = min(zip(losses, values, strict=True))[1]
    return CvResult(best=best, grid=values, log_loss=tuple(losses))


def choose_sd(
    distance_ft: ArrayLike,
    corner: ArrayLike,
    made: ArrayLike,
    player: ArrayLike,
    game: ArrayLike,
    *,
    n_players: int,
    knots_ft: Sequence[float] = DEFAULT_KNOTS_FT,
    grid: Sequence[float] = SD_GRID,
    n_folds: int = 5,
    seed: int,
) -> CvResult:
    """Player-intercept standard deviation (log-odds) with the lowest cross-validated log loss.

    One entry per shot: ``distance_ft`` in feet, ``corner`` flag, ``made`` (0/1), ``player``
    code from 0 to ``n_players - 1`` and ``game`` label. Folds are whole games
    (``game_folds``). Each grid value is fit on ``n_folds - 1`` folds with no player slopes and
    scored on the held-out one; a held-out player with no shots in the fitting folds is
    predicted with intercept 0. Ties go to the smaller value. Errors from ``AdjustedDesign.fit``
    (``ValueError`` for undetermined terms, ``RuntimeError`` for separated data) propagate.
    """
    if any(not v > 0 for v in grid):
        raise ValueError("grid values (sd) must be positive")
    return _cross_validate(
        distance_ft,
        corner,
        made,
        player,
        game,
        n_players=n_players,
        knots_ft=knots_ft,
        grid=grid,
        n_folds=n_folds,
        seed=seed,
        sds_for=lambda v: (v, 0.0),
        what="sd",
    )


def choose_sd_slope(
    distance_ft: ArrayLike,
    corner: ArrayLike,
    made: ArrayLike,
    player: ArrayLike,
    game: ArrayLike,
    *,
    n_players: int,
    sd: float,
    knots_ft: Sequence[float] = DEFAULT_KNOTS_FT,
    grid: Sequence[float] = SD_SLOPE_GRID,
    n_folds: int = 5,
    seed: int,
) -> CvResult:
    """Player-slope standard deviation (log-odds per ft) with the lowest cross-validated loss.

    Same inputs and rules as ``choose_sd``, with the intercept standard deviation ``sd``
    (log-odds) held fixed. A grid value of 0 means no slopes. A held-out player with no shots
    in the fitting folds is predicted with intercept 0 and slope 0.
    """
    if any(not v >= 0 for v in grid):
        raise ValueError("grid values (sd_slope) must be non-negative")
    return _cross_validate(
        distance_ft,
        corner,
        made,
        player,
        game,
        n_players=n_players,
        knots_ft=knots_ft,
        grid=grid,
        n_folds=n_folds,
        seed=seed,
        sds_for=lambda v: (sd, v),
        what="sd_slope",
    )


def weighted_quantile(values: ArrayLike, weights: ArrayLike, q: float) -> float:
    """Smallest value whose cumulative weight share is at least ``q``.

    ``values`` and ``weights`` have the same length and the same unit as the caller's data
    (log-odds for player intercepts, attempts for weights). Values with zero weight are never
    returned. A share within 1e-12 below ``q`` counts as reaching it, so ten weights of 0.1 at
    ``q = 0.3`` return the third value. Raises ``ValueError`` for NaN values, negative or
    non-finite weights, weights that sum to zero, or ``q`` outside (0, 1].
    """
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.ndim != 1 or v.shape != w.shape:
        raise ValueError("values and weights must be 1-D arrays of the same length")
    if np.any(np.isnan(v)):
        raise ValueError("values must not contain NaN")
    if not np.all(np.isfinite(w) & (w >= 0)) or not w.sum() > 0:
        raise ValueError("weights must be finite and non-negative, and not all zero")
    if not 0.0 < q <= 1.0:
        raise ValueError("q must be in (0, 1]")
    keep = w > 0
    v, w = v[keep], w[keep]
    order = np.argsort(v, kind="stable")
    cumulative = np.cumsum(w[order])
    share = cumulative / cumulative[-1]
    return float(v[order][np.argmax(share >= q - _SHARE_TOL)])


def reference_intercept(fit: AdjustedFit, attempts: ArrayLike, q: float) -> float:
    """Reference shooter's intercept (log-odds): the ``q`` quantile of the player intercepts.

    Each player is weighted by ``attempts`` (a count per player, in the fit's player order).
    ``q`` = 0.5 gives the median shooter, 0.9 the 90th percentile shooter. See
    ``weighted_quantile`` for the rule.
    """
    return weighted_quantile(fit.player_intercept, attempts, q)
