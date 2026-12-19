"""Tuning of the two look rates and the test of win chances against real games.

Implements "Tuning" and "Test against real games" in Amendment 2 of
``experiments/multi_point/preregistration.md``. Time is in whole seconds left, margins in points
from the offense's side, and predictions, gaps and shares are probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hoopopt.simulation.endgame import SHOT_CLOCK, FoulRule, base_zones, solve
from hoopopt.simulation.rates import ClosePossessions, LateRates

LOOK_GRID = (0.02, 0.04, 0.06, 0.08, 0.12)  # looks per second, for both a2 and a3
PREDICTION_FLOOR = 0.001  # predictions are held in [floor, 1 - floor] in the log loss only
TIME_BINS_S = ((1, 24), (25, 60), (61, 120))  # seconds left at the start, both ends included
MAX_GAP = 0.05  # a solver passes at an average gap and a trailing bias of this size or less
# The mean of products and sums of floats can land a few ulps off an exact 5 points. Without this
# tolerance, a gap of exactly 0.05 could fail on rounding alone.
_PASS_TOLERANCE = 1e-12

_MAX_MARGIN = 8  # points; close possessions start within this margin
_MAX_START_S = 120
_TRAILING_BY = range(-6, 0)  # margins whose cells make the trailing bias


def _floats(name: str, value: ArrayLike) -> NDArray[np.float64]:
    x = np.asarray(value, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    return x


def _check_prediction(predicted: ArrayLike) -> NDArray[np.float64]:
    p = _floats("predicted", predicted)
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("predicted must hold finite probabilities from 0 to 1")
    return p


def _check_possessions(name: str, possessions: ClosePossessions) -> None:
    n = len(possessions.start_s)
    lengths = (possessions.margin, possessions.won, possessions.game, possessions.season)
    if any(len(x) != n for x in lengths):
        raise ValueError(f"{name} must hold arrays of equal length")
    if not np.all((possessions.start_s >= 1) & (possessions.start_s <= _MAX_START_S)):
        raise ValueError(f"{name}.start_s must hold whole seconds from 1 to {_MAX_START_S}")
    if not np.all(np.abs(possessions.margin) <= _MAX_MARGIN):
        raise ValueError(f"{name}.margin must hold points from -{_MAX_MARGIN} to {_MAX_MARGIN}")


def possession_log_loss(
    predicted: ArrayLike, won: ArrayLike, weight: ArrayLike | None = None
) -> float:
    """Weighted mean log loss (nats) of win probabilities against outcomes.

    ``predicted`` is the offense's win chance, from 0 to 1, and ``won`` is 1 or 0 for each
    possession. ``weight`` (default 1 each) is how much each possession counts. Predictions are
    held between ``PREDICTION_FLOOR`` and 1 minus it, so a certain upset costs a finite amount.
    Raises ``ValueError``, naming the input, for unequal lengths, predictions outside [0, 1],
    outcomes other than 0 or 1, weights that are not finite or are negative, or a total weight of
    zero.
    """
    p = _check_prediction(predicted)
    y = _floats("won", won)
    w = np.ones(p.shape) if weight is None else _floats("weight", weight)
    if not (p.shape == y.shape == w.shape):
        raise ValueError("predicted, won and weight must have equal length")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("won must hold only 0 or 1")
    if not np.all(np.isfinite(w) & (w >= 0)):
        raise ValueError("weight must be finite and not negative")
    total = float(w.sum())
    if not total > 0:
        raise ValueError("weight must have a total above zero")
    held = np.clip(p, PREDICTION_FLOOR, 1.0 - PREDICTION_FLOOR)
    loss = -np.where(y == 1, np.log(held), np.log(1.0 - held))
    return float(w @ loss) / total


@dataclass(frozen=True)
class Tuning:
    """The chosen looks per second and the log loss (nats) of all 25 pairs, keyed ``(a2, a3)``."""

    a2: float
    a3: float
    log_loss: Mapping[tuple[float, float], float]


def tune_looks(
    rates: LateRates,
    possessions: ClosePossessions,
    *,
    game_weight: ArrayLike | None = None,
    foul: FoulRule = "trailing",
) -> Tuning:
    """The pair (a2, a3) from ``LOOK_GRID`` with the lowest log loss of the offense winning.

    Each possession is predicted at its start second and margin with a full shot clock, under
    today's rules (two and three only). ``game_weight`` counts each game that many times, one
    entry per game code (default 1); a possession weighs as much as its game. Ties go to the
    smaller a3, then the smaller a2. Raises ``ValueError``, naming the input, for invalid
    possessions or weights, and for a total weight of zero.
    """
    _check_possessions("possessions", possessions)
    if game_weight is None:
        weight = np.ones(len(possessions.game))
    else:
        per_game = _floats("game_weight", game_weight)
        if not np.all(np.isfinite(per_game) & (per_game >= 0)):
            raise ValueError("game_weight must be finite and not negative")
        if np.any((possessions.game < 0) | (possessions.game >= len(per_game))):
            raise ValueError("possessions.game must hold positions in game_weight")
        weight = per_game[possessions.game]
    losses: dict[tuple[float, float], float] = {}
    best: tuple[float, float] | None = None
    for a3 in LOOK_GRID:  # ascending, so a strict "<" keeps the smaller a3, then the smaller a2
        for a2 in LOOK_GRID:
            zones = base_zones(rates, a2=a2, a3=a3)
            win = solve(rates, zones, foul=foul)
            predicted = win.win_chance(possessions.start_s, possessions.margin, SHOT_CLOCK)
            losses[(a2, a3)] = possession_log_loss(predicted, possessions.won, weight)
            if best is None or losses[(a2, a3)] < losses[best]:
                best = (a2, a3)
    assert best is not None
    return Tuning(a2=best[0], a3=best[1], log_loss=losses)


@dataclass(frozen=True)
class CellTest:
    """Predicted and actual win shares in 51 cells, ordered by time bin, then margin -8 to 8.

    ``time_bin`` indexes ``TIME_BINS_S``. ``predicted`` is the mean prediction and ``actual`` the
    share of offenses that won, both probabilities and NaN where ``n`` (possessions) is 0.
    ``average_gap`` is the mean size of the gaps weighted by ``n``, and ``trailing_bias`` the mean
    signed gap (predicted minus actual) weighted by ``n`` over margins -6 to -1; both are
    probabilities. ``passed`` is whether both are at most ``MAX_GAP`` in size.
    """

    margin: NDArray[np.int64]
    time_bin: NDArray[np.int64]
    n: NDArray[np.int64]
    predicted: NDArray[np.float64]
    actual: NDArray[np.float64]
    average_gap: float
    trailing_bias: float
    passed: bool


def _cell_index(possessions: ClosePossessions) -> NDArray[np.int64]:
    """Position of each possession's cell, from 0 to 50, by time bin, then margin."""
    edges = np.array([high for _, high in TIME_BINS_S[:-1]])
    time_bin = np.searchsorted(edges, possessions.start_s, side="left")
    n_margins = 2 * _MAX_MARGIN + 1
    return np.asarray(time_bin * n_margins + (possessions.margin + _MAX_MARGIN), dtype=np.int64)


_N_CELLS = len(TIME_BINS_S) * (2 * _MAX_MARGIN + 1)
_CELL_MARGIN = np.tile(np.arange(-_MAX_MARGIN, _MAX_MARGIN + 1), len(TIME_BINS_S)).astype(np.int64)
_CELL_BIN = np.repeat(np.arange(len(TIME_BINS_S)), 2 * _MAX_MARGIN + 1).astype(np.int64)


def cell_test(predicted: ArrayLike, possessions: ClosePossessions) -> CellTest:
    """Compare predicted win chances with actual results in the 51 cells.

    ``predicted`` has one win probability per possession, as it is (the floor of the log loss
    does not apply). Raises ``ValueError``, naming the input, for unequal lengths, invalid
    predictions or possessions, or if no possession trails by 1 to 6 points, where the bias is
    undefined.
    """
    p = _check_prediction(predicted)
    _check_possessions("possessions", possessions)
    if len(p) != len(possessions.start_s):
        raise ValueError("predicted and possessions must have equal length")
    cell = _cell_index(possessions)
    n = np.bincount(cell, minlength=_N_CELLS).astype(np.int64)
    sum_p = np.bincount(cell, weights=p, minlength=_N_CELLS)
    sum_won = np.bincount(cell, weights=possessions.won.astype(np.float64), minlength=_N_CELLS)
    has = n > 0
    pred = np.full(_N_CELLS, np.nan)
    actual = np.full(_N_CELLS, np.nan)
    pred[has] = sum_p[has] / n[has]
    actual[has] = sum_won[has] / n[has]
    gap = np.where(has, pred - actual, 0.0)
    total = int(n.sum())
    if total == 0:
        raise ValueError("possessions must not be empty")
    average_gap = float(np.sum(n * np.abs(gap))) / total
    trailing = has & np.isin(_CELL_MARGIN, tuple(_TRAILING_BY))
    n_trailing = int(n[trailing].sum())
    if n_trailing == 0:
        raise ValueError("no possession trails by 1 to 6 points, so the bias is undefined")
    trailing_bias = float(np.sum(n[trailing] * gap[trailing])) / n_trailing
    passed = (
        average_gap <= MAX_GAP + _PASS_TOLERANCE and abs(trailing_bias) <= MAX_GAP + _PASS_TOLERANCE
    )
    return CellTest(
        margin=_CELL_MARGIN.copy(),
        time_bin=_CELL_BIN.copy(),
        n=n,
        predicted=pred,
        actual=actual,
        average_gap=average_gap,
        trailing_bias=trailing_bias,
        passed=bool(passed),
    )


def cell_share_prediction(train: ClosePossessions, test: ClosePossessions) -> NDArray[np.float64]:
    """For each test possession, the share of training possessions in its cell whose offense won.

    A cell is a margin by time bin of ``TIME_BINS_S``. Raises ``ValueError``, naming the margin
    and the time bin, if the test needs a cell that no training possession is in.
    """
    _check_possessions("train", train)
    _check_possessions("test", test)
    train_cell = _cell_index(train)
    n = np.bincount(train_cell, minlength=_N_CELLS)
    wins = np.bincount(train_cell, weights=train.won.astype(np.float64), minlength=_N_CELLS)
    test_cell = _cell_index(test)
    for c in np.unique(test_cell):
        if n[c] == 0:
            raise ValueError(
                f"no training possession in the cell of margin {int(_CELL_MARGIN[c])} "
                f"and time bin {int(_CELL_BIN[c])}"
            )
    share = np.where(n > 0, wins / np.maximum(n, 1), np.nan)
    return np.asarray(share[test_cell], dtype=np.float64)
