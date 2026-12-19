"""Late-game rates from counted samples, and the log-odds move of the three-point rates.

Implements "Rates from the training seasons" in Amendment 2 of
``experiments/multi_point/preregistration.md``. ``hoopopt.data.late_game`` builds the samples.
Rates are probabilities, except ``h`` (turnovers per second) and ``k`` (whole seconds).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import expit, logit

_MAX_MOVE = 10.0  # log-odds


@dataclass(frozen=True)
class Counted:
    """One entry per trial: its ``value`` and the code of its ``game``."""

    value: NDArray[np.float64]
    game: NDArray[np.int64]


@dataclass(frozen=True)
class LateThrees:
    """One entry per three from inside 34 ft, with its distance in feet from the rim."""

    made: NDArray[np.bool_]
    game: NDArray[np.int64]
    shooter_id: NDArray[np.str_]
    distance_ft: NDArray[np.float64]
    corner: NDArray[np.bool_]


@dataclass(frozen=True)
class ClosePossessions:
    """Fourth-quarter possessions that start with 1 to 120 s left and within 8 points.

    ``start_s`` is in whole seconds left. ``margin`` is the offense's score minus the defense's
    at the start, in points. ``won`` is whether the offense won the game, overtime included. Games
    whose last recorded score is tied are left out.
    """

    start_s: NDArray[np.int64]
    margin: NDArray[np.int64]
    won: NDArray[np.bool_]
    game: NDArray[np.int64]
    season: NDArray[np.str_]


@dataclass(frozen=True)
class LateSample:
    """Everything the rates are measured on. Each ``game`` code is a position in ``game_ids``.

    ``trials`` holds values of 0 or 1 under p2, p2_end, s2, ft, r2, r3 and r_ft, and ``threes``
    the shots behind p3, p3_must and p3_end; ``LateRates`` defines them. ``turnovers`` and
    ``seconds`` have one entry per close possession: its turnovers without shot-clock violations,
    and its length. ``foul_wait`` has the seconds from the start of a possession to the first
    intentional foul, for each possession that has one. These three include games whose last
    recorded score is tied, and ``possessions`` does not, so their entries do not line up with it.

    ``dropped`` counts what the source files lack or contradict, with at most 120 s left in the
    fourth quarter:

    - ``events_without_shot``: field goals within 8 points that the shot table does not hold, or
      holds without a place.
    - ``shots_without_event``: shots in the shot table, at any margin, that are no field goal in
      the event file.
    - ``misses_without_rebound``: misses r2, r3 or r_ft would count, with no rebound by a known
      team before the next shot or free throw.
    - ``rebounds_at_zero``: such misses whose rebound is at a recorded 0 s.
    - ``free_throws_without_foul``: free throws "1 of 2" within 8 points with no foul behind them.
      They stay in ``ft``, but s2 and the waits cannot count their foul.
    - ``attempts_without_team``: shots and free throws of a trip (technical, flagrant and
      clear-path ones left out) with no known team. They have no margin and are in no rate.
    - ``makes_with_wrong_score``: made shots and free throws, at any margin, after which the
      recorded score did not rise by their points for their own team only. A make without a known
      team counts as wrong. This alone does not take a make out of the rates.
    - ``possessions_with_two_records``: possessions, at any margin, whose key holds two records.
      They stay in the sample.
    - ``games_without_possessions``: games in the event file with no possession in any period.
    - ``games_without_winner``: games whose last recorded score is tied.

    ``dropped_out_of`` has, under the same names, how many of these plays, possessions or games
    there were in all. ``trips_by_foul_code`` counts the late free throws "1 of 2" within 8 points
    by the action code of the foul behind them, as text, with "none" for those that have no foul
    behind them. Its counts add up to the number of such free throws.
    """

    game_ids: NDArray[np.str_]
    trials: Mapping[str, Counted]
    threes: Mapping[str, LateThrees]
    turnovers: Counted
    seconds: Counted
    foul_wait: Counted
    possessions: ClosePossessions
    dropped: Mapping[str, int]
    dropped_out_of: Mapping[str, int]
    trips_by_foul_code: Mapping[str, int]


@dataclass(frozen=True)
class LateRates:
    """The solver's inputs, measured with 120 s or less left and the score within 8 points.

    ``p2`` and ``p3`` are make probabilities with more than 3 s left, ``p2_end`` and ``p3_end``
    with 3 s or less. ``p3_must`` is the three-point one when trailing by 3 or more with 4 to 24 s
    left, and ``p3`` leaves those shots out. ``s2`` is the share of two-point tries that end in a
    shooting foul worth two free throws. ``ft`` is the free-throw make probability. ``r2``, ``r3``
    and ``r_ft`` are the shares of missed twos, threes and last free throws that the offense
    rebounds. ``h`` is turnovers per second of possession. ``k`` is the whole number of seconds,
    at least 1, before a foul on purpose. It is measured on trailing defenses, and the solver uses
    it for any defense that may foul.
    """

    p2: float
    p3: float
    p3_must: float
    p2_end: float
    p3_end: float
    s2: float
    ft: float
    r2: float
    r3: float
    r_ft: float
    h: float
    k: int


def _game_counts(weight: ArrayLike | None, n_games: int) -> NDArray[np.int64]:
    """How often each game counts, checked to be a whole number."""
    if weight is None:
        return np.ones(n_games, dtype=np.int64)
    w = np.asarray(weight, dtype=np.float64)
    if w.shape != (n_games,) or not np.all(np.isfinite(w) & (w >= 0) & (w == np.floor(w))):
        raise ValueError(f"weight must hold {n_games} whole counts, one per game, none negative")
    return w.astype(np.int64)


def estimate_rates(sample: LateSample, weight: ArrayLike | None = None) -> LateRates:
    """Pooled late-game rates of a sample. See ``LateRates`` for their units.

    ``weight`` is how many times each game counts, one whole number per entry of
    ``sample.game_ids`` (default 1); a bootstrap passes how often each game was drawn. The result
    equals that of a sample in which the games are repeated as often. ``k`` is the median wait,
    with halves rounded up, and at least 1 s: a foul that took no time would let the two teams
    trade fouls on a stopped clock without end. Raises ``ValueError``, naming the rate, if a rate
    has no trials in the games that count.
    """
    counts = _game_counts(weight, len(sample.game_ids))

    def ratio(name: str, top: Counted, bottom: Counted) -> float:
        total = float(counts[bottom.game] @ bottom.value)
        if not total > 0:
            raise ValueError(f"the rate {name} has no trials")
        return float(counts[top.game] @ top.value) / total

    def share(name: str, value: NDArray[np.float64], game: NDArray[np.int64]) -> float:
        return ratio(name, Counted(value, game), Counted(np.ones(len(game)), game))

    shares = {name: share(name, t.value, t.game) for name, t in sample.trials.items()}
    for name, t in sample.threes.items():
        shares[name] = share(name, t.made.astype(np.float64), t.game)
    waits = np.repeat(sample.foul_wait.value, counts[sample.foul_wait.game])
    if len(waits) == 0:
        raise ValueError("the rate k has no trials")
    return LateRates(
        **shares,
        h=ratio("h", sample.turnovers, sample.seconds),
        k=max(1, math.floor(float(np.median(waits)) + 0.5)),
    )


def log_odds_move(modeled: ArrayLike, made: ArrayLike, weight: ArrayLike | None = None) -> float:
    """The constant, in log-odds, that makes a model's expected makes equal the actual makes.

    ``modeled`` holds one make probability per shot, strictly between 0 and 1, and ``made`` a 1
    or 0. ``weight`` counts each shot that many times (default 1). The same constant is added to
    every shot's modeled log-odds. Raises ``ValueError`` if the shots that count are all makes or
    all misses, since no finite move fits them, or if the move would be larger than 10.
    """
    p = np.asarray(modeled, dtype=np.float64)
    y = np.asarray(made, dtype=np.float64)
    w = np.ones(p.shape) if weight is None else np.asarray(weight, dtype=np.float64)
    if p.ndim != 1 or not (p.shape == y.shape == w.shape):
        raise ValueError("modeled, made and weight must be 1-D arrays of equal length")
    if not np.all((p > 0) & (p < 1)):
        raise ValueError("modeled must lie strictly between 0 and 1")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("made must hold only 0 or 1")
    if not np.all(np.isfinite(w) & (w >= 0)):
        raise ValueError("weight must be finite and non-negative")
    counted = y[w > 0]
    if len(counted) == 0 or np.all(counted == counted[0]):
        raise ValueError("the shots that count must hold at least one make and one miss")

    eta = logit(p)
    makes = float(w @ y)

    def excess(move: float) -> float:
        return float(w @ expit(eta + move)) - makes

    if excess(-_MAX_MOVE) > 0 or excess(_MAX_MOVE) < 0:
        raise ValueError(f"the move would be larger than {_MAX_MOVE:g} log-odds")
    return float(brentq(excess, -_MAX_MOVE, _MAX_MOVE, xtol=1e-14))


def moved_rate(rate: float, move: float) -> float:
    """The probability ``rate`` after adding ``move`` (log-odds) to its log-odds.

    Rates of 0 and 1 do not change. Raises ``ValueError`` for a rate outside [0, 1] or a move that
    is not finite.
    """
    if not 0.0 <= rate <= 1.0 or not math.isfinite(move):
        raise ValueError("rate must lie in [0, 1] and move must be finite")
    return float(expit(logit(rate) + move))
