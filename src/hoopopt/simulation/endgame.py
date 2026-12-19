"""Exact win chances over the last two minutes, when both teams play their best choices.

Implements "The solver" in Amendment 2 of ``experiments/multi_point/preregistration.md``. Time is
in whole seconds left, the shot clock in seconds, margins in points from the offense's side, and
rates, looks and win chances are probabilities.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hoopopt.simulation.rates import LateRates, moved_rate

MAX_SECONDS = 120
SHOT_CLOCK = 24  # seconds, after a change of possession
REBOUND_CLOCK = 14  # seconds, after an offensive rebound
MARGIN_CAP = 20  # points; a larger lead counts as a win

_END_SECONDS = 3  # the end rates apply with this much time left or less
_MUST_SECONDS = 24  # above _END_SECONDS and up to here, the p3_must rates apply
_MUST_DEFICIT = 3  # when trailing by this many points or more

# Which defenses may foul on purpose: one that is behind, any, or none.
FoulRule = Literal["trailing", "any", "none"]


@dataclass(frozen=True)
class Moves:
    """Log-odds added to a deep look's make rate, one per group of late threes.

    ``p3``, ``p3_must`` and ``p3_end`` name the groups that ``LateRates`` defines.
    """

    p3: float
    p3_must: float
    p3_end: float


NO_MOVE = Moves(0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Zone:
    """A place to shoot from, as the solver sees it.

    ``points`` is what a make is worth. ``look`` is the chance per second that a look appears.
    ``rate_end`` is the make probability with 3 s or less left and in the last second of the shot
    clock, ``rate_must`` the one when trailing by 3 or more with 4 to 24 s left otherwise, and
    ``rate`` the one at all other times. The solver applies ``rate_must`` to every zone, so a
    zone without such a group, like the two, repeats ``rate`` there. ``rebound`` is the share of
    misses the offense rebounds, and ``foul_share`` the share of tries that end in a shooting foul
    worth two free throws.
    """

    points: int
    look: float
    rate: float
    rate_must: float
    rate_end: float
    rebound: float
    foul_share: float


@dataclass(frozen=True)
class Solution:
    """Win chances and both sides' choices in every state, for one set of rates and zones.

    The axes of ``win``, ``fouls`` and ``wait_value`` are seconds left (0 to 120), the shot clock
    (0 to 24) and the offense's margin plus ``MARGIN_CAP``. Those of ``shot_value`` are seconds
    left, 1 in the last second of the shot clock and 0 otherwise, the position in ``zones``, and
    the margin plus ``MARGIN_CAP``. All values are the offense's win chances as probabilities.

    - ``win``: at the start of a second, before the defense decides.
    - ``fouls``: whether the defense fouls on purpose.
    - ``shot_value``: if the offense shoots from that zone in this second.
    - ``wait_value``: if it has the ball, keeps it through this second and does not shoot.

    The last three hold every choice. The defense fouls where ``fouls`` is true. Otherwise the
    offense, unless it loses the ball, takes the look with the highest ``shot_value`` if that is
    above ``wait_value``, and waits if it is equal. Every zone has a look with 1 s left or at a
    shot clock of 1. Where a result is certain the values are exactly 0 or 1, so a plain
    comparison finds those ties. Elsewhere each step of the calculation rounds by about 1e-16, so
    where two choices differ by no more than that, the stored one is arbitrary. A shot clock of 0
    is no state, and at 0 s there is nothing to choose: the values there are NaN, and ``fouls`` is
    false.
    """

    rates: LateRates
    zones: tuple[Zone, ...]
    foul: FoulRule
    win: NDArray[np.float64]
    fouls: NDArray[np.bool_]
    shot_value: NDArray[np.float64]
    wait_value: NDArray[np.float64]

    def win_chance(
        self, seconds: ArrayLike, margin: ArrayLike, shot_clock: ArrayLike = SHOT_CLOCK
    ) -> NDArray[np.float64]:
        """Win probability of the team with the ball, for arrays that broadcast together.

        ``seconds`` is the time left (0 to 120), ``margin`` the offense's lead in points (-20 to
        20) and ``shot_clock`` in seconds (1 to 24). Raises ``ValueError``, naming the input, for
        values that are not whole or lie outside these ranges. That includes a margin beyond 20,
        which ``solve`` itself counts as decided, a win for the team ahead.
        """
        t = _whole_numbers("seconds", seconds, 0, MAX_SECONDS)
        m = _whole_numbers("margin", margin, -MARGIN_CAP, MARGIN_CAP)
        clock = _whole_numbers("shot_clock", shot_clock, 1, SHOT_CLOCK)
        return np.asarray(self.win[t, clock, m + MARGIN_CAP])


def _whole_numbers(name: str, value: ArrayLike, low: int, high: int) -> NDArray[np.int64]:
    x = np.asarray(value, dtype=np.float64)
    if not np.all((x >= low) & (x <= high) & (x == np.floor(x))):
        raise ValueError(f"{name} must hold whole numbers from {low} to {high}")
    return x.astype(np.int64)


def _check_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {value}")


def _check_count(name: str, value: float) -> None:
    if not (math.isfinite(value) and value >= 1 and value == math.floor(value)):
        raise ValueError(f"{name} must be a whole number of at least 1, got {value}")


def _check_fields(name: str, record: LateRates | Zone, count: str) -> None:
    """Check that the field ``count`` is a whole number from 1 up and the rest probabilities."""
    for field in fields(record):
        check = _check_count if field.name == count else _check_probability
        check(f"{name}.{field.name}", getattr(record, field.name))


def base_zones(rates: LateRates, *, a2: float, a3: float) -> tuple[Zone, Zone]:
    """Today's two and three. ``a2`` and ``a3`` are the chances per second of a look at each.

    Raises ``ValueError`` if either lies outside [0, 1].
    """
    _check_probability("a2", a2)
    _check_probability("a3", a3)
    two = Zone(2, a2, rates.p2, rates.p2, rates.p2_end, rates.r2, rates.s2)
    three = Zone(3, a3, rates.p3, rates.p3_must, rates.p3_end, rates.r3, 0.0)
    return two, three


def deep_zone(
    points: int, base_rate: float, *, moves: Moves, look: float, rates: LateRates
) -> Zone:
    """A zone behind a deep line, worth ``points``.

    ``base_rate`` is its make probability before the late-game ``moves`` (log-odds), and ``look``
    the chance per second of a look. Each rate takes the move of the three-point group that would
    apply in the same state, and misses rebound at ``rates.r3``. Raises ``ValueError`` for a
    probability outside [0, 1] or a move that is not finite.
    """
    _check_probability("base_rate", base_rate)
    _check_probability("look", look)
    for field in fields(moves):
        if not math.isfinite(getattr(moves, field.name)):
            raise ValueError(f"moves.{field.name} must be finite")
    return Zone(
        points=points,
        look=look,
        rate=moved_rate(base_rate, moves.p3),
        rate_must=moved_rate(base_rate, moves.p3_must),
        rate_end=moved_rate(base_rate, moves.p3_end),
        rebound=rates.r3,
        foul_share=0.0,
    )


def _mix(
    otherwise: NDArray[np.float64],
    happens: NDArray[np.float64],
    chance: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Average of two win chances, weighted by the ``chance`` of the second.

    Two equal values give that value back with no rounding, so equal choices compare as equal.
    """
    return otherwise + chance * (happens - otherwise)


def _two_free_throws(
    other_ball: NDArray[np.float64], own_rebound: NDArray[np.float64], rates: LateRates
) -> NDArray[np.float64]:
    """The shooting team's win chance before two free throws, by its margin before them.

    The inputs are its win chances by margin once the other team has the ball, and once it has
    rebounded its own miss. The result stops two margins short of them.
    """
    missed_last = _mix(other_ball, own_rebound, rates.r_ft)
    before_last = _mix(missed_last[:-1], other_ball[1:], rates.ft)
    return _mix(before_last[:-1], before_last[1:], rates.ft)


def solve(rates: LateRates, zones: Sequence[Zone], *, foul: FoulRule = "trailing") -> Solution:
    """Win chances and best choices in every state, worked backward from 0 s.

    ``zones`` are the places the offense may shoot from and ``foul`` says which defenses may foul
    on purpose. Raises ``ValueError``, naming the input, for a probability outside [0, 1], a
    ``rates.k`` or a zone's points that are not whole and at least 1, no zones, or an unknown foul
    rule.
    """
    zones = tuple(zones)
    if not zones:
        raise ValueError("zones must hold at least one zone")
    if foul not in get_args(FoulRule):
        raise ValueError(f"foul must be one of {get_args(FoulRule)}, got {foul!r}")
    _check_fields("rates", rates, count="k")
    for i, zone in enumerate(zones):
        _check_fields(f"zones[{i}]", zone, count="points")

    k = int(rates.k)
    margins = np.arange(-MARGIN_CAP, MARGIN_CAP + 1)
    n = len(margins)
    may_foul = (foul == "any") | ((foul == "trailing") & (margins > 0))
    points = np.array([int(zone.points) for zone in zones])
    look = np.array([zone.look for zone in zones])
    rebound = np.array([[zone.rebound] for zone in zones])
    foul_share = np.array([[zone.foul_share] for zone in zones])
    by_group = np.array([[[z.rate], [z.rate_must], [z.rate_end]] for z in zones])
    regular, must, end = np.broadcast_to(by_group, (len(zones), 3, n)).swapaxes(0, 1)
    must = np.where(margins <= -_MUST_DEFICIT, must, regular)

    win = np.full((MAX_SECONDS + 1, SHOT_CLOCK + 1, n), np.nan)
    fouls = np.zeros(win.shape, dtype=np.bool_)
    wait_value = np.full(win.shape, np.nan)
    shot_value = np.full((MAX_SECONDS + 1, 2, len(zones), n), np.nan)

    # The shooting team's win chance by [seconds left, its margin] when the other team has the
    # ball, when it has rebounded its own miss, and when it is about to shoot two free throws. The
    # first two run on past the cap, where the game is won.
    beyond = max(2, int(points.max()))
    other_ball = np.ones((MAX_SECONDS + 1, n + beyond))
    own_rebound = np.ones(other_ball.shape)
    free_throws = np.empty((MAX_SECONDS + 1, n))
    after_make = np.arange(n) + points[:, None]

    win[0, 1:] = np.where(margins == 0, 0.5, margins > 0)
    for t in range(MAX_SECONDS + 1):
        if t > 0:
            lost = other_ball[t - 1, :n]
            wait_value[t, 1] = lost
            wait_value[t, 2:] = win[t - 1, 1:-1]

            missed = _mix(lost, own_rebound[t - 1, :n], rebound)
            made = other_ball[t - 1, after_make]
            early = end if t <= _END_SECONDS else must if t <= _MUST_SECONDS else regular
            no_foul = _mix(missed, made, np.stack([early, end]))
            shot_value[t] = _mix(no_foul, free_throws[t - 1], foul_share)

            # Looks are independent, so the best one counts first: mix them in from the worst up.
            best = wait_value[t].copy()
            order = np.argsort(shot_value[t, 0], axis=0)
            for value, chance in zip(
                np.take_along_axis(shot_value[t, 0], order, axis=0), look[order], strict=True
            ):
                best = _mix(best, np.maximum(value, wait_value[t]), chance)
            last = slice(1, None if t == 1 else 2)  # every zone has a look at these shot clocks
            best[last] = np.maximum(wait_value[t, last], shot_value[t, 1].max(axis=0))

            win[t] = _mix(best, lost, rates.h)
            if t > k:
                fouled = free_throws[t - k]
                fouls[t, 1:] = may_foul & (fouled < win[t, 1:])
                win[t] = np.where(fouls[t], fouled, win[t])

        other_ball[t, :n] = 1.0 - win[t, SHOT_CLOCK, ::-1]
        own_rebound[t, :n] = win[t, REBOUND_CLOCK]
        free_throws[t] = _two_free_throws(other_ball[t], own_rebound[t], rates)[:n]

    return Solution(rates, zones, foul, win, fouls, shot_value, wait_value)
