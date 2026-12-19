"""Games played out by chance from the solver's policy, as a check on its win chances.

Follows "The solver" in Amendment 2 of ``experiments/multi_point/preregistration.md``, event by
event. It shares no code with ``hoopopt.simulation.endgame`` beyond the layout of the policy, and
never reads the solver's win chances. Time is in whole seconds left, the shot clock in seconds and
margins in points.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from hoopopt.simulation.endgame import MARGIN_CAP, MAX_SECONDS, Solution

# The amendment's numbers, written out again so that a wrong one in the solver shows up.
_NEW_POSSESSION = 24  # shot clock, seconds
_AFTER_REBOUND = 14  # shot clock, seconds
_DECIDED_BEYOND = 20  # points

_Games = NDArray[np.int64]  # positions of some of the games


@dataclass(frozen=True)
class SimulatedGames:
    """Results of simulated games, from the side of the team that starts with the ball.

    ``win_chance`` is its share of games won, as a probability, with a tie at 0 s worth half.
    ``standard_error`` is the sample standard deviation of those results over the square root of
    ``n_games``.

    ``first_possession`` is the share of games by the last event before the first change of
    possession, or before the end of the game. The last shot counts under its points, "2" to "6",
    whether it was made, missed or drew a shooting foul, and as "3 (deep)" if it is worth three
    from a zone after the first two. The other kinds are "foul" (on purpose), "turnover" (with
    shot-clock violations) and "none" (the offense waited until the end). Every kind the zones
    allow has a share, and the shares sum to 1.
    """

    win_chance: float
    standard_error: float
    n_games: int
    first_possession: Mapping[str, float]


class _Play:
    """The state of every game, and the events that change it. Methods take positions of games."""

    def __init__(
        self, solution: Solution, seconds: int, margin: int, n_games: int, seed: int
    ) -> None:
        self.rates = solution.rates
        self.rng = np.random.default_rng(seed)
        self.seconds = np.full(n_games, seconds)
        self.shot_clock = np.full(n_games, _NEW_POSSESSION)
        self.lead = np.full(n_games, margin)  # of the team that starts with the ball
        self.starter_has_ball = np.ones(n_games, dtype=np.bool_)
        self.first_possession = np.ones(n_games, dtype=np.bool_)
        self.zone_kinds = [
            "3 (deep)" if place >= 2 and zone.points == 3 else str(zone.points)
            for place, zone in enumerate(solution.zones)
        ]
        self.kinds = list(dict.fromkeys([*self.zone_kinds, "foul", "turnover", "none"]))
        self.kind = np.full(n_games, self.kinds.index("none"))

    def happens(self, games: _Games, chance: float | NDArray[np.float64]) -> NDArray[np.bool_]:
        """One random draw per game."""
        return self.rng.random(len(games)) < chance

    def offense_margin(self, games: _Games) -> NDArray[np.int64]:
        return np.where(self.starter_has_ball[games], self.lead[games], -self.lead[games])

    def record(self, games: _Games, kind: str) -> None:
        self.kind[games[self.first_possession[games]]] = self.kinds.index(kind)

    def score(self, games: _Games, points: int) -> None:
        self.lead[games] += np.where(self.starter_has_ball[games], points, -points)

    def change_possession(self, games: _Games) -> None:
        self.starter_has_ball[games] = ~self.starter_has_ball[games]
        self.shot_clock[games] = _NEW_POSSESSION
        self.first_possession[games] = False

    def rebound(self, games: _Games, offense_share: float) -> None:
        offense = self.happens(games, offense_share)
        self.shot_clock[games[offense]] = _AFTER_REBOUND
        self.change_possession(games[~offense])

    def two_free_throws(self, games: _Games) -> None:
        self.score(games[self.happens(games, self.rates.ft)], 1)
        last = self.happens(games, self.rates.ft)
        self.score(games[last], 1)
        self.change_possession(games[last])
        self.rebound(games[~last], self.rates.r_ft)


def _play_second(play: _Play, solution: Solution, now: int) -> None:
    """Everything that can happen with ``now`` seconds left, in the amendment's order."""
    rates, zones = solution.rates, solution.zones
    games = np.flatnonzero((play.seconds == now) & (np.abs(play.lead) <= _DECIDED_BEYOND))

    # 1. A foul on purpose, if the policy wants one and the rules allow it.
    margin = play.offense_margin(games)
    allowed = (solution.foul == "any") | ((solution.foul == "trailing") & (margin > 0))
    wanted = solution.fouls[now, play.shot_clock[games], margin + MARGIN_CAP]
    fouls = wanted & allowed & (now > rates.k)
    fouled = games[fouls]
    play.seconds[fouled] -= rates.k
    play.record(fouled, "foul")
    play.two_free_throws(fouled)

    # 2. A turnover. This, a wait and a shot each take one second.
    games = games[~fouls]
    play.seconds[games] -= 1
    lost = play.happens(games, rates.h)
    play.record(games[lost], "turnover")
    play.change_possession(games[lost])

    # 3. Looks appear, and the offense takes the best one or waits.
    games = games[~lost]
    margin = play.offense_margin(games)
    clock = play.shot_clock[games]
    last_second = (now == 1) | (clock == 1)
    value = np.full((len(games), len(zones)), -np.inf)
    for place, zone in enumerate(zones):
        seen = play.happens(games, zone.look) | last_second
        worth = solution.shot_value[now, (clock == 1).astype(int), place, margin + MARGIN_CAP]
        value[seen, place] = worth[seen]
    best = np.argmax(value, axis=1)
    shoots = value.max(axis=1) > solution.wait_value[now, clock, margin + MARGIN_CAP]

    waiting = games[~shoots]
    play.shot_clock[waiting] -= 1
    if now > 1:  # with 1 s left the game ends instead
        violation = waiting[play.shot_clock[waiting] == 0]
        play.record(violation, "turnover")
        play.change_possession(violation)

    for place, zone in enumerate(zones):
        taken = shoots & (best == place)
        shooters = games[taken]
        play.record(shooters, play.zone_kinds[place])
        rate = np.where(
            (now <= 3) | (clock[taken] == 1),
            zone.rate_end,
            np.where((now <= 24) & (margin[taken] <= -3), zone.rate_must, zone.rate),
        )
        shooting_foul = play.happens(shooters, zone.foul_share)
        made = play.happens(shooters, rate) & ~shooting_foul
        play.two_free_throws(shooters[shooting_foul])
        play.score(shooters[made], zone.points)
        play.change_possession(shooters[made])
        play.rebound(shooters[~shooting_foul & ~made], zone.rebound)


def simulate_games(
    solution: Solution, *, seconds: int, margin: int, n_games: int, seed: int
) -> SimulatedGames:
    """Play ``n_games`` games in which both teams follow the solution's policy.

    A team has just gained the ball, with ``seconds`` left (0 to 120) and a lead of ``margin``
    points (-20 to 20). The policy is ``solution.fouls``, ``shot_value`` and ``wait_value``, and
    the chances come from ``solution.rates`` and ``zones``. Of two looks worth the same, the one
    earlier in ``zones`` is taken. A foul that ``solution.foul`` or the foul time rules out is not
    carried out. ``seed`` fixes every draw. Raises ``ValueError``, naming the input, for
    ``seconds`` or ``margin`` out of range, ``n_games`` below 2, or any of them not whole.
    """
    for name, value, low, high in (
        ("seconds", seconds, 0, MAX_SECONDS),
        ("margin", margin, -MARGIN_CAP, MARGIN_CAP),
    ):
        if not isinstance(value, int | np.integer) or not low <= value <= high:
            raise ValueError(f"{name} must be a whole number from {low} to {high}")
    if not isinstance(n_games, int | np.integer) or n_games < 2:
        raise ValueError("n_games must be a whole number, at least 2")

    play = _Play(solution, seconds, margin, n_games, seed)
    for now in range(seconds, 0, -1):
        _play_second(play, solution, now)

    result = np.where(play.lead > 0, 1.0, np.where(play.lead == 0, 0.5, 0.0))
    return SimulatedGames(
        win_chance=float(result.mean()),
        standard_error=float(result.std(ddof=1)) / math.sqrt(n_games),
        n_games=n_games,
        first_possession={
            kind: float(np.mean(play.kind == place)) for place, kind in enumerate(play.kinds)
        },
    )
