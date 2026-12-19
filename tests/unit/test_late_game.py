from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from hoopopt.data.late_game import close_possessions, games_without_winner, late_sample
from hoopopt.data.possessions import first_quarter_layout, read_events, read_possessions
from hoopopt.data.schema import CANONICAL_SCHEMA
from hoopopt.shots.adjusted import CORNER_BREAK_Y_FT
from hoopopt.simulation.rates import LateSample, estimate_rates

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
HOME, AWAY = "TMA", "TMB"
GAME, GAME_2, GAME_3 = (f"nba:002220090{i}" for i in (1, 2, 3))

EVENT_SCHEMA = read_events(FIXTURES / "nbastats_small.csv").schema
POSSESSION_SCHEMA = read_possessions(FIXTURES / "pbpstats_small.csv").schema
SHOT, MISS, FREE_THROW, REBOUND, TURNOVER, FOUL, REPLAY = 1, 2, 3, 4, 5, 6, 18


class Game:
    """A made-up game, written event by event in file order.

    Every event takes the margin before it from the side of its own team; without one the score
    carries over. The home team wins unless ``winner`` says otherwise; None is a tied last score.
    """

    def __init__(
        self, game_id: str = GAME, season: str = "2022-23", winner: str | None = HOME
    ) -> None:
        self.game_id, self.season, self.winner = game_id, season, winner
        self.home, self.away = 100, 100
        self.events: list[dict[str, Any]] = []
        self.shots: list[dict[str, Any]] = []
        self.possessions: list[dict[str, Any]] = []

    def event(
        self,
        clock: int,
        kind: int,
        team: str | None = None,
        *,
        action: int = 0,
        margin: int | None = None,
        points: int | None = None,
        scores: int = 0,
        period: int = 4,
    ) -> Game:
        if margin is not None:
            self.home, self.away = (100 + margin, 100) if team == HOME else (100, 100 + margin)
        before = self.home, self.away
        self.home += scores if team == HOME else 0
        self.away += scores if team == AWAY else 0
        n = len(self.events)
        self.events.append(
            {
                "season": self.season,
                "game_id": self.game_id,
                "event_id": 500 - n,  # file order is not event-number order
                "order": n,
                "period": period,
                "seconds_left": clock,
                "type": kind,
                "action": action,
                "team": team,
                "is_miss": points is not None and scores == 0,
                "points": points,
                "home_team": HOME,
                "away_team": AWAY,
                "home_before": before[0],
                "away_before": before[1],
                "home_after": self.home,
                "away_after": self.away,
            }
        )
        return self

    def shot(
        self,
        clock: int,
        team: str,
        points: int,
        *,
        made: bool = False,
        margin: int | None = None,
        feet: float | None = None,
        y: float = 20.0,
        shooter: str = "nba:900101",
        period: int = 4,
    ) -> Game:
        self.event(
            clock,
            SHOT if made else MISS,
            team,
            margin=margin,
            points=points,
            scores=points if made else 0,
            period=period,
        )
        self.shots.append(
            {
                "season": self.season,
                "game_id": self.game_id,
                "event_id": self.events[-1]["event_id"],
                "period": period,
                "period_seconds_left": clock,
                "shooter_id": shooter,
                "y_ft": y,
                "distance_ft": feet if feet is not None else {2: 5.0, 3: 25.0}[points],
                "made": made,
                "official_points": points,
            }
        )
        return self

    def free_throw(
        self, clock: int, team: str, action: int, *, made: bool = True, **kw: Any
    ) -> Game:
        return self.event(clock, FREE_THROW, team, action=action, points=1, scores=int(made), **kw)

    def two_free_throws(self, clock: int, team: str, **kw: Any) -> Game:
        self.free_throw(clock, team, 11, **kw)
        return self.free_throw(clock, team, 12, period=kw.get("period", 4))

    def foul(self, clock: int, team: str | None, action: int, **kw: Any) -> Game:
        return self.event(clock, FOUL, team, action=action, **kw)

    def rebound(self, clock: int, team: str | None, **kw: Any) -> Game:
        return self.event(clock, REBOUND, team, **kw)

    def possession(
        self,
        offense: str,
        start: int,
        end: int,
        margin: int,
        *,
        turnovers: int = 0,
        violation: bool = False,
        period: int = 4,
        records: int = 1,
    ) -> Game:
        self.possessions.append(
            {
                "season": self.season,
                "game_id": self.game_id,
                "period": period,
                "defense": AWAY if offense == HOME else HOME,
                "start_s": start,
                "end_s": end,
                "start_margin": margin,
                "turnovers": turnovers,
                "clock_violation": violation,
                "records": records,
                "order": len(self.possessions),
            }
        )
        return self

    def finished_events(self) -> list[dict[str, Any]]:
        """The events, then a row in overtime with the game's last score."""
        margin = 2 if self.winner else 0
        end = Game(self.game_id, self.season).event(0, 13, self.winner, margin=margin, period=5)
        return [*self.events, end.events[0] | {"order": len(self.events), "event_id": 999}]


Tables = tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]


def _tables(*games: Game) -> Tables:
    shots = pl.DataFrame([s for g in games for s in g.shots], schema_overrides=CANONICAL_SCHEMA)
    if shots.is_empty():
        shots = pl.DataFrame(schema=CANONICAL_SCHEMA)
    return (
        pl.DataFrame([p for g in games for p in g.possessions], schema=POSSESSION_SCHEMA),
        pl.DataFrame([e for g in games for e in g.finished_events()], schema=EVENT_SCHEMA),
        shots,
    )


def _sample(*games: Game) -> LateSample:
    return late_sample(*_tables(*games))


def _values(sample: LateSample, name: str) -> list[float]:
    return list(sample.trials[name].value)


def _threes(sample: LateSample) -> dict[str, list[bool]]:
    return {name: list(threes.made) for name, threes in sample.threes.items()}


def test_rate_groups_split_on_recorded_clock() -> None:
    g = Game()
    for clock, made in ((25, True), (24, False), (4, True), (3, True), (0, False)):
        g.shot(clock, AWAY, 3, made=made, margin=-3)
        g.shot(clock, AWAY, 2, made=made, margin=-3)
    sample = _sample(g)
    assert _threes(sample) == {"p3": [True], "p3_must": [False, True], "p3_end": [True, False]}
    assert (_values(sample, "p2"), _values(sample, "p2_end")) == ([1, 0, 1], [1, 0])


@pytest.mark.parametrize("team", [HOME, AWAY])
def test_must_threes_are_those_trailing_by_three_or_more(team: str) -> None:
    g = Game()
    for margin in (-8, -4, -3, -2, 0, 3, 8):
        g.shot(20, team, 3, made=margin in (-8, -3, 3), margin=margin)
    groups = _threes(_sample(g))
    assert groups["p3_must"] == [True, False, True]
    assert groups["p3"] == [False, False, True, False]
    assert groups["p3_end"] == []


def test_only_the_last_two_minutes_of_the_fourth_quarter_count() -> None:
    g = Game()
    for period, clock in ((3, 60), (4, 121), (4, 120), (4, 0), (5, 60)):
        g.shot(clock, HOME, 2, margin=0, period=period)
        g.shot(clock, HOME, 3, margin=0, period=period).rebound(clock, HOME, period=period)
        g.foul(clock, AWAY, 2, margin=0, period=period)
        g.two_free_throws(clock, HOME, period=period)
    sample = _sample(g)
    assert (_values(sample, "p2"), _values(sample, "p2_end")) == ([0], [0])
    assert _threes(sample) == {"p3": [False], "p3_must": [], "p3_end": [False]}
    assert _values(sample, "ft") == [1, 1, 1, 1]
    assert sorted(_values(sample, "s2")) == [0, 0, 1, 1]
    assert _values(sample, "r3") == [1]  # the second rebound is at 0 s


@pytest.mark.parametrize("team", [HOME, AWAY])
def test_margin_nine_before_the_event_is_left_out(team: str) -> None:
    g = Game()
    for margin in (-9, -8, 8, 9):
        # The first shot of each pair is made, so its own points would move the margin.
        for made in (True, False):
            g.shot(60, team, 2, made=made, margin=margin).rebound(59, team)
            g.shot(60, team, 3, made=made, margin=margin).rebound(59, team)
            g.free_throw(60, team, 10, made=made, margin=margin).rebound(59, team)
    sample = _sample(g)
    assert {name: _values(sample, name) for name in ("p2", "ft")} == {
        "p2": [1, 0, 1, 0],
        "ft": [1, 0, 1, 0],
    }
    assert _threes(sample) == {"p3": [True, False] * 2, "p3_must": [], "p3_end": []}
    assert [_values(sample, name) for name in ("r2", "r3", "r_ft")] == [[1, 1]] * 3


def test_score_before_the_event_decides() -> None:
    # Trailing by 9, a three cuts the margin to 6; leading by 7, a two makes it 9.
    g = Game().shot(60, AWAY, 3, made=True, margin=-9).shot(58, AWAY, 2, made=True, margin=7)
    sample = _sample(g)
    assert _threes(sample)["p3"] == [] and _values(sample, "p2") == [1]


def test_three_from_34_ft_is_left_out_everywhere() -> None:
    g = Game()
    for clock in (60, 20, 2):
        for feet in (33.9, 34.0, 41.0):
            g.shot(clock, HOME, 3, made=False, margin=-3, feet=feet).rebound(clock - 1, AWAY)
    sample = _sample(g)
    assert {n: list(t.distance_ft) for n, t in sample.threes.items()} == {
        "p3": [33.9],
        "p3_must": [33.9],
        "p3_end": [33.9],
    }
    assert _values(sample, "r3") == [0, 0, 0]
    assert sample.dropped["events_without_shot"] == 0


def test_threes_keep_their_shooter_place_and_game() -> None:
    first = Game(GAME_2).shot(60, HOME, 3, made=True, margin=0, feet=22.3, y=1.0, shooter="nba:7")
    second = Game(GAME).shot(60, AWAY, 3, margin=0, feet=26.0, y=CORNER_BREAK_Y_FT + 0.01)
    threes = _sample(first, second).threes["p3"]
    assert list(threes.shooter_id) == ["nba:900101", "nba:7"]
    assert list(threes.distance_ft) == [26.0, 22.3]
    assert list(threes.corner) == [False, True]
    assert list(threes.made) == [False, True]
    assert list(threes.game) == [0, 1]


def test_shot_worth_comes_from_the_shot_table() -> None:
    g = Game().shot(60, HOME, 3, made=True, margin=0, feet=22.9)
    g.shots[0]["official_points"] = 2
    sample = _sample(g)
    assert _values(sample, "p2") == [1] and _threes(sample)["p3"] == []


def test_shots_in_one_table_only_are_dropped_and_counted() -> None:
    g = Game()
    for clock in (90, 80, 70, 60, 50):
        g.shot(clock, HOME, 2, made=True, margin=0)
    g.shot(40, HOME, 2, margin=9).shot(130, HOME, 2, margin=0)
    g.shots[0]["event_id"] = 9_000  # no such event, and event 0 has no shot
    g.shots[1]["distance_ft"] = None
    g.shots[2]["period_seconds_left"] = 119  # the event's clock counts
    del g.shots[5:]
    g.event(30, TURNOVER, HOME)
    g.shots.append(g.shots[4] | {"event_id": g.events[-1]["event_id"]})  # not a shot
    g.shots.append(g.shots[4] | {"event_id": 9_001, "period_seconds_left": 121})
    g.shots.append(g.shots[4] | {"event_id": 9_002, "period": 3})
    sample = _sample(g)
    assert _values(sample, "p2") == [1, 1, 1]
    assert sample.dropped["shots_without_event"] == 2
    assert sample.dropped["events_without_shot"] == 2  # neither the one at +9 nor at 130 s


def test_two_shots_with_one_event_number_are_an_error() -> None:
    g = Game().shot(60, HOME, 2, margin=0)
    g.shots.append(g.shots[0])
    with pytest.raises(ValueError, match=GAME):
        _sample(g)


def test_shooting_foul_share_counts_fouls_and_attempts() -> None:
    g = Game()
    for clock in (100, 90, 3):
        g.shot(clock, HOME, 2, margin=0)
    g.shot(80, HOME, 2, made=True, margin=0)
    g.foul(80, AWAY, 2).free_throw(80, HOME, 10)  # and-one: the attempt above and nothing else
    g.foul(70, AWAY, 2).two_free_throws(70, HOME)
    g.foul(60, AWAY, 2)  # "1 of 3": a foul on a three
    for action in (13, 14, 15):
        g.free_throw(60, HOME, action)
    g.foul(50, AWAY, 1).two_free_throws(50, HOME)  # no shot was taken
    sample = _sample(g)
    assert sorted(_values(sample, "s2")) == [0, 0, 0, 0, 1]
    assert np.mean(_values(sample, "s2")) == pytest.approx(0.2)


def test_the_foul_behind_free_throws() -> None:
    def fouls(g: Game) -> int:
        return int(sum(_values(_sample(g), "s2")))

    # The nearest earlier foul by the other team at the same clock.
    assert fouls(Game().foul(60, AWAY, 2, margin=0).two_free_throws(60, HOME)) == 1
    assert fouls(Game().foul(60, AWAY, 2).foul(60, AWAY, 1).two_free_throws(60, HOME)) == 0
    assert fouls(Game().foul(60, AWAY, 1).foul(60, AWAY, 2).two_free_throws(60, HOME)) == 1
    assert fouls(Game().foul(60, AWAY, 2).foul(60, HOME, 1).two_free_throws(60, HOME)) == 1
    assert fouls(Game().foul(60, HOME, 2).two_free_throws(60, HOME)) == 0
    assert fouls(Game().foul(61, AWAY, 2).two_free_throws(60, HOME)) == 0
    assert fouls(Game().two_free_throws(60, HOME).foul(60, AWAY, 2)) == 0
    # Technical fouls in between are skipped; a foul of no known team is no one's.
    for code in (11, 12, 13, 16, 17, 18, 19, 25, 30, 32, 33):
        g = Game().foul(60, AWAY, 2).foul(60, AWAY, code).free_throw(60, HOME, 16)
        assert fouls(g.two_free_throws(60, HOME)) == 1, code
    assert fouls(Game().foul(60, AWAY, 2).foul(60, None, 1).two_free_throws(60, HOME)) == 1
    # Another game's foul at the same clock is not looked at, and one foul counts once.
    assert fouls(Game().foul(60, AWAY, 2).two_free_throws(60, HOME).two_free_throws(60, HOME)) == 1
    other = Game(GAME_2).foul(60, AWAY, 2)
    assert sum(_values(_sample(other, Game().two_free_throws(60, HOME)), "s2")) == 0


def test_free_throws_with_no_foul_behind_them_are_counted() -> None:
    def count(g: Game) -> int:
        return _sample(g).dropped["free_throws_without_foul"]

    assert count(Game().foul(60, AWAY, 2, margin=0).two_free_throws(60, HOME)) == 0
    assert count(Game().foul(60, AWAY, 3, margin=0).two_free_throws(60, HOME)) == 0  # any kind
    # No foul, one at another clock, one by the same team, and only a technical foul.
    assert count(Game().two_free_throws(60, HOME)) == 1
    assert count(Game().foul(61, AWAY, 2).two_free_throws(60, HOME)) == 1
    assert count(Game().foul(60, HOME, 2).two_free_throws(60, HOME)) == 1
    for code in (32, 33):
        assert count(Game().foul(60, AWAY, code).two_free_throws(60, HOME)) == 1
    # Two trips after one foul both have it behind them.
    g = Game().foul(60, AWAY, 2).two_free_throws(60, HOME).two_free_throws(60, HOME)
    assert count(g) == 0
    # Only "1 of 2", late and within 8 points before the free throw.
    g = Game()
    for action in (10, 12, 13, 14, 15, 16, 18):
        g.free_throw(60, HOME, action, margin=0)
    g.two_free_throws(121, HOME, margin=0).two_free_throws(60, HOME, margin=0, period=5)
    g.two_free_throws(60, HOME, margin=9).two_free_throws(60, AWAY, margin=-9)
    assert count(g) == 0
    assert count(g.two_free_throws(60, HOME, margin=8).two_free_throws(0, AWAY, margin=-8)) == 2


def test_trips_are_counted_by_the_code_of_the_foul_behind_them() -> None:
    assert _sample(Game().event(60, TURNOVER, HOME)).trips_by_foul_code == {"none": 0}
    g = Game()
    for clock, code in ((100, 2), (90, 28), (80, 1), (70, 2), (60, 27), (50, 9)):
        # 27 and 9 are codes that nobody expects there.
        g.foul(clock, AWAY, code, margin=0).two_free_throws(clock, HOME)
    g.foul(40, HOME, 33, margin=0).two_free_throws(40, AWAY)  # a technical is not behind a trip
    g.foul(30, AWAY, 1, margin=0).foul(30, AWAY, 2).foul(30, AWAY, 33).two_free_throws(30, HOME)
    g.two_free_throws(30, HOME)  # a second trip after the same foul
    g.two_free_throws(20, HOME)  # no foul at all
    # Only "1 of 2", late and within 8 points before the free throw.
    g.foul(10, AWAY, 2, margin=0).free_throw(10, HOME, 10).free_throw(10, HOME, 13)
    g.foul(130, AWAY, 2, margin=0).two_free_throws(130, HOME)
    g.foul(9, AWAY, 2, margin=0).two_free_throws(9, HOME, margin=9)
    g.foul(8, AWAY, 3, margin=20).two_free_throws(8, HOME, margin=8)
    sample = _sample(g, _fouled(60, HOME, 2, Game(GAME_2)))
    trips = {"1": 1, "2": 5, "3": 1, "9": 1, "27": 1, "28": 1, "none": 2}
    assert sample.trips_by_foul_code == trips
    assert list(sample.trips_by_foul_code) == list(trips)  # by code, "none" last
    assert sum(trips.values()) == sample.dropped_out_of["free_throws_without_foul"]
    assert trips["none"] == sample.dropped["free_throws_without_foul"]


def test_shooting_foul_uses_the_score_before_the_foul() -> None:
    for margin, count in ((8, 1), (9, 0), (-8, 1), (-9, 0)):
        g = Game().foul(60, AWAY, 2, margin=margin)
        g.foul(60, AWAY, 11).free_throw(60, HOME, 16)  # moves the score before "1 of 2"
        g.two_free_throws(60, HOME)
        assert sum(_values(_sample(g), "s2")) == count, margin


def test_technical_flagrant_and_clear_path_free_throws_do_not_count() -> None:
    g = Game()
    for action in range(10, 31):
        g.free_throw(60, HOME, action, made=action % 2 == 0, margin=0)
        g.rebound(59, HOME)
    sample = _sample(g)
    assert _values(sample, "ft") == [1, 0, 1, 0, 1, 0]  # codes 10 to 15
    assert _values(sample, "r_ft") == [1]  # code 15; 10 and 12 were made, 11 and 13 are not last


def test_only_the_last_free_throw_of_a_trip_can_be_rebounded() -> None:
    g = Game()
    for action in range(10, 16):
        g.free_throw(60, HOME, action, made=False, margin=0)
        g.rebound(60, AWAY if action == 12 else HOME)
    assert _values(_sample(g), "r_ft") == [1, 0, 1]


def test_rebound_rules() -> None:
    g = Game()
    g.shot(100, HOME, 2, margin=0).foul(99, AWAY, 3).rebound(99, HOME)  # by the offense
    g.shot(98, HOME, 2).rebound(97, AWAY)
    g.shot(90, AWAY, 3).rebound(89, AWAY)  # a team rebound is a row like any other
    g.shot(80, HOME, 2).shot(79, HOME, 2, made=True, margin=0).rebound(78, HOME)  # none in time
    g.shot(70, HOME, 3, margin=0).free_throw(70, AWAY, 16).rebound(69, HOME)  # nor here
    g.shot(60, AWAY, 2, margin=0).rebound(59, None)  # a row without a team counts as none
    g.shot(50, AWAY, 2).event(49, TURNOVER, AWAY).event(48, REPLAY).rebound(48, HOME)
    g.shot(3, HOME, 2).rebound(1, HOME)
    g.shot(1, HOME, 3).rebound(0, HOME)
    sample = _sample(g)
    assert _values(sample, "r2") == [1, 0, 0, 1]
    assert _values(sample, "r3") == [1]
    assert sample.dropped["misses_without_rebound"] == 3
    assert sample.dropped["rebounds_at_zero"] == 1


def test_a_rebound_in_the_next_period_or_game_does_not_count() -> None:
    first = Game(GAME).shot(1, HOME, 2, margin=0).rebound(300, HOME, period=5)
    second = Game(GAME_2).shot(1, HOME, 2, margin=0)
    third = Game(GAME_3).rebound(90, HOME)
    sample = _sample(first, second, third)
    assert _values(sample, "r2") == [] and sample.dropped["misses_without_rebound"] == 2


def test_dropped_misses_are_those_the_rates_would_have_used() -> None:
    g = Game()
    g.shot(60, HOME, 2, margin=9).shot(60, HOME, 3, margin=0, feet=40.0)
    g.free_throw(60, HOME, 11, made=False, margin=0).free_throw(60, HOME, 16, made=False)
    g.shot(130, HOME, 2, margin=0).shot(50, HOME, 2, made=True, margin=0)
    assert _sample(g).dropped["misses_without_rebound"] == 0


def test_turnover_rate_leaves_out_shot_clock_violations() -> None:
    g = Game().event(60, TURNOVER, HOME)
    g.possession(HOME, 100, 80, 2, turnovers=1)
    g.possession(AWAY, 80, 56, -2, turnovers=1, violation=True)
    g.possession(HOME, 56, 50, 2).possession(AWAY, 50, 50, -2, violation=True)
    # None of these is a close late possession.
    g.possession(HOME, 121, 100, 2, turnovers=1).possession(HOME, 50, 40, 9, turnovers=1)
    g.possession(HOME, 60, 40, 2, turnovers=1, period=3)
    g.possession(HOME, 60, 40, 2, turnovers=1, period=5)
    sample = _sample(g)
    assert list(sample.turnovers.value) == [1, 0, 0, 0]
    assert list(sample.seconds.value) == [20, 24, 6, 0]
    assert sample.turnovers.value.sum() / sample.seconds.value.sum() == pytest.approx(1 / 50)


def _fouled(clock: int, defense: str, code: int = 1, g: Game | None = None) -> Game:
    """A foul by ``defense`` that sends the other team to the line for two."""
    offense = AWAY if defense == HOME else HOME
    return (g or Game()).foul(clock, defense, code).two_free_throws(clock, offense)


def test_foul_wait_uses_the_first_intentional_foul_by_a_trailing_defense() -> None:
    def waits(g: Game) -> list[float]:
        return list(_sample(g).foul_wait.value)

    # Offensive foul, foul before the bonus, shooting foul, then the first that counts.
    g = Game().foul(58, HOME, 1).foul(56, AWAY, 1)
    _fouled(54, AWAY, 2, g)
    _fouled(50, AWAY, 1, g)
    _fouled(45, AWAY, 28, g)
    assert waits(g.possession(HOME, 60, 40, 3)) == [10]
    for code, found in ((1, [10]), (28, [10]), (2, []), (3, []), (14, []), (31, [])):
        assert waits(_fouled(50, AWAY, code).possession(HOME, 60, 40, 3)) == found, code
    # The offense must start ahead, by 8 at most, with 120 s or less left.
    for margin, found in ((1, [10]), (8, [10]), (0, []), (-3, []), (9, [])):
        assert waits(_fouled(50, AWAY).possession(HOME, 60, 40, margin)) == found, margin
    assert waits(_fouled(119, AWAY).possession(HOME, 120, 110, 3)) == [1]
    assert waits(_fouled(119, AWAY).possession(HOME, 121, 110, 3)) == []
    assert waits(_fouled(50, AWAY).possession(HOME, 60, 40, 3, period=3)) == []
    # Both ends of the possession count, and only the defense can foul.
    assert waits(_fouled(60, AWAY).possession(HOME, 60, 40, 3)) == [0]
    assert waits(_fouled(40, AWAY).possession(HOME, 60, 40, 3)) == [20]
    assert waits(_fouled(61, AWAY).possession(HOME, 60, 40, 3)) == []
    assert waits(_fouled(39, AWAY).possession(HOME, 60, 40, 3)) == []
    assert waits(_fouled(50, HOME).possession(HOME, 60, 40, 3)) == []


def test_each_possession_has_its_own_foul_wait() -> None:
    g = _fouled(88, HOME)
    _fouled(50, HOME, 1, g)
    g.possession(AWAY, 55, 50, 2).possession(AWAY, 95, 88, 2).possession(HOME, 88, 55, -2)
    other = _fouled(50, AWAY, 1, Game(GAME_2)).possession(HOME, 53, 50, 2)
    sample = _sample(g, other)
    waits = sorted(zip(sample.foul_wait.game, sample.foul_wait.value, strict=True))
    assert waits == [(0, 5), (0, 7), (1, 3)]


@pytest.mark.parametrize("latest_first", [False, True])
def test_possessions_sharing_a_second_count_a_foul_once(latest_first: bool) -> None:
    # TMA has the ball from 40 to 35 and from 35 to 20, with a possession of no length between.
    g = _fouled(35, AWAY)
    g.possession(HOME, 40, 35, 3).possession(AWAY, 35, 35, -3).possession(HOME, 35, 20, 3)
    if latest_first:
        g.possessions.reverse()
    sample = _sample(g)
    assert list(sample.foul_wait.value) == [5]
    # Two that start together: the one that ends first came first.
    g = _fouled(35, AWAY)
    g.possession(HOME, 35, 35, 1).possession(HOME, 35, 20, 3)
    _fouled(30, AWAY, 1, g)
    if latest_first:
        g.possessions.reverse()
    assert sorted(_sample(g).foul_wait.value) == [0, 5]


def test_a_shared_foul_belongs_to_the_first_possession_even_if_that_one_does_not_count() -> None:
    g = _fouled(35, AWAY).possession(HOME, 35, 20, 3).possession(HOME, 40, 35, 0)
    assert list(_sample(g).foul_wait.value) == []
    g = _fouled(120, AWAY).possession(HOME, 120, 110, 3).possession(HOME, 125, 120, 3)
    assert list(_sample(g).foul_wait.value) == []


def test_possession_at_zero_seconds_is_left_out() -> None:
    g = Game().event(60, TURNOVER, HOME)
    for start in (121, 120, 1, 0):
        g.possession(HOME, start, max(start - 1, 0), 2)
    sample = _sample(g)
    assert sorted(sample.possessions.start_s) == [1, 120]
    assert list(sample.seconds.value) == [1, 1]


def test_close_possessions_start_within_eight_points() -> None:
    g = Game().event(60, TURNOVER, HOME)
    for margin in range(-10, 11):
        g.possession(HOME, 60, 40, margin)
    possessions, events, _ = _tables(g)
    assert sorted(close_possessions(possessions, events).margin) == list(range(-8, 9))


def test_winner_is_the_offenses_result() -> None:
    home_wins = Game(GAME, "2021-22").event(60, TURNOVER, HOME)
    away_wins = Game(GAME_2, "2022-23", winner=AWAY).event(60, TURNOVER, HOME)
    for g in (home_wins, away_wins):
        # The margin at the start says nothing about the winner.
        g.possession(HOME, 60, 50, -4).possession(AWAY, 50, 30, 4)
    possessions, events, shots = _tables(away_wins, home_wins)
    close = close_possessions(possessions, events)
    rows = zip(close.game, close.start_s, close.margin, close.won, close.season, strict=True)
    assert sorted(rows) == [
        (0, 50, 4, False, "2021-22"),
        (0, 60, -4, True, "2021-22"),
        (1, 50, 4, True, "2022-23"),
        (1, 60, -4, False, "2022-23"),
    ]
    sample = late_sample(possessions, events, shots)
    for name in ("start_s", "margin", "won", "game", "season"):
        assert np.array_equal(getattr(sample.possessions, name), getattr(close, name))


def test_a_tied_last_score_leaves_the_game_out_of_the_possessions_only() -> None:
    def game(game_id: str, winner: str | None) -> Game:
        g = _fouled(50, AWAY, 1, Game(game_id, winner=winner).shot(60, HOME, 2, margin=0))
        g.shot(45, HOME, 3, margin=0).rebound(44, HOME)
        return g.possession(HOME, 55, 50, 3, turnovers=1).possession(AWAY, 50, 45, -3)

    games = [game(GAME, None), game(GAME_2, AWAY), game(GAME_3, None)]
    possessions, events, shots = _tables(*games)
    close = close_possessions(possessions, events)
    assert (list(close.game), list(close.won)) == ([1, 1], [False, True])
    assert games_without_winner(events) == 2
    sample = late_sample(possessions, events, shots)
    assert list(sample.possessions.game) == [1, 1]
    assert sample.dropped["games_without_winner"] == 2
    assert sample.dropped["games_without_possessions"] == 0
    # Every rate still uses all three games.
    for part in (sample.trials["p2"], sample.trials["r3"], sample.threes["p3"], sample.foul_wait):
        assert list(part.game) == [0, 1, 2]
    for part in (sample.trials["ft"], sample.turnovers, sample.seconds):
        assert list(part.game) == [0, 0, 1, 1, 2, 2]
    assert list(sample.turnovers.value) == [1, 0] * 3

    nobody = close_possessions(*_tables(games[0])[:2])
    assert len(nobody.won) == 0 and nobody.won.dtype == np.bool_


def test_a_tie_before_overtime_has_a_winner() -> None:
    # The second game of the fixture is 4-4 after the fourth quarter and ends 5-7.
    events = read_events(FIXTURES / "nbastats_small.csv")
    assert games_without_winner(events) == 0
    assert games_without_winner(events.filter(pl.col("period") <= 4)) == 1


def test_a_possession_of_an_unknown_game_or_team_is_an_error() -> None:
    g = Game().event(60, TURNOVER, HOME).possession(HOME, 60, 50, 0)
    possessions, events, _ = _tables(g)
    with pytest.raises(ValueError, match=GAME_2):
        close_possessions(possessions.with_columns(pl.lit(GAME_2).alias("game_id")), events)
    third_team = possessions.with_columns(pl.lit("TMZ").alias("defense"))
    with pytest.raises(ValueError, match=GAME):
        close_possessions(third_team, events)
    with pytest.raises(ValueError, match=GAME):  # a tied game's teams are checked too
        close_possessions(third_team, _tables(Game(winner=None).event(60, TURNOVER, HOME))[1])


@pytest.mark.parametrize("start", [60, 600])
def test_an_unknown_game_is_an_error_before_any_array_is_built(start: int) -> None:
    known = Game().event(60, TURNOVER, HOME).possession(HOME, 60, 50, 0)
    unknown = Game(GAME_2).possession(HOME, start, 50, 0)
    possessions, events, shots = _tables(known, unknown)
    events = events.filter(pl.col("game_id") == GAME)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a missing code cast to a whole number would warn
        with pytest.raises(ValueError, match=GAME_2):
            late_sample(possessions, events, shots)
        with pytest.raises(ValueError, match=GAME_2):
            close_possessions(possessions, events)


def test_attempts_with_no_known_team_are_counted() -> None:
    g = Game()
    for _ in range(2):
        g.shot(60, HOME, 2, made=True, margin=0).shot(60, HOME, 3).rebound(59, HOME)
        g.free_throw(50, HOME, 10)
    g.free_throw(50, HOME, 16).shot(130, HOME, 2).shot(60, HOME, 2, period=5)
    assert _sample(g).dropped["attempts_without_team"] == 0
    for e in (*g.events[:4], *g.events[-3:]):
        e["team"] = None
    g.events[1]["team"] = "TMZ"  # neither side
    sample = _sample(g)
    # A two, a three and a free throw; code 16, 130 s and overtime never count.
    assert sample.dropped["attempts_without_team"] == 3
    assert _values(sample, "p2") == _values(sample, "ft") == _values(sample, "r3") == [1]
    assert _threes(sample)["p3"] == [False]


def test_game_without_possessions_keeps_its_events() -> None:
    silent = _fouled(50, AWAY, 1, Game(GAME).shot(60, HOME, 2, made=True, margin=0))
    silent.shot(40, HOME, 2, margin=0).rebound(39, HOME)
    played = _fouled(50, AWAY, 1, Game(GAME_2).shot(60, HOME, 2, margin=0).rebound(59, AWAY))
    played.possession(HOME, 58, 50, 4)
    sample = _sample(played, silent)
    assert list(sample.game_ids) == [GAME, GAME_2]
    assert sample.dropped["games_without_possessions"] == 1
    p2, r2, ft = (sample.trials[name] for name in ("p2", "r2", "ft"))
    assert (list(p2.value), list(p2.game)) == ([1, 0, 0], [0, 0, 1])
    assert (list(r2.value), list(r2.game)) == ([1, 0], [0, 1])
    assert list(ft.game) == [0, 0, 1, 1]
    for part in (sample.turnovers, sample.seconds, sample.foul_wait, sample.possessions):
        assert list(part.game) == [1]


def test_seasons_whose_orders_overlap_stay_apart() -> None:
    # `order` restarts in every file, so two games can hold the same one.
    def game(game_id: str) -> Game:
        g = _fouled(50, AWAY, 1, Game(game_id).shot(60, HOME, 2, margin=0).rebound(59, HOME))
        return _fouled(40, AWAY, 2, g).possession(HOME, 55, 50, 3)

    sample = _sample(game(GAME), game(GAME_2))
    assert list(sample.trials["s2"].game) == [0, 0, 1, 1]
    assert sorted(_values(sample, "s2")) == [0, 0, 1, 1]
    assert _values(sample, "r2") == [1, 1]
    assert list(sample.foul_wait.value) == [5, 5]


def test_possession_keys_with_two_records_are_counted() -> None:
    g = Game().event(60, TURNOVER, HOME)
    g.possession(HOME, 60, 60, 2, records=2).possession(AWAY, 60, 60, -2)
    g.possession(HOME, 130, 130, 2, records=2).possession(HOME, 0, 0, 2, records=2)
    g.possession(HOME, 60, 60, 2, period=1, records=2)
    assert _sample(g).dropped["possessions_with_two_records"] == 1
    g.possession(HOME, 50, 50, 20, records=2)  # any margin
    assert _sample(g).dropped["possessions_with_two_records"] == 2


def test_a_game_with_early_possessions_only_has_possessions() -> None:
    g = Game().event(60, TURNOVER, HOME).possession(HOME, 60, 50, 2, period=1)
    assert _sample(g).dropped["games_without_possessions"] == 0


def test_wrong_score_steps_count_at_any_margin() -> None:
    g = Game().shot(60, HOME, 2, made=True, margin=20).free_throw(50, HOME, 16)
    assert _sample(g).dropped["makes_with_wrong_score"] == 0
    g.events[0]["home_after"] -= 1
    g.events[1]["away_after"] += 1
    assert _sample(g).dropped["makes_with_wrong_score"] == 2
    g.events[0]["team"] = None  # a make of no known team fits no step
    g.events[0]["home_after"] += 1
    assert _sample(g).dropped["makes_with_wrong_score"] == 2


def test_wrong_score_steps_agree_with_the_layout_check() -> None:
    events = read_events(FIXTURES / "nbastats_score_steps.csv")
    none = pl.DataFrame(schema=POSSESSION_SCHEMA)
    expected = first_quarter_layout(none, events)["score_steps_wrong"]
    assert expected == 10
    late = events.with_columns(pl.lit(4, pl.Int64).alias("period"), pl.col("seconds_left") - 600)
    shots = pl.DataFrame(schema=CANONICAL_SCHEMA)
    assert late_sample(none, late, shots).dropped["makes_with_wrong_score"] == expected
    early = late.with_columns(pl.col("seconds_left") + 121)
    assert late_sample(none, early, shots).dropped["makes_with_wrong_score"] == 0


def test_every_count_is_present_and_whole() -> None:
    sample = _sample(Game().event(60, TURNOVER, HOME))
    assert dict(sample.dropped) == {
        "events_without_shot": 0,
        "shots_without_event": 0,
        "misses_without_rebound": 0,
        "rebounds_at_zero": 0,
        "free_throws_without_foul": 0,
        "attempts_without_team": 0,
        "makes_with_wrong_score": 0,
        "possessions_with_two_records": 0,
        "games_without_possessions": 1,
        "games_without_winner": 0,
    }
    assert list(sample.dropped_out_of) == list(sample.dropped)
    of_games = {"games_without_possessions": 1, "games_without_winner": 1}
    assert sample.dropped_out_of == dict.fromkeys(sample.dropped, 0) | of_games
    for counts in (sample.dropped, sample.dropped_out_of, sample.trips_by_foul_code):
        assert all(type(n) is int for n in counts.values())


def test_each_dropped_count_has_what_it_is_out_of() -> None:
    g = Game().shot(100, HOME, 2, margin=0).rebound(99, AWAY).shot(90, HOME, 3, margin=0)
    g.shot(80, HOME, 3, margin=0, feet=40.0)  # in no rate, so its miss needs no rebound
    g.shot(70, HOME, 2, made=True, margin=12)
    g.two_free_throws(60, HOME, margin=0).free_throw(50, HOME, 16)
    g.free_throw(45, HOME, 12, made=False, margin=0).rebound(0, HOME)
    g.shot(130, HOME, 2, made=True, margin=0).shot(60, HOME, 2, made=True, period=3)
    for start, margin in ((130, 0), (100, 0), (90, 12), (0, 0)):
        g.possession(HOME, start, max(start - 10, 0), margin, records=2)
    other = Game(GAME_2).event(60, TURNOVER, HOME)
    sample = _sample(g, other)
    assert sample.dropped_out_of == {
        "events_without_shot": 3,  # field goals within 8 points
        "shots_without_event": 4,  # field goals at any margin
        "misses_without_rebound": 3,  # at 100, 90 and 45 s
        "rebounds_at_zero": 3,
        "free_throws_without_foul": 1,
        "attempts_without_team": 7,  # four field goals and three free throws of a trip
        "makes_with_wrong_score": 4,  # one field goal and three free throws, one technical
        "possessions_with_two_records": 2,
        "games_without_possessions": 2,
        "games_without_winner": 2,
    }
    assert sample.dropped["misses_without_rebound"] == sample.dropped["rebounds_at_zero"] == 1
    # A shot without a place and an attempt without a team stay in the number counted from.
    g.shots[0]["distance_ft"] = None
    g.events[0]["team"] = None
    changed = _sample(g, other)
    assert changed.dropped["attempts_without_team"] == 1
    assert changed.dropped_out_of["attempts_without_team"] == 7


def test_array_types() -> None:
    for sample in (_sample(Game().event(60, TURNOVER, HOME)), _sample(_full_game(GAME))):
        counted = [*sample.trials.values(), sample.turnovers, sample.seconds, sample.foul_wait]
        assert all(c.value.dtype == np.float64 and c.game.dtype == np.int64 for c in counted)
        for threes in sample.threes.values():
            assert threes.made.dtype == np.bool_ and threes.game.dtype == np.int64
            assert threes.shooter_id.dtype.kind == "U" and threes.corner.dtype == np.bool_
            assert threes.distance_ft.dtype == np.float64
        close = sample.possessions
        assert close.start_s.dtype == close.margin.dtype == close.game.dtype == np.int64
        assert close.won.dtype == np.bool_ and close.season.dtype.kind == "U"
        assert sample.game_ids.dtype.kind == "U"


def _full_game(game_id: str, shift: int = 0) -> Game:
    """A game with a make and a miss for every rate; ``shift`` changes the foul's wait."""
    g = Game(game_id)
    for clock, made in ((90, True), (80, False), (3, True), (2, False)):
        g.shot(clock, HOME, 2, made=made, margin=0).rebound(clock - 1, HOME if clock > 4 else AWAY)
        g.shot(clock, HOME, 3, made=made, margin=0).rebound(clock - 1, HOME if clock > 4 else AWAY)
    g.shot(20, HOME, 3, made=True, margin=-5).shot(19, HOME, 3, margin=-4).rebound(18, AWAY)
    g.foul(15, AWAY, 2).two_free_throws(15, HOME)
    g.foul(14 - shift, AWAY, 1).free_throw(14 - shift, HOME, 11)
    g.free_throw(14 - shift, HOME, 12, made=False).rebound(13 - shift, HOME)
    g.free_throw(10 - shift, HOME, 10, made=False).rebound(9 - shift, AWAY)
    return g.possession(HOME, 16, 8, 2, turnovers=1).possession(AWAY, 60, 40, -2)


def test_a_game_counted_twice_equals_a_copy_of_it() -> None:
    a, b, c = _full_game(GAME), _full_game(GAME_2, shift=1), _full_game(GAME_3, shift=4)
    b.shot(30, HOME, 2, made=True, margin=0)
    c.shot(30, AWAY, 3, margin=0).rebound(29, AWAY)
    copy = _full_game("nba:0022200909")
    assert estimate_rates(_sample(a, b, c), [2, 0, 1]) == estimate_rates(_sample(a, c, copy))
    assert estimate_rates(_sample(a, b, c), [1, 1, 1]) == estimate_rates(_sample(a, b, c))
