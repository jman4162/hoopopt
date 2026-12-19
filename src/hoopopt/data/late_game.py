"""Late-game samples from the possession, event and shot tables.

Implements the definitions of Amendment 2 in ``experiments/multi_point/preregistration.md``. Late
means the fourth quarter with 120 s or less on the recorded clock, and close means within 8
points. Events are filtered on the score before them, seen from the team taking the action.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from hoopopt.data.possessions import (
    _FREE_THROW,
    _MADE_SHOT,
    _MISSED_SHOT,
    _REBOUND,
    _require,
    final_margins,
)
from hoopopt.shots.adjusted import corner_three
from hoopopt.simulation.rates import ClosePossessions, Counted, LateSample, LateThrees

_LATE_S = 120
_CLOSE_POINTS = 8
_END_S = 3
_MUST_S = 24
_MUST_MARGIN = -3
_DEEP_FT = 34.0

_FOUL = 6
_FIELD_GOALS = (_MADE_SHOT, _MISSED_SHOT)
# Action codes (EVENTMSGACTIONTYPE). Free throws: 10 is "1 of 1", 11 "1 of 2", 12 "2 of 2", 13 to
# 15 "of 3"; 16 and up are technical, flagrant or clear-path.
_TRIP_CODES = (10, 11, 12, 13, 14, 15)
_FIRST_OF_TWO = 11
_LAST_OF_TRIP = (10, 12, 15)
_SHOOTING_FOUL = 2
_INTENTIONAL_FOULS = (1, 28)  # personal foul, personal take foul
_TECHNICAL_FOULS = (11, 12, 13, 16, 17, 18, 19, 25, 30, 32, 33)

_FOURTH = pl.col("period") == 4
_LATE_START = _FOURTH & pl.col("start_s").is_between(1, _LATE_S)
_CLOSE_START = pl.col("start_margin").abs() <= _CLOSE_POINTS


def _game_codes(events: pl.DataFrame) -> pl.DataFrame:
    """``game_id`` in sorted order and ``game``, its position."""
    ids = events.select(pl.col("game_id").unique().sort())
    return ids.with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias("game"))


def _close_late(possessions: pl.DataFrame, games: pl.DataFrame) -> pl.DataFrame:
    """Close late possessions with the columns of ``games``, in time order within a game.

    Raises ``ValueError`` if any possession, late or not, is of a game that ``games`` lacks.
    """
    known = possessions["game_id"].is_in(games["game_id"].to_list())
    _require(known, possessions, "a possession's game has no events")
    return (
        possessions.filter(_LATE_START & _CLOSE_START)
        .join(games, on="game_id", how="left")
        .sort("game", "start_s", "end_s", "order", descending=[False, True, True, False])
    )


def games_without_winner(events: pl.DataFrame) -> int:
    """Number of games whose last recorded score is tied, so that the record names no winner.

    ``events`` comes from ``read_events``. ``close_possessions`` leaves these games out.
    """
    return int((final_margins(events)["home_margin"] == 0).sum())


def close_possessions(possessions: pl.DataFrame, events: pl.DataFrame) -> ClosePossessions:
    """Fourth-quarter possessions that start with 1 to 120 s left and within 8 points.

    The tables come from ``read_possessions`` and ``read_events``. ``start_s`` is in seconds left
    and ``margin`` in points, from the offense's side. ``won`` is the offense's result at the
    game's last recorded score, overtime included. A game whose last recorded score is tied has no
    winner, and its possessions are left out; ``games_without_winner`` counts such games. ``game``
    codes are positions in the sorted game IDs of ``events``. No shot is read.

    Raises ``ValueError``, naming the game, if a possession's game is not in ``events`` or a
    possession's defense is neither of its game's teams.
    """
    games = _game_codes(events).join(final_margins(events), on="game_id")
    rows = _close_late(possessions, games).with_columns(
        pl.when(pl.col("defense") == pl.col("away_team"))
        .then(pl.col("home_margin") > 0)
        .when(pl.col("defense") == pl.col("home_team"))
        .then(pl.col("home_margin") < 0)
        .alias("won")
    )
    _require(rows["won"].is_not_null(), rows, "a possession's defense is not a team of its game")
    rows = rows.filter(pl.col("home_margin") != 0)
    return ClosePossessions(
        start_s=rows["start_s"].to_numpy().astype(np.int64),
        margin=rows["start_margin"].to_numpy().astype(np.int64),
        won=rows["won"].to_numpy().astype(np.bool_),
        game=rows["game"].to_numpy().astype(np.int64),
        season=rows["season"].to_numpy().astype(np.str_),
    )


def _fourth_quarter(events: pl.DataFrame, codes: pl.DataFrame) -> pl.DataFrame:
    """Fourth-quarter events in file order, with what the filters need.

    Adds ``game``; ``opponent``, the other team; ``margin``, the score before the event from the
    side of its team, in points; and ``right_step``, whether the score rose by the event's
    ``points`` for its own team only. ``opponent`` and ``margin`` are null without a team.
    """
    at_home = pl.col("team") == pl.col("home_team")
    away = pl.col("team") == pl.col("away_team")
    home_lead = pl.col("home_before") - pl.col("away_before")
    home_step = pl.col("home_after") - pl.col("home_before")
    away_step = pl.col("away_after") - pl.col("away_before")
    return (
        events.filter(_FOURTH)
        .join(codes, on="game_id", how="left")
        .sort("game", "order")
        .with_columns(
            pl.when(at_home).then("away_team").when(away).then("home_team").alias("opponent"),
            pl.when(at_home).then(home_lead).when(away).then(-home_lead).alias("margin"),
            (
                (home_step == pl.col("points") * at_home) & (away_step == pl.col("points") * away)
            ).alias("right_step"),
        )
    )


def _attempts(fourth: pl.DataFrame) -> pl.DataFrame:
    """Late shots and free throws, each with what the next play says about a rebound.

    ``rebounded`` is whether the next shot, free throw or rebound of the quarter is a rebound by a
    known team, ``rebound_s`` its clock in seconds and ``offense_rebound`` whether the shooting
    team has it.
    """
    plays = fourth.filter(pl.col("type").is_in((*_FIELD_GOALS, _FREE_THROW, _REBOUND)))
    following = pl.col("type", "team", "seconds_left").shift(-1).over("game").name.prefix("next_")
    return (
        plays.with_columns(following)
        .filter((pl.col("type") != _REBOUND) & (pl.col("seconds_left") <= _LATE_S))
        .with_columns(
            ((pl.col("next_type") == _REBOUND) & pl.col("next_team").is_not_null())
            .fill_null(False)
            .alias("rebounded"),
            pl.col("next_seconds_left").alias("rebound_s"),
            (pl.col("next_team") == pl.col("team")).alias("offense_rebound"),
        )
    )


def _fouls_behind_trips(fourth: pl.DataFrame) -> pl.DataFrame:
    """The foul behind each late free throw "1 of 2", one row per free throw that has one.

    The foul is the nearest earlier one by the other team at the same clock, technical fouls
    skipped. ``trip`` is the free throw's ``order``.
    """
    late = fourth.filter(pl.col("seconds_left") <= _LATE_S)
    trips = late.filter((pl.col("type") == _FREE_THROW) & (pl.col("action") == _FIRST_OF_TWO))
    return (
        late.filter((pl.col("type") == _FOUL) & ~pl.col("action").is_in(_TECHNICAL_FOULS))
        .join(
            trips.select(
                "game",
                "seconds_left",
                pl.col("opponent").alias("team"),
                pl.col("order").alias("trip"),
            ),
            on=["game", "seconds_left", "team"],
        )
        .filter(pl.col("order") < pl.col("trip"))
        .sort("game", "order")
        .unique(["game", "trip"], keep="last", maintain_order=True)
    )


def _trips_by_foul_code(trips: pl.DataFrame, behind: pl.DataFrame) -> dict[str, int]:
    """Number of ``trips`` by the action code of the foul behind them, and "none" without one.

    ``trips`` are free throws "1 of 2" and ``behind`` comes from ``_fouls_behind_trips``.
    """
    of_trip = behind.select("game", order="trip", foul="action")
    code = trips.join(of_trip, on=["game", "order"], how="left")["foul"]
    known = code.drop_nulls()
    return {
        **{str(c): int((known == c).sum()) for c in known.unique().sort().to_list()},
        "none": code.null_count(),
    }


def _foul_waits(possessions: pl.DataFrame, fouls: pl.DataFrame) -> pl.DataFrame:
    """Seconds (``wait``) from the start of a close late possession to its intentional foul.

    The offense leads at the start, and the first such foul by the defense counts. A foul that
    fits two possessions of the quarter belongs to the one that came first in the game.
    """
    fits = (
        fouls.filter(pl.col("action").is_in(_INTENTIONAL_FOULS))
        .select("game", "game_id", "seconds_left", pl.col("team").alias("defense"), foul="order")
        .join(possessions.filter(_FOURTH), on=["game_id", "defense"])
        .filter(pl.col("seconds_left").is_between(pl.col("end_s"), pl.col("start_s")))
    )
    return (
        fits.sort("game", "foul", "start_s", "end_s", descending=[False, False, True, True])
        .unique(["game", "foul"], keep="first", maintain_order=True)
        .unique(["game", "order"], keep="first", maintain_order=True)
        .filter(_LATE_START & _CLOSE_START & (pl.col("start_margin") > 0))
        .with_columns((pl.col("start_s") - pl.col("seconds_left")).alias("wait"))
    )


def _counted(rows: pl.DataFrame, value: pl.Expr) -> Counted:
    return Counted(
        value=rows.select(value.cast(pl.Float64)).to_series().to_numpy().astype(np.float64),
        game=rows["game"].to_numpy().astype(np.int64),
    )


def _late_threes(rows: pl.DataFrame) -> LateThrees:
    return LateThrees(
        made=(rows["type"] == _MADE_SHOT).to_numpy().astype(np.bool_),
        game=rows["game"].to_numpy().astype(np.int64),
        shooter_id=rows["shooter_id"].to_numpy().astype(np.str_),
        distance_ft=rows["distance_ft"].to_numpy().astype(np.float64),
        corner=corner_three(rows["y_ft"].to_numpy()),
    )


def late_sample(possessions: pl.DataFrame, events: pl.DataFrame, shots: pl.DataFrame) -> LateSample:
    """Collect every late-game trial the rates need. ``LateSample`` describes the parts.

    The tables come from ``read_possessions``, ``read_events`` and ``read_shots`` and hold the
    training seasons only. The test season goes through ``close_possessions``, which reads no shot.
    A shot's worth and place come from ``shots``, matched on game and event number; its clock
    (seconds), score (points) and outcome come from ``events``. Threes from 34 ft or farther are
    left out. ``game`` codes are positions in the sorted game IDs of ``events``.

    A game whose last recorded score is tied is left out of ``possessions``, as in
    ``close_possessions``, and counts in every other part.

    In ``dropped`` and ``dropped_out_of``, four counts cover only plays within 8 points:
    ``events_without_shot``, ``misses_without_rebound``, ``rebounds_at_zero`` and
    ``free_throws_without_foul``. The others cover any margin: ``shots_without_event``,
    ``attempts_without_team`` (which have no margin), ``makes_with_wrong_score``,
    ``possessions_with_two_records``, ``games_without_possessions`` and ``games_without_winner``.

    Raises ``ValueError``, naming the game, if the shot table uses an event number twice, and for
    the reasons given in ``close_possessions``.
    """
    key = ["game_id", "event_id"]
    _require(~shots.select(key).is_duplicated(), shots, "two shots have the same event number")
    codes = _game_codes(events)
    fourth = _fourth_quarter(events, codes)
    attempts = _attempts(fourth)
    # Technical, flagrant and clear-path free throws are in no rate.
    can_count = pl.col("type").is_in(_FIELD_GOALS) | pl.col("action").is_in(_TRIP_CODES)
    no_team = attempts.filter(can_count & pl.col("opponent").is_null())
    close = attempts.filter(pl.col("margin").abs() <= _CLOSE_POINTS)

    placed = shots.select(*key, "official_points", "shooter_id", "distance_ft", "y_ft").drop_nulls()
    field_goals = (
        close.filter(pl.col("type").is_in(_FIELD_GOALS))
        .join(placed, on=key, how="left")
        .sort("game", "order")
    )
    twos = field_goals.filter(pl.col("official_points") == 2)
    threes = field_goals.filter(
        (pl.col("official_points") == 3) & (pl.col("distance_ft") < _DEEP_FT)
    )
    free_throws = close.filter(
        (pl.col("type") == _FREE_THROW) & pl.col("action").is_in(_TRIP_CODES)
    )
    last_free_throws = free_throws.filter(pl.col("action").is_in(_LAST_OF_TRIP))

    at_end = pl.col("seconds_left") <= _END_S
    must = ~at_end & (pl.col("seconds_left") <= _MUST_S) & (pl.col("margin") <= _MUST_MARGIN)
    made = pl.col("type") == _MADE_SHOT

    behind = _fouls_behind_trips(fourth)
    fouls = behind.unique(["game", "order"], keep="first", maintain_order=True)
    shooting_fouls = fouls.filter(
        (pl.col("action") == _SHOOTING_FOUL) & (pl.col("margin").abs() <= _CLOSE_POINTS)
    )
    two_point_tries = pl.concat(
        [twos.select("game", foul=pl.lit(False)), shooting_fouls.select("game", foul=pl.lit(True))]
    ).sort("game", maintain_order=True)

    misses = {
        name: rows.filter("is_miss")
        for name, rows in (("r2", twos), ("r3", threes), ("r_ft", last_free_throws))
    }
    in_time = pl.col("rebounded") & (pl.col("rebound_s") > 0)
    at_zero = pl.col("rebounded") & (pl.col("rebound_s") == 0)

    close_late = _close_late(possessions, codes)
    # A shot-clock violation is one of its possession's turnovers.
    other_turnovers = (pl.col("turnovers") - pl.col("clock_violation").cast(pl.Int64)).clip(0)

    late_shots = shots.filter(_FOURTH & (pl.col("period_seconds_left") <= _LATE_S))
    all_field_goals = events.filter(pl.col("type").is_in(_FIELD_GOALS))
    scored = attempts.filter(~pl.col("is_miss"))
    first_of_two = free_throws.filter(pl.col("action") == _FIRST_OF_TWO)
    trips = _trips_by_foul_code(first_of_two, behind)
    n_misses = sum(rows.height for rows in misses.values())
    silent_games = codes.join(possessions, on="game_id", how="anti")
    return LateSample(
        game_ids=codes["game_id"].to_numpy().astype(np.str_),
        trials={
            "p2": _counted(twos.filter(~at_end), made),
            "p2_end": _counted(twos.filter(at_end), made),
            "s2": _counted(two_point_tries, pl.col("foul")),
            "ft": _counted(free_throws, ~pl.col("is_miss")),
            **{
                name: _counted(rows.filter(in_time), pl.col("offense_rebound"))
                for name, rows in misses.items()
            },
        },
        threes={
            "p3": _late_threes(threes.filter(~at_end & ~must)),
            "p3_must": _late_threes(threes.filter(must)),
            "p3_end": _late_threes(threes.filter(at_end)),
        },
        turnovers=_counted(close_late, other_turnovers),
        seconds=_counted(close_late, pl.col("start_s") - pl.col("end_s")),
        foul_wait=_counted(_foul_waits(possessions, fouls), pl.col("wait")),
        possessions=close_possessions(possessions, events),
        dropped={
            "events_without_shot": field_goals["official_points"].null_count(),
            "shots_without_event": late_shots.join(all_field_goals, on=key, how="anti").height,
            "misses_without_rebound": sum(
                rows.filter(~pl.col("rebounded")).height for rows in misses.values()
            ),
            "rebounds_at_zero": sum(rows.filter(at_zero).height for rows in misses.values()),
            "free_throws_without_foul": trips["none"],
            "attempts_without_team": no_team.height,
            "makes_with_wrong_score": scored.height - scored.filter(pl.col("right_step")).height,
            "possessions_with_two_records": possessions.filter(
                _LATE_START & (pl.col("records") > 1)
            ).height,
            "games_without_possessions": silent_games.height,
            "games_without_winner": games_without_winner(events),
        },
        dropped_out_of={
            "events_without_shot": field_goals.height,
            "shots_without_event": late_shots.height,
            "misses_without_rebound": n_misses,
            "rebounds_at_zero": n_misses,
            "free_throws_without_foul": first_of_two.height,
            "attempts_without_team": attempts.filter(can_count).height,
            "makes_with_wrong_score": scored.height,
            "possessions_with_two_records": possessions.filter(_LATE_START).height,
            "games_without_possessions": codes.height,
            "games_without_winner": codes.height,
        },
        trips_by_foul_code=trips,
    )
