"""Readers for the possession (pbpstats) and play-by-play (nbastats) files of nba_data.

Error messages name a game and a column and never print a cell, so a failed read of a late row
shows nothing about the result.
"""

from __future__ import annotations

import io
from pathlib import Path

import polars as pl

from hoopopt.data.adapters import _read_csv_bytes

# Event types (EVENTMSGTYPE) in nbastats. Each of these five belongs to a team.
_MADE_SHOT, _MISSED_SHOT, _FREE_THROW, _REBOUND, _TURNOVER = 1, 2, 3, 4, 5
_TEAM_TYPES = (_MADE_SHOT, _MISSED_SHOT, _FREE_THROW, _REBOUND, _TURNOVER)

_POSSESSION_KEY = ("game_id", "period", "defense", "start_s", "end_s")
# "Team Turnover: Shot Clock", and "Team Turnover : Shot Clock Turnover" in a few 2022-23 games.
_CLOCK_VIOLATION = r"Turnover ?: Shot Clock"


def _read_regular_season(path: Path, id_column: str) -> pl.DataFrame:
    """Read every column as text, keep regular-season games, and add ``season`` and ``game_id``.

    Empty cells become null. Some seasons leave them bare and others write ``""``.
    """
    raw = pl.read_csv(io.BytesIO(_read_csv_bytes(path)), infer_schema_length=0)
    gid = pl.col(id_column).str.zfill(10)
    start_year = 2000 + gid.str.slice(3, 2).cast(pl.Int32)
    end_year = ((start_year + 1) % 100).cast(pl.Utf8).str.zfill(2)
    return raw.filter(gid.str.slice(2, 1) == "2").select(
        pl.concat_str(start_year.cast(pl.Utf8), pl.lit("-"), end_year).alias("season"),
        ("nba:" + gid).alias("game_id"),
        pl.exclude(id_column).replace("", None),
    )


def _require(ok: pl.Series, df: pl.DataFrame, message: str) -> None:
    """Raise ``ValueError`` naming the game of the first row where ``ok`` is false or null."""
    bad = (~ok.fill_null(False)).arg_true()
    if len(bad):
        raise ValueError(f"{message} (game {df['game_id'][bad[0]]}, {len(bad)} in all)")


def _integers(df: pl.DataFrame, column: str) -> pl.Series:
    """Whole numbers from text such as "-6" or "-6.0"."""
    values = df[column].cast(pl.Float64, strict=False)
    whole = values.is_finite() & (values == values.floor())
    _require(whole, df, f"{column} is not a whole number")
    return values.cast(pl.Int64)


def _clock_seconds(df: pl.DataFrame, column: str) -> pl.Series:
    """Seconds left in the period from an "MM:SS" clock."""
    parts = df[column].str.extract_groups(r"^(?<m>\d{1,2}):(?<s>\d{2})$").struct.unnest()
    _require(parts["s"].is_not_null(), df, f"{column} is not a clock time")
    return parts["m"].cast(pl.Int64) * 60 + parts["s"].cast(pl.Int64)


def read_possessions(path: str | Path) -> pl.DataFrame:
    """Read a pbpstats file (.tar.xz or .csv) into one row per regular-season possession.

    The source has one row per event of a possession. Rows with the same game, period, defense,
    start and end are one possession. Five that start and end in the same second hold two
    different records each; those take every value from the record listed first.

    Columns: ``season``; ``game_id`` ("nba:0022200001"); ``period`` (5 and up is overtime);
    ``defense`` (team abbreviation, the source's OPPONENT); ``start_s`` and ``end_s`` (whole
    seconds left in the period); ``start_margin`` (points, the offense's score minus the
    defense's); ``turnovers``; ``clock_violation`` (a shot-clock violation); ``records``, the number
    of different records under the key (1 for nearly every row); and ``order``, the position in the
    file. The file groups a period's possessions by defense and lists nearly all of them from the
    last to the first, so ``order`` is not time order.

    Raises ``ValueError``, naming the game, for a cell that cannot be read, a missing defense, a
    third defense in one game, or a possession with two different records that starts and ends in
    different seconds.
    """
    raw = _read_regular_season(Path(path), "GAMEID")
    rows = raw.with_columns(
        _integers(raw, "PERIOD").alias("period"),
        pl.col("OPPONENT").alias("defense"),
        _clock_seconds(raw, "STARTTIME").alias("start_s"),
        _clock_seconds(raw, "ENDTIME").alias("end_s"),
        _integers(raw, "STARTSCOREDIFFERENTIAL").alias("start_margin"),
        _integers(raw, "TURNOVERS").alias("turnovers"),
        pl.col("EVENTS").str.contains(_CLOCK_VIOLATION).fill_null(False).alias("clock_violation"),
    )
    _require(rows["defense"].is_not_null(), rows, "OPPONENT is missing")
    defenses = rows.group_by("game_id", maintain_order=True).agg(pl.col("defense").n_unique())
    _require(defenses["defense"] <= 2, defenses, "OPPONENT names a third team")

    # DESCRIPTION and URL belong to one event; every other source column to the possession.
    record = pl.struct(set(raw.columns) - {"DESCRIPTION", "URL"})
    possessions = rows.group_by(_POSSESSION_KEY, maintain_order=True).agg(
        pl.col("season", "start_margin", "turnovers", "clock_violation").first(),
        record.n_unique().cast(pl.Int64).alias("records"),
    )
    mixed = possessions.filter((pl.col("records") > 1) & (pl.col("start_s") != pl.col("end_s")))
    if mixed.height:
        game, period, defense, start_s, end_s = mixed.select(_POSSESSION_KEY).row(0)
        raise ValueError(
            f"{mixed.height} possessions longer than 0 s have two different records; the first is "
            f"game {game}, period {period}, defense {defense}, {start_s} s to {end_s} s"
        )
    return possessions.select(
        "season",
        *_POSSESSION_KEY,
        "start_margin",
        "turnovers",
        "clock_violation",
        "records",
        pl.int_range(pl.len(), dtype=pl.Int64).alias("order"),
    )


def _home_and_away(rows: pl.DataFrame) -> pl.DataFrame:
    """One row per game: ``game_id``, ``home_team``, ``away_team``.

    The home team is the team of the players whose events only HOMEDESCRIPTION describes. An
    event described on both sides, such as a turnover and its steal, does not show which side
    PLAYER1 is on.
    """
    team = pl.col("PLAYER1_TEAM_ABBREVIATION")
    home_text = pl.col("HOMEDESCRIPTION").is_not_null()
    away_text = pl.col("VISITORDESCRIPTION").is_not_null()
    home = team.filter(home_text & ~away_text).drop_nulls()
    away = team.filter(away_text & ~home_text).drop_nulls()
    games = rows.group_by("game_id", maintain_order=True).agg(
        home.first().alias("home_team"),
        away.first().alias("away_team"),
        ((home.n_unique() == 1) & (away.n_unique() == 1)).alias("one_each"),
    )
    _require(
        games["one_each"] & (games["home_team"] != games["away_team"]),
        games,
        "the descriptions do not give one home and one away team",
    )
    return games.select("game_id", "home_team", "away_team")


def read_events(path: str | Path) -> pl.DataFrame:
    """Read an nbastats file (.tar.xz or .csv) into one row per regular-season event.

    Rows stay in file order, which follows the clock; EVENTNUM order does not. The source repeats
    a few rows in full, event number included, and each such copy is dropped.

    Columns: ``season``; ``game_id``; ``event_id`` (EVENTNUM); ``order`` (position among the rows
    kept); ``period``; ``seconds_left`` (whole seconds in the period); ``type`` and ``action``
    (the source's codes); ``team`` (abbreviation of PLAYER1's team, or of the team itself for a
    team rebound or turnover, which holds the team's ID as PLAYER1_ID; null where the source names
    neither); ``is_miss`` (a missed field goal or free throw); ``points`` (what the attempt is
    worth, made or missed: 1 for a free throw, 3 for a field goal whose text says 3PT, 2 for any
    other; null for every other event); ``home_team`` and ``away_team``; and both teams' points
    before and after the event. SCORE is "visitor - home". The score before an event is the last
    SCORE on an earlier row of the same game, in any period, or 0-0. It is taken as recorded:
    ``first_quarter_layout`` counts the makes it does not fit.

    Raises ``ValueError``, naming the game, for a cell that cannot be read, an event number used
    for two different events, or a game without exactly one home and one away team.
    """
    raw = _read_regular_season(Path(path), "GAME_ID").unique(maintain_order=True)
    score = raw["SCORE"].str.extract_groups(r"^(?<away>\d+) - (?<home>\d+)$").struct.unnest()
    _require(raw["SCORE"].is_null() | score["home"].is_not_null(), raw, "SCORE cannot be read")
    rows = raw.with_columns(
        pl.int_range(pl.len(), dtype=pl.Int64).alias("order"),
        _integers(raw, "EVENTNUM").alias("event_id"),
        _integers(raw, "PERIOD").alias("period"),
        _clock_seconds(raw, "PCTIMESTRING").alias("seconds_left"),
        _integers(raw, "EVENTMSGTYPE").alias("type"),
        _integers(raw, "EVENTMSGACTIONTYPE").alias("action"),
        score["home"].cast(pl.Int64).alias("home_after"),
        score["away"].cast(pl.Int64).alias("away_after"),
    )
    reused = rows.filter(pl.struct("game_id", "event_id").is_duplicated())
    if reused.height:
        game, event = reused.select("game_id", "event_id").row(0)
        raise ValueError(f"game {game}: event {event} has rows with different contents")

    team_ids = (
        rows.filter(pl.col("PLAYER1_TEAM_ABBREVIATION").is_not_null())
        .select(
            "game_id",
            pl.col("PLAYER1_TEAM_ID").alias("PLAYER1_ID"),
            pl.col("PLAYER1_TEAM_ABBREVIATION").alias("team_by_id"),
        )
        .unique()
    )
    texts = pl.col("HOMEDESCRIPTION", "VISITORDESCRIPTION").fill_null("")
    miss_text = pl.any_horizontal(texts.str.starts_with("MISS "))
    three_text = pl.any_horizontal(texts.str.contains("3PT", literal=True))
    events = (
        rows.join(_home_and_away(rows), on="game_id", how="left")
        .join(team_ids, on=["game_id", "PLAYER1_ID"], how="left", validate="m:1")
        .sort("order")
        .with_columns(
            pl.coalesce("PLAYER1_TEAM_ABBREVIATION", "team_by_id").alias("team"),
            (
                (pl.col("type") == _MISSED_SHOT) | ((pl.col("type") == _FREE_THROW) & miss_text)
            ).alias("is_miss"),
            pl.when(pl.col("type") == _FREE_THROW)
            .then(1)
            .when(pl.col("type").is_in((_MADE_SHOT, _MISSED_SHOT)))
            .then(pl.when(three_text).then(3).otherwise(2))
            .cast(pl.Int64)
            .alias("points"),
            pl.col("home_after", "away_after").forward_fill().over("game_id").fill_null(0),
        )
        .with_columns(
            pl.col("home_after").shift(1).over("game_id").fill_null(0).alias("home_before"),
            pl.col("away_after").shift(1).over("game_id").fill_null(0).alias("away_before"),
        )
    )
    return events.select(
        "season",
        "game_id",
        "event_id",
        "order",
        "period",
        "seconds_left",
        "type",
        "action",
        "team",
        "is_miss",
        "points",
        "home_team",
        "away_team",
        "home_before",
        "away_before",
        "home_after",
        "away_after",
    )


def final_margins(events: pl.DataFrame) -> pl.DataFrame:
    """Final result of each game: ``game_id``, ``home_team``, ``away_team``, ``home_margin``.

    ``home_margin`` is in points, home minus away, at the game's last recorded score, overtime
    included.
    """
    return (
        events.sort("order")
        .group_by("game_id", maintain_order=True)
        .agg(
            pl.col("home_team", "away_team").first(),
            (pl.col("home_after") - pl.col("away_after")).last().alias("home_margin"),
        )
    )


def _margin_agreement(possessions: pl.DataFrame, events: pl.DataFrame) -> float:
    """Share of ``start_margin`` values equal to a score that stood in the start second.

    ``possessions`` carries ``side``: 1 when the home team has the ball, -1 when the visitors do,
    null when the defense is not known. Both tables hold one period. A possession with no event
    at or before its start does not agree.
    """
    home_margin = pl.col("start_margin") * pl.col("side")
    so_far = (
        possessions.select("game_id", "start_s", home_margin.alias("margin"))
        .with_row_index("possession")
        .join(
            events.select(
                "game_id",
                "order",
                "seconds_left",
                (pl.col("home_before") - pl.col("away_before")).alias("before"),
                (pl.col("home_after") - pl.col("away_after")).alias("after"),
            ),
            on="game_id",
        )
        .filter(pl.col("seconds_left") >= pl.col("start_s"))
    )
    margin, after = pl.col("margin"), pl.col("after")
    in_second = pl.col("seconds_left") == pl.col("start_s")
    during = (in_second & ((pl.col("before") == margin) | (after == margin))).any()
    standing = after.sort_by("order").last() == margin.first()
    agree = so_far.group_by("possession").agg((during | standing).alias("agree"))["agree"]
    return int(agree.sum()) / max(possessions.height, 1)


def first_quarter_layout(possessions: pl.DataFrame, events: pl.DataFrame) -> dict[str, int | float]:
    """Check on first-quarter rows that the two files mean what the readers assume.

    Both tables are cut to period 1 before anything else, so no late row is used. Returns:

    - ``possessions``: possessions in the possession file.
    - ``games``: games with rows in both files.
    - ``teams_unknown``: possessions whose defense is neither team of that game in the event
      file, plus shots, free throws, rebounds and turnovers without a team.
    - ``clock_backward``: events with more seconds left than the event before them in the file.
    - ``chain_breaks``: possessions, in time order, that do not start where the last one ended.
    - ``margin_agreement``: share (0 to 1) of possessions whose ``start_margin`` equals a score
      that stood during the second they start in, seen from the offense's side.
    - ``score_steps_wrong``: makes after which the recorded score did not rise by exactly the
      make's points for its own team and by 0 for the other.
    """
    possessions = possessions.filter(pl.col("period") == 1)
    events = events.filter(pl.col("period") == 1).sort("order")

    teams = events.select("game_id", "home_team", "away_team").unique()
    possessions = possessions.join(teams, on="game_id", how="left").with_columns(
        pl.when(pl.col("defense") == pl.col("away_team"))
        .then(1)
        .when(pl.col("defense") == pl.col("home_team"))
        .then(-1)
        .alias("side")
    )
    no_team = pl.col("type").is_in(_TEAM_TYPES) & pl.col("team").is_null()
    backward = pl.col("seconds_left").diff().over("game_id") > 0
    in_time_order = possessions.sort("game_id", "start_s", "end_s", descending=[False, True, True])
    broken = pl.col("start_s") != pl.col("end_s").shift(1).over("game_id")
    made = pl.col("type").is_in((_MADE_SHOT, _FREE_THROW)) & ~pl.col("is_miss")
    home_step = pl.col("home_after") - pl.col("home_before")
    away_step = pl.col("away_after") - pl.col("away_before")
    for_home = (home_step == pl.col("points")) & (away_step == 0)
    for_away = (away_step == pl.col("points")) & (home_step == 0)
    right_step = ((pl.col("team") == pl.col("home_team")) & for_home) | (
        (pl.col("team") == pl.col("away_team")) & for_away
    )
    return {
        "possessions": possessions.height,
        "games": len(set(possessions["game_id"]) & set(events["game_id"])),
        "teams_unknown": possessions["side"].null_count() + events.filter(no_team).height,
        "clock_backward": events.filter(backward).height,
        "chain_breaks": in_time_order.filter(broken).height,
        "margin_agreement": _margin_agreement(possessions, events),
        "score_steps_wrong": events.filter(made & ~right_step.fill_null(False)).height,
    }
