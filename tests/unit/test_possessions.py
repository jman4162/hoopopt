from __future__ import annotations

import csv
import tarfile
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

from hoopopt.data.possessions import (
    final_margins,
    first_quarter_layout,
    read_events,
    read_possessions,
)
from hoopopt.data.provenance import PINNED_FILES

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
POSSESSIONS = FIXTURES / "pbpstats_small.csv"
EVENTS = FIXTURES / "nbastats_small.csv"
SCORE_STEPS = FIXTURES / "nbastats_score_steps.csv"  # one short game per kind of wrong step
GAME = "nba:0022200901"  # decided in regulation, the visitor wins 10-8
OVERTIME_GAME = "nba:0022200902"  # 4-4 after the fourth quarter, the home team wins 7-5

Rows = list[dict[str, str]]


def _edited(tmp_path: Path, source: Path, edit: Callable[[Rows], Rows]) -> Path:
    """Copy a fixture with its rows passed through ``edit``."""
    with source.open(newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        rows = edit(list(reader))
    out = tmp_path / source.name
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    return out


def _set(column: str, value: str, **where: str) -> Callable[[Rows], Rows]:
    """An edit that writes ``value`` in every row matching ``where``; at least one must match."""

    def edit(rows: Rows) -> Rows:
        hits = [r for r in rows if all(r[k] == v for k, v in where.items())]
        assert hits, where
        for r in hits:
            r[column] = value
        return rows

    return edit


def _possession(df: pl.DataFrame, game: str, period: int, start_s: int) -> dict[str, object]:
    return df.row(
        by_predicate=(pl.col("game_id") == game)
        & (pl.col("period") == period)
        & (pl.col("start_s") == start_s),
        named=True,
    )


def _event(df: pl.DataFrame, game: str, event_id: int) -> dict[str, object]:
    return df.row(
        by_predicate=(pl.col("game_id") == game) & (pl.col("event_id") == event_id), named=True
    )


def test_possession_columns() -> None:
    df = read_possessions(POSSESSIONS)
    assert df.columns == [
        "season",
        "game_id",
        "period",
        "defense",
        "start_s",
        "end_s",
        "start_margin",
        "turnovers",
        "clock_violation",
        "records",
        "order",
    ]
    assert set(df["season"]) == {"2022-23"}
    assert sum(df.null_count().row(0)) == 0


def test_rows_of_one_possession_collapse_to_one() -> None:
    df = read_possessions(POSSESSIONS)
    three_rows = df.filter(
        (pl.col("game_id") == GAME) & (pl.col("period") == 1) & (pl.col("start_s") == 700)
    )
    assert three_rows.height == 1
    assert three_rows.row(0, named=True) == {
        "season": "2022-23",
        "game_id": GAME,
        "period": 1,
        "defense": "TMA",
        "start_s": 700,
        "end_s": 665,
        "start_margin": -2,
        "turnovers": 0,
        "clock_violation": False,
        "records": 1,
        "order": 4,
    }
    # File order is kept: the source lists a defense's possessions from the last to the first.
    assert df["order"].to_list() == list(range(14))
    first_game = df.filter(pl.col("game_id") == GAME)
    assert first_game["start_s"].to_list() == [55, 40, 604, 650, 700, 628, 665, 720]


@pytest.mark.parametrize("text", ["-6", "-6.0"])
def test_start_margin_is_the_offenses_side(tmp_path: Path, text: str) -> None:
    edit = _set("STARTSCOREDIFFERENTIAL", text, GAMEID="22200901", STARTTIME="11:40")
    df = read_possessions(_edited(tmp_path, POSSESSIONS, edit))
    assert _possession(df, GAME, 1, 700)["start_margin"] == -6
    # Team B has the ball, trailing 2-0: the sign is the offense's, and the defense is team A.
    original = _possession(read_possessions(POSSESSIONS), GAME, 1, 700)
    assert (original["defense"], original["start_margin"]) == ("TMA", -2)


def test_shot_clock_violation_is_flagged() -> None:
    df = read_possessions(POSSESSIONS)
    flagged = df.filter(pl.col("clock_violation"))
    # "Team Turnover: Shot Clock" in the first game; "Team Turnover : Shot Clock Turnover", which
    # four first-quarter possessions of 2022-23 use, in the second.
    assert flagged.select("game_id", "start_s").rows() == [(GAME, 628), (OVERTIME_GAME, 658)]
    assert flagged["turnovers"].to_list() == [1, 1]
    bad_pass = _possession(df, GAME, 1, 665)
    assert (bad_pass["turnovers"], bad_pass["clock_violation"]) == (1, False)


def _two_records(end: str, *, swap: bool = False) -> Callable[[Rows], Rows]:
    """Add two records, 10:28 to ``end``, for one key: a lost ball in two rows, then a violation."""

    def edit(rows: Rows) -> Rows:
        old = next(r for r in rows if r["GAMEID"] == "22200901" and r["STARTTIME"] == "10:28")
        lost = old | {"ENDTIME": end, "EVENTS": "[TMA] Ash Turnover: Lost Ball\n"}
        violation = old | {"ENDTIME": end, "STARTSCOREDIFFERENTIAL": "-5", "TURNOVERS": "0"}
        records = [[lost, lost | {"DESCRIPTION": "Briar STEAL (2 STL)"}], [violation]]
        if swap:
            records.reverse()
        return [*(r for r in rows if r is not old), *records[0], *records[1]]

    return edit


def test_zero_length_key_with_two_records_is_one_possession(tmp_path: Path) -> None:
    got = []
    for swap in (False, True):
        df = read_possessions(_edited(tmp_path, POSSESSIONS, _two_records("10:28", swap=swap)))
        # One row for the key, with every value from the record listed first.
        p = _possession(df, GAME, 1, 628)
        got.append((p["start_margin"], p["turnovers"], p["clock_violation"], p["records"]))
        assert p["end_s"] == 628 and df.filter(pl.col("records") != 1).height == 1
    assert got == [(-2, 1, False, 2), (-5, 0, True, 2)]


def test_longer_key_with_two_records_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"0022200901.*period 1.*TMB.*628 s to 627 s"):
        read_possessions(_edited(tmp_path, POSSESSIONS, _two_records("10:27")))


def test_unknown_defense_abbreviation_is_an_error(tmp_path: Path) -> None:
    third_team = _set("OPPONENT", "TMZ", GAMEID="22200901", STARTTIME="11:05")
    with pytest.raises(ValueError, match="0022200901"):
        read_possessions(_edited(tmp_path, POSSESSIONS, third_team))
    blank = _set("OPPONENT", "", GAMEID="22200902", STARTTIME="11:45")
    with pytest.raises(ValueError, match="0022200902"):
        read_possessions(_edited(tmp_path, POSSESSIONS, blank))


def test_event_columns() -> None:
    df = read_events(EVENTS)
    assert df.columns == [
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
    ]
    assert set(df["season"]) == {"2022-23"}
    assert df["order"].to_list() == list(range(df.height))
    assert sum(df.drop("team", "points").null_count().row(0)) == 0
    teams = df.select("game_id", "home_team", "away_team").unique().sort("game_id").rows()
    assert teams == [(GAME, "TMA", "TMB"), (OVERTIME_GAME, "TMC", "TMD")]


def test_score_before_is_the_last_earlier_score() -> None:
    df = read_events(EVENTS)

    def scores(game: str, event_id: int) -> tuple[object, ...]:
        e = _event(df, game, event_id)
        return e["away_before"], e["home_before"], e["away_after"], e["home_after"]

    assert scores(GAME, 2) == (0, 0, 0, 0)  # start of the game
    assert scores(GAME, 7) == (0, 0, 0, 2)
    assert scores(GAME, 8) == (0, 2, 0, 2)  # a miss has no SCORE
    assert scores(GAME, 14) == (3, 2, 4, 2)  # first of two free throws
    assert scores(GAME, 15) == (4, 2, 4, 2)  # the second sees the first
    assert scores(GAME, 22) == (4, 2, 4, 5)  # carried over from the first quarter
    assert scores(GAME, 42) == (7, 8, 10, 8)
    assert scores(OVERTIME_GAME, 2) == (0, 0, 0, 0)  # nothing carries over between games
    assert scores(OVERTIME_GAME, 51) == (4, 4, 4, 7)  # and into overtime


def test_score_is_visitor_then_home() -> None:
    e = _event(read_events(EVENTS), GAME, 42)  # SCORE "10 - 8"
    assert (e["away_after"], e["home_after"]) == (10, 8)
    assert (e["away_team"], e["home_team"]) == ("TMB", "TMA")


def test_team_rebound_and_team_turnover_get_their_team() -> None:
    df = read_events(EVENTS)
    assert _event(df, GAME, 9)["team"] == "TMB"  # visitor's team rebound
    assert _event(df, GAME, 17)["team"] == "TMA"  # home team's shot-clock violation
    assert _event(df, OVERTIME_GAME, 8)["team"] == "TMC"  # text columns hold "", not nothing
    assert _event(df, GAME, 10)["team"] == "TMA"  # the turnover's team, not the steal's
    assert _event(df, GAME, 18)["team"] is None  # end of the quarter


def test_event_of_an_unknown_team_has_a_null_team(tmp_path: Path) -> None:
    # The source holds a few turnovers with player ID 0 and no text.
    for player_id in ("0", "1610699999"):
        edit = _set("PLAYER1_ID", player_id, GAME_ID="22200901", EVENTNUM="9")
        df = read_events(_edited(tmp_path, EVENTS, edit))
        assert _event(df, GAME, 9)["team"] is None
        assert first_quarter_layout(read_possessions(POSSESSIONS), df)["teams_unknown"] == 1


def test_misses_are_shots_and_free_throws_only() -> None:
    df = read_events(EVENTS)
    missed = df.filter(pl.col("is_miss")).select("game_id", "event_id").rows()
    assert missed == [(GAME, 8), (GAME, 15), (GAME, 21), (OVERTIME_GAME, 7)]


def test_points_are_what_the_attempt_is_worth() -> None:
    df = read_events(EVENTS)
    worth = {e: _event(df, GAME, e)["points"] for e in (7, 8, 12, 14, 15, 21)}
    # A two, a missed three, a three, a free throw, a missed free throw, a blocked two.
    assert worth == {7: 2, 8: 3, 12: 3, 14: 1, 15: 1, 21: 2}
    attempt = pl.col("type").is_in([1, 2, 3])
    assert df.filter(attempt)["points"].null_count() == 0
    assert df.filter(~attempt)["points"].drop_nulls().len() == 0
    assert df["points"].dtype == pl.Int64


def test_events_stay_in_file_order() -> None:
    df = read_events(EVENTS).filter((pl.col("game_id") == GAME) & (pl.col("period") == 1))
    # Event 12 comes before event 10 in the file and on the clock.
    assert df["event_id"].to_list() == [2, 4, 7, 8, 9, 12, 10, 13, 14, 15, 16, 17, 18]


def test_copied_event_rows_count_once(tmp_path: Path) -> None:
    with EVENTS.open(newline="") as f:
        numbers = [r["EVENTNUM"] for r in csv.DictReader(f) if r["GAME_ID"] == "22200901"]
    assert numbers.count("10") == 2  # the fixture holds an exact copy, as the source does
    df = read_events(EVENTS)
    assert df.filter((pl.col("game_id") == GAME) & (pl.col("event_id") == 10)).height == 1

    def reuse_number(rows: Rows) -> Rows:
        rows[7]["PCTIMESTRING"] = "10:49"
        return rows

    with pytest.raises(ValueError, match="0022200901.*event 10"):
        read_events(_edited(tmp_path, EVENTS, reuse_number))


def test_home_team_must_be_unique(tmp_path: Path) -> None:
    edit = _set("PLAYER1_TEAM_ABBREVIATION", "TMB", GAME_ID="22200901", EVENTNUM="22")
    with pytest.raises(ValueError, match="0022200901"):
        read_events(_edited(tmp_path, EVENTS, edit))


def test_winner_comes_from_the_last_score_overtime_included() -> None:
    margins = final_margins(read_events(EVENTS))
    assert margins.columns == ["game_id", "home_team", "away_team", "home_margin"]
    assert margins.sort("game_id").rows() == [
        (GAME, "TMA", "TMB", -2),
        (OVERTIME_GAME, "TMC", "TMD", 2),
    ]


def test_playoff_rows_are_dropped() -> None:
    assert "42200101" in POSSESSIONS.read_text() and "42200101" in EVENTS.read_text()
    for df in (read_possessions(POSSESSIONS), read_events(EVENTS)):
        assert set(df["game_id"]) == {GAME, OVERTIME_GAME}


def test_tar_xz_matches_csv(tmp_path: Path) -> None:
    for source, read in ((POSSESSIONS, read_possessions), (EVENTS, read_events)):
        packed = tmp_path / f"{source.stem}.tar.xz"
        with tarfile.open(packed, "w:xz") as t:
            t.add(source, arcname=source.name)
        assert read(packed).equals(read(source))


@pytest.mark.parametrize(
    ("source", "column", "text"),
    [
        (POSSESSIONS, "STARTSCOREDIFFERENTIAL", "77x"),
        (POSSESSIONS, "STARTSCOREDIFFERENTIAL", "77.5"),
        (POSSESSIONS, "STARTTIME", "77x"),
        (POSSESSIONS, "TURNOVERS", ""),
        (EVENTS, "SCORE", "77 : 8"),
        (EVENTS, "PCTIMESTRING", "77x"),
        (EVENTS, "EVENTMSGTYPE", "77x"),
    ],
)
def test_unreadable_cell_error_names_the_game_and_hides_the_value(
    tmp_path: Path, source: Path, column: str, text: str
) -> None:
    game = "GAMEID" if source == POSSESSIONS else "GAME_ID"
    edit = _set(column, text, **{game: "22200901", "PERIOD": "4"})
    read: Callable[[Path], pl.DataFrame]
    read = read_possessions if source == POSSESSIONS else read_events
    with pytest.raises(ValueError, match=f"{column}.*0022200901") as error:
        read(_edited(tmp_path, source, edit))
    assert "77" not in str(error.value)  # a message must not print a late score


def _layout(possessions: Path = POSSESSIONS, events: Path = EVENTS) -> dict[str, int | float]:
    return first_quarter_layout(read_possessions(possessions), read_events(events))


def test_first_quarter_layout_of_a_clean_file() -> None:
    assert _layout() == {
        "possessions": 11,
        "games": 2,
        "teams_unknown": 0,
        "clock_backward": 0,
        "chain_breaks": 0,
        "margin_agreement": 1.0,
        "score_steps_wrong": 0,
    }


def test_layout_reads_the_first_quarter_only() -> None:
    possessions, events = read_possessions(POSSESSIONS), read_events(EVENTS)
    late = pl.col("period") > 1
    scrambled = first_quarter_layout(
        possessions.with_columns(
            pl.when(late).then(99).otherwise("start_margin").alias("start_margin"),
            pl.when(late).then(pl.lit("TMZ")).otherwise("defense").alias("defense"),
        ),
        events.with_columns(
            pl.when(late).then(0).otherwise("home_after").alias("home_after"),
            pl.when(late).then(pl.col("order")).otherwise("seconds_left").alias("seconds_left"),
        ),
    )
    assert scrambled == first_quarter_layout(possessions, events)


def test_layout_counts_unknown_teams(tmp_path: Path) -> None:
    def rename(rows: Rows) -> Rows:
        return [r | {"OPPONENT": r["OPPONENT"].replace("TMA", "TMZ")} for r in rows]

    layout = _layout(_edited(tmp_path, POSSESSIONS, rename))
    assert layout["teams_unknown"] == 3 and layout["margin_agreement"] == pytest.approx(8 / 11)


def test_layout_counts_only_games_in_both_files() -> None:
    possessions, events = read_possessions(POSSESSIONS), read_events(EVENTS)
    layout = first_quarter_layout(possessions.filter(pl.col("game_id") == GAME), events)
    assert (layout["games"], layout["possessions"], layout["teams_unknown"]) == (1, 6, 0)
    layout = first_quarter_layout(possessions, events.filter(pl.col("game_id") == GAME))
    assert (layout["games"], layout["possessions"], layout["teams_unknown"]) == (1, 11, 5)


def test_layout_counts_clock_and_chain_breaks(tmp_path: Path) -> None:
    clock = _set("PCTIMESTRING", "11:30", GAME_ID="22200901", EVENTNUM="9")  # after 11:20
    assert _layout(events=_edited(tmp_path, EVENTS, clock))["clock_backward"] == 1
    chain = _set("ENDTIME", "11:41", GAMEID="22200901", STARTTIME="12:00")
    assert _layout(_edited(tmp_path, POSSESSIONS, chain))["chain_breaks"] == 1


def test_layout_margin_takes_any_score_of_the_start_second(tmp_path: Path) -> None:
    # At 11:40 the home team went from 0 to 2: the visitor's margin was 0, then -2.
    agreement = {}
    for text in ("0", "-2", "2"):
        edit = _set("STARTSCOREDIFFERENTIAL", text, GAMEID="22200901", STARTTIME="11:40")
        agreement[text] = _layout(_edited(tmp_path, POSSESSIONS, edit))["margin_agreement"]
    assert agreement == {"0": 1.0, "-2": 1.0, "2": pytest.approx(10 / 11)}
    # No event at 11:39: the score that stands is the one after 11:40.
    for text, share in (("0", 10 / 11), ("-2", 1.0)):
        possessions = read_possessions(POSSESSIONS).with_columns(
            pl.when((pl.col("game_id") == GAME) & (pl.col("start_s") == 700))
            .then(699)
            .otherwise("start_s")
            .alias("start_s"),
            pl.when((pl.col("game_id") == GAME) & (pl.col("start_s") == 700))
            .then(int(text))
            .otherwise("start_margin")
            .alias("start_margin"),
        )
        layout = first_quarter_layout(possessions, read_events(EVENTS))
        assert layout["margin_agreement"] == pytest.approx(share)


@pytest.mark.parametrize(
    ("game", "wrong"),
    [
        pytest.param("0022200903", 1, id="replay row already holds a three: the score stays"),
        pytest.param("0022200904", 1, id="replay row already holds both free throws: it falls"),
        pytest.param("0022200905", 1, id="replay row shows an older score: both teams rise"),
        pytest.param("0022200906", 3, id="SCORE follows EVENTNUM, the rows follow the clock"),
        pytest.param("0022200907", 1, id="points go to the other team"),
        pytest.param("0022200908", 1, id="points are split between the teams"),
        pytest.param("0022200909", 1, id="a three adds two"),
        pytest.param("0022200910", 0, id="points before the tip: every step is right"),
        pytest.param("0022200912", 1, id="both teams rise and the margin fits"),
        pytest.param("0022200911", 0, id="a replay row moves the score and no make follows"),
    ],
)
def test_layout_counts_wrong_score_steps(game: str, wrong: int) -> None:
    events = read_events(SCORE_STEPS).filter(pl.col("game_id") == f"nba:{game}")
    assert events.height >= 4
    layout = first_quarter_layout(read_possessions(POSSESSIONS), events)
    assert layout["score_steps_wrong"] == wrong


def test_blank_score_and_unknown_team_are_wrong_steps(tmp_path: Path) -> None:
    # The three has no SCORE, so the free throw after it adds four.
    blank = _set("SCORE", "", GAME_ID="22200901", EVENTNUM="12")
    assert _layout(events=_edited(tmp_path, EVENTS, blank))["score_steps_wrong"] == 2
    no_team = read_events(EVENTS).with_columns(
        pl.when(pl.col("event_id") == 12).then(None).otherwise("team").alias("team")
    )
    layout = first_quarter_layout(read_possessions(POSSESSIONS), no_team)
    assert layout["score_steps_wrong"] == 1


def test_new_pins_do_not_enter_the_calibration_filter() -> None:
    by_source: dict[str, list[str]] = {}
    for pin in PINNED_FILES:
        by_source.setdefault(pin.source, []).append(pin.filename)
    assert by_source["nba_data"] == [f"shotdetail_{y}.tar.xz" for y in range(2020, 2026)]
    assert by_source["nba_data_pbpstats"] == [f"pbpstats_{y}.tar.xz" for y in range(2020, 2025)]
    assert by_source["nba_data_nbastats"] == [f"nbastats_{y}.tar.xz" for y in range(2020, 2025)]
    assert len(PINNED_FILES) == 21
