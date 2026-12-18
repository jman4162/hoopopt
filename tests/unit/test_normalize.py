from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hoopopt import NBA_COURT
from hoopopt.data.adapters import read_nba_shotdetail
from hoopopt.data.normalize import add_strata, filter_valid, to_shot_arrays
from hoopopt.types import ShotArrays

FIXTURE = Path("tests/fixtures/shotdetail_small.csv")


def _fixture() -> pl.DataFrame:
    df = read_nba_shotdetail(FIXTURE)
    bad = df.head(2).with_columns(
        pl.Series("x_ft", [float("nan"), 0.0]), pl.Series("y_ft", [10.0, 95.0])
    )
    return pl.concat([df, bad])


def test_period_end_includes_overtime() -> None:
    df = add_strata(read_nba_shotdetail(FIXTURE))
    assert df["period_end"].to_list() == [False, True, False]  # row 2 is OT with 2 s left
    assert add_strata(df, period_end_s=1)["period_end"].to_list() == [False, False, False]


def test_filter_valid_counts_reasons() -> None:
    kept, reasons = filter_valid(_fixture(), NBA_COURT)
    assert kept.height == 3
    assert reasons == {
        "missing_coordinates": 1,
        "out_of_bounds": 1,
        "missing_period_clock": 0,
        "missing_outcome": 0,
    }


def test_filter_valid_reports_every_reason_when_nothing_is_excluded() -> None:
    _, reasons = filter_valid(read_nba_shotdetail(FIXTURE), NBA_COURT)
    assert reasons == {
        "missing_coordinates": 0,
        "out_of_bounds": 0,
        "missing_period_clock": 0,
        "missing_outcome": 0,
    }


def test_shot_arrays_codes() -> None:
    arr = to_shot_arrays(add_strata(read_nba_shotdetail(FIXTURE)))
    assert len(arr) == 3 and arr.game.tolist() == [0, 1, 0]
    assert arr.game_id.tolist() == ["nba:0022400001", "nba:0022400002", "nba:0022400001"]
    assert arr.shooter_id.tolist() == ["nba:900001", "nba:900002", "nba:900002"]
    assert arr.period_end.tolist() == [False, True, False]
    assert np.isclose(arr.distance_ft[2], 5.0)


def test_shot_arrays_select_and_length_check() -> None:
    arr = to_shot_arrays(add_strata(read_nba_shotdetail(FIXTURE)))
    sub = arr.select(np.array([True, False, True]))
    assert len(sub) == 2 and sub.made.tolist() == [arr.made[0], arr.made[2]]
    try:
        ShotArrays(
            x_ft=arr.x_ft,
            y_ft=arr.y_ft[:2],
            made=arr.made,
            is_three=arr.is_three,
            game=arr.game,
            game_id=arr.game_id,
            shooter=arr.shooter,
            shooter_id=arr.shooter_id,
            shooter_name=arr.shooter_name,
            season=arr.season,
            period_end=arr.period_end,
        )
    except ValueError:
        return
    raise AssertionError("expected ValueError for unequal lengths")


def test_codes_are_per_conversion_and_ids_are_stable() -> None:
    df = add_strata(read_nba_shotdetail(FIXTURE))
    full = to_shot_arrays(df)
    part = to_shot_arrays(df.slice(1, 2))  # drops shooter 900001, so codes shift
    assert full.shooter.tolist() == [0, 1, 1] and part.shooter.tolist() == [0, 0]
    assert part.shooter_id.tolist() == full.shooter_id[1:].tolist()
    sub = full.select(np.array([False, True, True]))
    assert sub.shooter.tolist() == [1, 1] and sub.shooter_id.tolist() == ["nba:900002"] * 2


def test_null_clock_excluded_and_nulls_rejected() -> None:
    df = read_nba_shotdetail(FIXTURE).with_columns(
        pl.Series("period_seconds_left", [703, None, 300], dtype=pl.Int16)
    )
    kept, reasons = filter_valid(df, NBA_COURT)
    assert kept.height == 2 and reasons["missing_period_clock"] == 1
    # coordinate reasons take precedence, so reasons stay mutually exclusive
    both = df.with_columns(pl.Series("x_ft", [float("nan"), 0.0, 0.0]))
    _, r2 = filter_valid(both, NBA_COURT)
    assert r2["missing_coordinates"] == 1 and r2["missing_period_clock"] == 1
    with pytest.raises(ValueError, match="period_end"):
        to_shot_arrays(add_strata(df))
    with pytest.raises(ValueError, match="game_id"):
        to_shot_arrays(
            add_strata(read_nba_shotdetail(FIXTURE)).with_columns(
                pl.lit(None, dtype=pl.Utf8).alias("game_id")
            )
        )


def test_null_outcome_excluded_and_counted() -> None:
    df = read_nba_shotdetail(FIXTURE).with_columns(
        pl.Series("made", [False, None, True], dtype=pl.Boolean)
    )
    kept, reasons = filter_valid(df, NBA_COURT)
    assert kept.height == 2 and kept["made"].null_count() == 0
    assert reasons == {
        "missing_coordinates": 0,
        "out_of_bounds": 0,
        "missing_period_clock": 0,
        "missing_outcome": 1,
    }
    assert len(to_shot_arrays(add_strata(kept))) == 2
    # An earlier reason takes precedence, so the row is counted once.
    both = df.with_columns(pl.Series("x_ft", [0.0, float("nan"), 0.0]))
    _, r2 = filter_valid(both, NBA_COURT)
    assert r2["missing_coordinates"] == 1 and r2["missing_outcome"] == 0


def test_is_three_comes_from_official_points() -> None:
    df = read_nba_shotdetail(FIXTURE).with_columns(
        pl.Series("official_points", [3, 2, 3], dtype=pl.Int8)
    )
    shots = to_shot_arrays(add_strata(df))
    assert shots.is_three.tolist() == [True, False, True]


def test_null_official_points_is_an_error() -> None:
    df = read_nba_shotdetail(FIXTURE).with_columns(
        pl.Series("official_points", [3, None, 3], dtype=pl.Int8)
    )
    with pytest.raises(ValueError, match="official_points"):
        to_shot_arrays(add_strata(df))
