from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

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
    assert kept.height == 3 and reasons == {"missing_coordinates": 1, "out_of_bounds": 1}


def test_shot_arrays_codes() -> None:
    arr = to_shot_arrays(add_strata(read_nba_shotdetail(FIXTURE)))
    assert len(arr) == 3 and arr.game.tolist() == [0, 1, 0]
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
            game=arr.game,
            shooter=arr.shooter,
            shooter_name=arr.shooter_name,
            season=arr.season,
            period_end=arr.period_end,
        )
    except ValueError:
        return
    raise AssertionError("expected ValueError for unequal lengths")
