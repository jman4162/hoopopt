from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from hoopopt import nba_2025_26
from hoopopt.data.adapters import read_nba_shotdetail
from hoopopt.data.validate import validation_report

FIXTURE = Path("tests/fixtures/shotdetail_small.csv")


def _fixture() -> pl.DataFrame:
    df = read_nba_shotdetail(FIXTURE)
    bad = df.head(2).with_columns(
        pl.Series("x_ft", [float("nan"), 0.0]), pl.Series("y_ft", [10.0, 95.0])
    )
    return pl.concat([df, bad])


def test_validation_report_fixture() -> None:
    r = validation_report(_fixture(), nba_2025_26())
    assert r.n_rows == 5 and r.excluded == {
        "missing_coordinates": 1,
        "out_of_bounds": 1,
        "missing_period_clock": 0,
        "missing_outcome": 0,
    }
    assert r.official_agree == 3 and r.official_disagree == 0
    assert r.null_counts["shot_clock_ms"] == 5 and r.rows_by_season == {"2024-25": 5}
    d = r.to_dict()
    assert d["n_rows"] == 5 and d["official_agree"] == 3


@pytest.mark.data
def test_geometry_agrees_with_official_points_2024_25(require_raw) -> None:  # type: ignore[no-untyped-def]
    df = read_nba_shotdetail(require_raw("shufinskiy/shotdetail_2024.tar.xz")[0])
    r = validation_report(df, nba_2025_26())
    print("disagree_near_boundary", r.disagree_near_boundary)
    assert r.official_agree == 219_515 and r.official_disagree == 12
    assert r.coordinate_quality["past_midcourt"] == 521


def test_null_official_label_is_missing_not_disagreement() -> None:
    df = _fixture().with_columns(
        pl.when(pl.col("game_id") == "nba:0022400002")
        .then(None)
        .otherwise(pl.col("official_points"))
        .cast(pl.Int8)
        .alias("official_points")
    )
    r = validation_report(df, nba_2025_26())
    assert r.official_missing == 1 and r.official_disagree == 0 and r.official_agree == 2


def test_disagree_near_boundary_counts() -> None:
    base = read_nba_shotdetail(FIXTURE).head(1)
    # x=0, y=23.75 is on the arc (lower value, 2); official says 3; near boundary
    on_line = base.with_columns(
        pl.Series("x_ft", [0.0]),
        pl.Series("y_ft", [23.75]),
        pl.Series("official_points", [3], dtype=pl.Int8),
    )
    r = validation_report(on_line, nba_2025_26())
    assert r.official_disagree == 1 and r.disagree_near_boundary == 1
    far = on_line.with_columns(pl.Series("y_ft", [5.0]))
    r2 = validation_report(far, nba_2025_26())
    assert r2.official_disagree == 1 and r2.disagree_near_boundary == 0


def test_report_missingness_and_quality_fields() -> None:
    r = validation_report(_fixture(), nba_2025_26())
    assert r.null_counts_by_season["2024-25"]["shot_clock_ms"] == 5
    assert set(r.null_counts_by_distance_band) == {
        "0-24",
        "24-28",
        "28-32",
        "32-36",
        "36-40",
        "40+",
    }
    assert r.null_counts_by_distance_band["24-28"]["shot_clock_ms"] == 1
    assert r.null_counts_by_distance_band["40+"]["shot_clock_ms"] == 2
    assert r.coordinate_quality["past_midcourt"] == 1
    assert "coordinate_quality" in r.to_dict()
