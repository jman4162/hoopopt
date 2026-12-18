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
    assert r.n_rows == 5 and r.excluded == {"missing_coordinates": 1, "out_of_bounds": 1}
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
