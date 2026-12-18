from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from hoopopt.data.adapters import _read_csv_bytes, read_domsamangy, read_nba_shotdetail, read_shots

KEY = ["game_id", "period", "period_seconds_left", "shooter_id", "made", "official_points"]


def _canon(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.with_columns(df["x_ft"].round(1), df["y_ft"].round(1))
        .select([*KEY, "x_ft", "y_ft"])
        .sort([*KEY, "x_ft", "y_ft"])
    )


def test_domsamangy_mapping_matches_shotdetail() -> None:
    d = read_domsamangy(Path("tests/fixtures/domsamangy_small.csv"))
    s = read_nba_shotdetail(Path("tests/fixtures/shotdetail_small.csv"))
    # The shotdetail fixture also holds a playoff row, which is filtered out.
    assert _canon(d).equals(_canon(s))
    assert d["event_id"].null_count() == d.height
    assert set(d["source"]) == {"NBA_Shots_04_25"}
    assert set(d["source_units"]) == {"ft_baseline_origin_mirrored_x"}
    assert set(d["season"]) == {"2024-25"}


def test_domsamangy_raw_values_and_flags() -> None:
    d = read_domsamangy(Path("tests/fixtures/domsamangy_small.csv")).sort("period")
    assert d["source_x"].to_list() == [16.8, 0.0, -1.0]
    assert d["x_ft"].to_list()[0] == pytest.approx(-16.8)
    assert d["y_ft"].to_list()[0] == pytest.approx(20.5)
    assert d["made"].to_list() == [False, True, True]
    assert d["game_id"][0] == "nba:0022400001"


def test_domsamangy_zip_and_dispatch(tmp_path: Path) -> None:
    import zipfile

    src = Path("tests/fixtures/domsamangy_small.csv")
    z = tmp_path / "NBA_2025_Shots.csv.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("__MACOSX/._NBA_2025_Shots.csv", b"junk")
        zf.writestr("NBA_2025_Shots.csv", src.read_bytes())
    assert (
        read_domsamangy(z).drop("source_sha256").equals(read_domsamangy(src).drop("source_sha256"))
    )
    both = read_shots([z, Path("tests/fixtures/shotdetail_small.csv")])
    assert both.height == 3 + 3
    assert set(both["source"]) == {"NBA_Shots_04_25", "nba_data"}


@pytest.mark.data
def test_sources_agree_for_2024_25(require_raw: Any) -> None:
    sd, dm = require_raw("shufinskiy/shotdetail_2024.tar.xz", "domsamangy/NBA_2025_Shots.csv.zip")
    a, b = _canon(read_nba_shotdetail(sd)), _canon(read_domsamangy(dm))
    assert a.height == b.height == 219_527
    # One shot (game 0022401194, Q4 1:57, player 1642285) is recorded with
    # different coordinates and shot type in the two mirrors; every other row agrees.
    only_a = a.join(b, on=list(a.columns), how="anti")
    only_b = b.join(a, on=list(a.columns), how="anti")
    for diff in (only_a, only_b):
        assert diff.height == 1
        assert diff["game_id"][0] == "nba:0022401194"
        assert diff["period_seconds_left"][0] == 117
        assert diff["shooter_id"][0] == "nba:1642285"


# Rows that differ between the two mirrors, as (game_id, period, period_seconds_left,
# shooter_id), per nba_data season file.
_ONLY_NBA_DATA = {
    "2021-22": set(),
    "2022-23": set(),
    "2023-24": {("nba:0022301118", 1, 596, "nba:1630573")},
    "2024-25": {("nba:0022401194", 4, 117, "nba:1642285")},
}
_ONLY_DOMSAMANGY = {
    "2021-22": set(),
    # Two rows nba_data does not have (1.6 ft and 20.9 ft, so no 28+ ft band is affected).
    "2022-23": {
        ("nba:0022201222", 1, 49, "nba:1630225"),
        ("nba:0022201222", 1, 106, "nba:1630224"),
    },
    "2023-24": {("nba:0022301118", 1, 596, "nba:1630573")},
    "2024-25": {("nba:0022401194", 4, 117, "nba:1642285")},
}
_DIFF_KEY = ["game_id", "period", "period_seconds_left", "shooter_id"]


def _keys(df: pl.DataFrame) -> set[tuple[Any, ...]]:
    return set(df.select(_DIFF_KEY).iter_rows())


@pytest.mark.data
def test_sources_agree_for_every_overlapping_season(require_raw: Any) -> None:
    # SHOT_DISTANCE cannot detect the sign of x, so this test is what pins the x convention
    # of the feet/10 files (NBA_2021, NBA_2022): a mirrored x leaves ~95% of rows unmatched.
    for i in range(5):
        sd, dm = require_raw(
            f"shufinskiy/shotdetail_{2020 + i}.tar.xz", f"domsamangy/NBA_{2021 + i}_Shots.csv.zip"
        )
        a, b = _canon(read_nba_shotdetail(sd)), _canon(read_domsamangy(dm))
        only_a = a.join(b, on=a.columns, how="anti")
        only_b = b.join(a, on=a.columns, how="anti")
        if i == 0:
            # NBA_2021 labels the first five games of the season (873 rows) with GAME_ID
            # 22000000. Ignoring game_id, every row agrees in coordinates and keys.
            assert (only_a.height, only_b.height) == (873, 873)
            assert set(only_b["game_id"]) == {"nba:0022000000"}
            assert only_a["game_id"].n_unique() == 5
            rest = [c for c in a.columns if c != "game_id"]
            assert a.join(b, on=rest, how="anti").height == 0
            assert b.join(a, on=rest, how="anti").height == 0
            continue
        season = f"{2020 + i}-{(21 + i) % 100:02d}"
        assert _keys(only_a) == _ONLY_NBA_DATA[season], season
        assert _keys(only_b) == _ONLY_DOMSAMANGY[season], season
        assert only_a.height == len(_ONLY_NBA_DATA[season]), season
        assert only_b.height == len(_ONLY_DOMSAMANGY[season]), season


def _scaled_copy(tmp_path: Path) -> Path:
    """Rewrite the fixture the way NBA_2021/NBA_2022 store it: LOC_X/LOC_Y shrunk 10x."""
    df = pl.read_csv(Path("tests/fixtures/domsamangy_small.csv"), infer_schema_length=0)
    x = -df["LOC_X"].cast(pl.Float64) / 10  # these files are not mirrored
    y = df["LOC_Y"].cast(pl.Float64) / 10 + 5.25
    out = tmp_path / "NBA_2021_Shots.csv"
    df.with_columns(x.alias("LOC_X"), y.alias("LOC_Y")).write_csv(out)
    return out


def test_domsamangy_detects_ten_times_smaller_coordinates(tmp_path: Path) -> None:
    normal = read_domsamangy(Path("tests/fixtures/domsamangy_small.csv"))
    scaled = read_domsamangy(_scaled_copy(tmp_path))
    assert _canon(scaled).equals(_canon(normal))
    assert set(scaled["source_units"]) == {"ft_baseline_origin_div10"}


@pytest.mark.data
def test_domsamangy_distance_column_matches_for_every_season(require_raw: Any) -> None:
    import numpy as np

    for yr in range(2021, 2026):
        (p,) = require_raw(f"domsamangy/NBA_{yr}_Shots.csv.zip")
        df = read_domsamangy(p)
        raw = pl.read_csv(io.BytesIO(_read_csv_bytes(p)), infer_schema_length=0)
        floors = np.floor(df["distance_ft"].to_numpy() + 1e-9)
        assert (floors == raw["SHOT_DISTANCE"].cast(pl.Float64).to_numpy()).all(), yr
