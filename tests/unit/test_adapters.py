from __future__ import annotations

import math
import tarfile
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

from hoopopt.data.adapters import read_nba_shotdetail
from hoopopt.data.normalize import add_strata, filter_valid, to_shot_arrays
from hoopopt.data.provenance import PINNED_FILES, ProvenanceError, sha256_file, verify_file
from hoopopt.data.schema import CANONICAL_SCHEMA, SchemaError, validate_schema
from hoopopt.geometry import NBA_COURT

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "shotdetail_small.csv"


def test_shotdetail_mapping() -> None:
    df = read_nba_shotdetail(FIX)
    validate_schema(df)
    assert list(df.columns) == list(CANONICAL_SCHEMA)
    assert df.height == 3  # playoff row dropped
    a = df.row(0, named=True)
    assert a["game_id"] == "nba:0022400001" and a["season"] == "2024-25" and a["event_id"] == 7
    assert (a["x_ft"], a["y_ft"]) == (-16.8, 20.5)
    assert math.isclose(a["distance_ft"], math.hypot(16.8, 20.5))
    assert a["official_points"] == 3 and a["made"] is False and a["period_seconds_left"] == 703
    assert a["shooter_id"] == "nba:900001" and a["source_units"] == "tenths_ft_rim_origin"
    assert a["source"] == "nba_data"
    b = df.row(1, named=True)
    assert b["game_id"] == "nba:0022400002" and b["period"] == 5 and b["y_ft"] == 60.0
    assert df["shot_clock_ms"].null_count() == 3  # never fabricated


def test_null_shot_type_gives_null_official_points(tmp_path: Path) -> None:
    lines = FIX.read_text().splitlines()
    header = lines[0].split(",")
    col = header.index("SHOT_TYPE")
    row = lines[1].split(",")
    row[col] = ""  # read as null
    f = tmp_path / "shotdetail_null_type.csv"
    f.write_text("\n".join([lines[0], ",".join(row), *lines[2:]]) + "\n")
    df = read_nba_shotdetail(f)
    assert df["official_points"].dtype == pl.Int8
    assert df["official_points"].to_list() == [None, 3, 2]
    validate_schema(df)


@pytest.mark.parametrize("flag", ["", "2"])
def test_unreadable_made_flag_is_null_and_excluded(tmp_path: Path, flag: str) -> None:
    lines = FIX.read_text().splitlines()
    col = lines[0].split(",").index("SHOT_MADE_FLAG")
    row = lines[1].split(",")
    row[col] = flag  # "" reads as null; "2" is neither 0 nor 1
    f = tmp_path / "shotdetail_bad_made.csv"
    f.write_text("\n".join([lines[0], ",".join(row), *lines[2:]]) + "\n")
    df = read_nba_shotdetail(f)
    assert df["made"].to_list() == [None, True, True]
    kept, reasons = filter_valid(df, NBA_COURT)
    assert kept.height == 2 and reasons["missing_outcome"] == 1
    assert len(to_shot_arrays(add_strata(kept))) == 2


def test_validate_schema_rejects_bad_frames() -> None:
    df = read_nba_shotdetail(FIX)
    with pytest.raises(SchemaError):
        validate_schema(df.drop("made"))
    with pytest.raises(SchemaError):
        validate_schema(df.select(list(reversed(df.columns))))


def test_tar_xz_matches_csv(tmp_path: Path) -> None:
    tx = tmp_path / "shotdetail_2024.tar.xz"
    with tarfile.open(tx, "w:xz") as t:
        t.add(FIX, arcname="shotdetail_2024.csv")
    left, right = read_nba_shotdetail(tx), read_nba_shotdetail(FIX)
    assert left.drop("source_sha256").equals(right.drop("source_sha256"))


def test_pins_and_verify(tmp_path: Path) -> None:
    assert len(PINNED_FILES) == 11 and len({p.sha256 for p in PINNED_FILES}) == 11
    assert all(p.url.startswith("https://") and p.filename in p.url for p in PINNED_FILES)
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    verify_file(f, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    with pytest.raises(ProvenanceError):
        verify_file(f, "0" * 64)


@pytest.mark.data
def test_real_season_row_count(require_raw: Callable[..., tuple[Path, ...]]) -> None:
    p = require_raw("shufinskiy/shotdetail_2024.tar.xz")[0]
    df = read_nba_shotdetail(p)
    assert df.height == 219_527 and df["game_id"].n_unique() == 1_230
    assert set(df["season"].unique()) == {"2024-25"}
