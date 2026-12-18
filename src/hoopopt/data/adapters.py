"""Source adapters that produce the canonical shot table."""

from __future__ import annotations

import io
import tarfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import polars as pl

from hoopopt.data.provenance import sha256_file
from hoopopt.data.schema import CANONICAL_SCHEMA, validate_schema
from hoopopt.geometry import angle_rad, distance_ft

_MAX_CSV_BYTES = 2 * 1024**3


def _read_csv_bytes(path: Path) -> bytes:
    """Return CSV bytes from a plain CSV or the first .csv member of a tar archive.

    The member is read into memory; nothing is extracted to disk.
    """
    if path.name.endswith((".tar.xz", ".tar", ".tar.gz")):
        with tarfile.open(path, "r:*") as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(".csv"):
                    if member.size > _MAX_CSV_BYTES:
                        raise ValueError(f"{path}: member {member.name} is too large")
                    f = tar.extractfile(member)
                    if f is None:
                        break
                    return f.read()
        raise ValueError(f"{path}: no .csv member found")
    return path.read_bytes()


def read_nba_shotdetail(path: str | Path) -> pl.DataFrame:
    """Read a shufinskiy/nba_data shotdetail file (.tar.xz or .csv) into the canonical table.

    LOC_X/LOC_Y are integer tenths of feet from the rim. Only regular-season
    rows with SHOT_ATTEMPTED_FLAG == 1 are kept. ``shot_clock_ms`` and
    ``score_diff_before`` are null because the source has neither.
    """
    p = Path(path)
    raw = pl.read_csv(io.BytesIO(_read_csv_bytes(p)), infer_schema_length=0)
    gid = pl.col("GAME_ID").str.zfill(10)
    df = raw.with_columns(gid.alias("_gid")).filter(
        (pl.col("_gid").str.slice(2, 1) == "2") & (pl.col("SHOT_ATTEMPTED_FLAG") == "1")
    )
    yy = df["_gid"].str.slice(3, 2).cast(pl.Int32)
    season = pl.Series(
        "season", [f"{2000 + y}-{(y + 1) % 100:02d}" for y in yy.to_list()], dtype=pl.Utf8
    )
    src_x = df["LOC_X"].cast(pl.Float64)
    src_y = df["LOC_Y"].cast(pl.Float64)
    x = (src_x / 10).to_numpy()
    y = (src_y / 10).to_numpy()
    n = df.height
    out = pl.DataFrame(
        {
            "league": pl.Series([ "nba"] * n, dtype=pl.Utf8),
            "season": season,
            "game_id": "nba:" + df["_gid"],
            "event_id": df["GAME_EVENT_ID"].cast(pl.Int64),
            "period": df["PERIOD"].cast(pl.Int8),
            "period_seconds_left": (
                df["MINUTES_REMAINING"].cast(pl.Int32) * 60 + df["SECONDS_REMAINING"].cast(pl.Int32)
            ).cast(pl.Int16),
            "shooter_id": "nba:" + df["PLAYER_ID"],
            "shooter_name": df["PLAYER_NAME"],
            "team_id": "nba:" + df["TEAM_ID"],
            "x_ft": x,
            "y_ft": y,
            "source_x": src_x,
            "source_y": src_y,
            "source_units": pl.Series(["tenths_ft_rim_origin"] * n, dtype=pl.Utf8),
            "distance_ft": distance_ft(x, y) if n else np.empty(0),
            "angle_rad": angle_rad(x, y) if n else np.empty(0),
            "made": df["SHOT_MADE_FLAG"] == "1",
            "official_points": pl.Series(
                np.where(df["SHOT_TYPE"].str.starts_with("3PT").to_numpy(), 3, 2), dtype=pl.Int8
            ),
            "action_type": df["ACTION_TYPE"],
            "shot_clock_ms": pl.Series([None] * n, dtype=pl.Int32),
            "score_diff_before": pl.Series([None] * n, dtype=pl.Int16),
            "source": pl.Series(["nba_data"] * n, dtype=pl.Utf8),
            "source_sha256": pl.Series([sha256_file(p)] * n, dtype=pl.Utf8),
        }
    )
    out = out.select(list(CANONICAL_SCHEMA))
    validate_schema(out)
    return out


def read_shots(paths: Iterable[str | Path]) -> pl.DataFrame:
    """Read several raw files, dispatching on filename, and concatenate them."""
    frames: list[pl.DataFrame] = []
    for raw_path in paths:
        p = Path(raw_path)
        if p.name.startswith("shotdetail_"):
            frames.append(read_nba_shotdetail(p))
        else:
            raise ValueError(f"unrecognized shot file name: {p.name}")
    if not frames:
        raise ValueError("no input files")
    return pl.concat(frames)
