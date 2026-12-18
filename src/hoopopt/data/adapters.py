"""Source adapters that produce the canonical shot table."""

from __future__ import annotations

import io
import tarfile
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hoopopt.data.provenance import sha256_file
from hoopopt.data.schema import CANONICAL_SCHEMA, validate_schema
from hoopopt.geometry import angle_rad, distance_ft

_MAX_CSV_BYTES = 2 * 1024**3


def _read_csv_bytes(path: Path) -> bytes:
    """Return CSV bytes from a plain CSV, a .zip, or a tar archive.

    The first .csv member is read into memory; nothing is extracted to disk.
    Zip members under ``__MACOSX/`` or named ``._*`` are skipped.
    """
    if path.name.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                base = info.filename.rsplit("/", 1)[-1]
                if (
                    info.filename.endswith(".csv")
                    and not info.filename.startswith("__MACOSX/")
                    and not base.startswith("._")
                ):
                    if info.file_size > _MAX_CSV_BYTES:
                        raise ValueError(f"{path}: member {info.filename} is too large")
                    return zf.read(info)
        raise ValueError(f"{path}: no .csv member found")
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


def _outcome(values: pl.Series, *, made: str, missed: str) -> pl.Series:
    """True for ``made``, False for ``missed``, null for any other value or a null.

    A null outcome is dropped and counted by ``filter_valid`` as ``missing_outcome``.
    """
    return values.replace_strict({made: True, missed: False}, default=None, return_dtype=pl.Boolean)


def _assemble(
    p: Path,
    *,
    source: str,
    source_units: str,
    season: pl.Series,
    game_id: pl.Series,
    event_id: pl.Series,
    period: pl.Series,
    minutes: pl.Series,
    seconds: pl.Series,
    player_id: pl.Series,
    player_name: pl.Series,
    team_id: pl.Series,
    src_x: pl.Series,
    src_y: pl.Series,
    x: np.ndarray[Any, np.dtype[np.float64]],
    y: np.ndarray[Any, np.dtype[np.float64]],
    made: pl.Series,
    shot_type: pl.Series,
    action_type: pl.Series,
) -> pl.DataFrame:
    """Build and validate the canonical table from per-source columns."""
    n = len(x)
    out = pl.DataFrame(
        {
            "league": pl.Series(["nba"] * n, dtype=pl.Utf8),
            "season": season,
            "game_id": "nba:" + game_id,
            "event_id": event_id,
            "period": period.cast(pl.Int8),
            "period_seconds_left": (minutes.cast(pl.Int32) * 60 + seconds.cast(pl.Int32)).cast(
                pl.Int16
            ),
            "shooter_id": "nba:" + player_id,
            "shooter_name": player_name,
            "team_id": "nba:" + team_id,
            "x_ft": x,
            "y_ft": y,
            "source_x": src_x,
            "source_y": src_y,
            "source_units": pl.Series([source_units] * n, dtype=pl.Utf8),
            "distance_ft": distance_ft(x, y) if n else np.empty(0),
            "angle_rad": angle_rad(x, y) if n else np.empty(0),
            "made": made,
            # 3 for "3PT...", 2 for any other label, null where the label is null.
            "official_points": (shot_type.str.starts_with("3PT").cast(pl.Int8) + 2).cast(pl.Int8),
            "action_type": action_type,
            "shot_clock_ms": pl.Series([None] * n, dtype=pl.Int32),
            "score_diff_before": pl.Series([None] * n, dtype=pl.Int16),
            "source": pl.Series([source] * n, dtype=pl.Utf8),
            "source_sha256": pl.Series([sha256_file(p)] * n, dtype=pl.Utf8),
        }
    )
    out = out.select(list(CANONICAL_SCHEMA))
    validate_schema(out)
    return out


def read_nba_shotdetail(path: str | Path) -> pl.DataFrame:
    """Read a shufinskiy/nba_data shotdetail file (.tar.xz or .csv) into the canonical table.

    LOC_X/LOC_Y are integer tenths of feet from the rim. Only regular-season
    rows with SHOT_ATTEMPTED_FLAG == 1 are kept. SHOT_MADE_FLAG "1" is a make and "0" a
    miss; any other value gives a null ``made``. ``shot_clock_ms`` and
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
    return _assemble(
        p,
        source="nba_data",
        source_units="tenths_ft_rim_origin",
        season=season,
        game_id=df["_gid"],
        event_id=df["GAME_EVENT_ID"].cast(pl.Int64),
        period=df["PERIOD"],
        minutes=df["MINUTES_REMAINING"],
        seconds=df["SECONDS_REMAINING"],
        player_id=df["PLAYER_ID"],
        player_name=df["PLAYER_NAME"],
        team_id=df["TEAM_ID"],
        src_x=src_x,
        src_y=src_y,
        x=(src_x / 10).to_numpy(),
        y=(src_y / 10).to_numpy(),
        made=_outcome(df["SHOT_MADE_FLAG"], made="1", missed="0"),
        shot_type=df["SHOT_TYPE"],
        action_type=df["ACTION_TYPE"],
    )


_MIN_SCALE_AGREEMENT = 0.99


def _is_div10_scale(df: pl.DataFrame, src_x: pl.Series, src_y: pl.Series, name: str) -> bool:
    """True if LOC_X/LOC_Y are feet/10, False if feet, judged against SHOT_DISTANCE.

    Raises ``ValueError`` when the better reading reproduces fewer than 99% of the
    SHOT_DISTANCE values, or when the two readings agree equally often. An empty file
    has no evidence and is read as feet.
    """
    if df.height == 0:
        return False
    target = df["SHOT_DISTANCE"].cast(pl.Float64).to_numpy()
    sx, sy = src_x.to_numpy(), src_y.to_numpy()

    def agreement(x: Any, y: Any) -> float:
        floors = np.floor(np.hypot(x, y) + 1e-9)
        return float(np.mean(floors == target))

    plain = agreement(sx, sy - 5.25)
    scaled = agreement(sx * 10, (sy - 5.25) * 10 - 5.25)
    if max(plain, scaled) < _MIN_SCALE_AGREEMENT or plain == scaled:
        raise ValueError(
            f"{name}: cannot determine the LOC_X/LOC_Y scale from SHOT_DISTANCE "
            f"(agreement as feet {plain:.4f}, as feet/10 {scaled:.4f}; need one reading "
            f"at or above {_MIN_SCALE_AGREEMENT} and clearly ahead)"
        )
    return scaled > plain


def read_domsamangy(path: str | Path) -> pl.DataFrame:
    """Read a DomSamangy/NBA_Shots_04_25 file (.zip or .csv) into the canonical table.

    LOC_X/LOC_Y are feet with x mirrored and y measured from the baseline, so
    ``x_ft = -LOC_X`` and ``y_ft = LOC_Y - 5.25``. Two files (NBA_2021, NBA_2022) store
    the coordinates ten times smaller, with x in nba_data's sign (``x_ft = 10 * LOC_X``,
    ``y_ft = 10 * (LOC_Y - 5.25) - 5.25``); the scale is chosen per file by which reading
    reproduces the SHOT_DISTANCE column (a file where neither does raises ``ValueError``).
    SHOT_MADE "TRUE" is a make and "FALSE" a miss (any case); any other value gives a null
    ``made``. ``event_id`` is null because the source has no GAME_EVENT_ID.
    """
    p = Path(path)
    df = pl.read_csv(io.BytesIO(_read_csv_bytes(p)), infer_schema_length=0)
    src_x = df["LOC_X"].cast(pl.Float64)
    src_y = df["LOC_Y"].cast(pl.Float64)
    n = df.height
    x, y = (-src_x).to_numpy(), (src_y - 5.25).to_numpy()
    units = "ft_baseline_origin_mirrored_x"
    if _is_div10_scale(df, src_x, src_y, p.name):
        # NBA_2021 and NBA_2022 store LOC_X as feet/10 in nba_data's sign and LOC_Y as
        # baseline-feet/10 + 5.25. SHOT_DISTANCE cannot detect the x sign; the cross-source
        # test against nba_data (test_sources_agree_for_every_overlapping_season) pins it.
        x = np.round(src_x.to_numpy() * 10, 1)
        y = np.round((src_y.to_numpy() - 5.25) * 10 - 5.25, 1)
        units = "ft_baseline_origin_div10"
    return _assemble(
        p,
        source="NBA_Shots_04_25",
        source_units=units,
        season=df["SEASON_2"],
        game_id=df["GAME_ID"].str.zfill(10),
        event_id=pl.Series([None] * n, dtype=pl.Int64),
        period=df["QUARTER"].cast(pl.Int8),
        minutes=df["MINS_LEFT"],
        seconds=df["SECS_LEFT"],
        player_id=df["PLAYER_ID"],
        player_name=df["PLAYER_NAME"],
        team_id=df["TEAM_ID"],
        src_x=src_x,
        src_y=src_y,
        x=x,
        y=y,
        made=_outcome(df["SHOT_MADE"].str.to_uppercase(), made="TRUE", missed="FALSE"),
        shot_type=df["SHOT_TYPE"],
        action_type=df["ACTION_TYPE"],
    )


def read_shots(paths: Iterable[str | Path]) -> pl.DataFrame:
    """Read several raw files, dispatching on filename, and concatenate them."""
    frames: list[pl.DataFrame] = []
    for raw_path in paths:
        p = Path(raw_path)
        if p.name.startswith("shotdetail_"):
            frames.append(read_nba_shotdetail(p))
        elif p.name.startswith("NBA_") and "_Shots" in p.name:
            frames.append(read_domsamangy(p))
        else:
            raise ValueError(f"unrecognized shot file name: {p.name}")
    if not frames:
        raise ValueError("no input files")
    return pl.concat(frames)
