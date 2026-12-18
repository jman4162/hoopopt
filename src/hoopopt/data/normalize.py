"""Strata and validity filtering on the canonical shot table."""

from __future__ import annotations

import numpy as np
import polars as pl

from hoopopt.geometry import Court, in_bounds
from hoopopt.types import ShotArrays


def add_strata(df: pl.DataFrame, *, period_end_s: int = 3) -> pl.DataFrame:
    """Add Boolean ``period_end``: seconds left in the period <= ``period_end_s``."""
    return df.with_columns((pl.col("period_seconds_left") <= period_end_s).alias("period_end"))


def filter_valid(df: pl.DataFrame, court: Court) -> tuple[pl.DataFrame, dict[str, int]]:
    """Drop rows with missing or off-court coordinates, no period clock, or no outcome.

    Returns the kept rows and a count per reason. The reasons are exclusive, checked in the
    order missing_coordinates, out_of_bounds, missing_period_clock, missing_outcome (a null
    ``made``), and every key is always present (0 when no row failed it).
    """
    x = df["x_ft"].to_numpy()
    y = df["y_ft"].to_numpy()
    missing = np.isnan(x) | np.isnan(y)
    with np.errstate(invalid="ignore"):
        oob = ~missing & ~in_bounds(court, x, y)
    no_clock = ~(missing | oob) & df["period_seconds_left"].is_null().to_numpy()
    no_outcome = ~(missing | oob | no_clock) & df["made"].is_null().to_numpy()
    reasons = {
        "missing_coordinates": int(missing.sum()),
        "out_of_bounds": int(oob.sum()),
        "missing_period_clock": int(no_clock.sum()),
        "missing_outcome": int(no_outcome.sum()),
    }
    return df.filter(pl.Series(~(missing | oob | no_clock | no_outcome))), reasons


def to_shot_arrays(df: pl.DataFrame) -> ShotArrays:
    """Convert a stratified, validated frame to :class:`ShotArrays`.

    ``game`` and ``shooter`` are dense codes for this call only; ``game_id`` and
    ``shooter_id`` carry the canonical string IDs for joins across calls.
    """
    if "period_end" not in df.columns:
        raise ValueError("period_end column missing; call add_strata first")
    for col in (
        "x_ft",
        "y_ft",
        "made",
        "official_points",
        "game_id",
        "shooter_id",
        "shooter_name",
        "season",
        "period_end",
    ):
        n = df[col].null_count()
        if n:
            raise ValueError(f"column {col!r} has {n} null values; filter them before conversion")
    codes = df.select(
        (pl.col("game_id").rank("dense").cast(pl.Int64) - 1).alias("game"),
        (pl.col("shooter_id").rank("dense").cast(pl.Int64) - 1).alias("shooter"),
    )
    return ShotArrays(
        x_ft=df["x_ft"].to_numpy().astype(np.float64),
        y_ft=df["y_ft"].to_numpy().astype(np.float64),
        made=df["made"].to_numpy().astype(np.bool_),
        is_three=(df["official_points"] == 3).to_numpy().astype(np.bool_),
        game=codes["game"].to_numpy().astype(np.int64),
        game_id=df["game_id"].to_numpy().astype(np.str_),
        shooter=codes["shooter"].to_numpy().astype(np.int64),
        shooter_id=df["shooter_id"].to_numpy().astype(np.str_),
        shooter_name=df["shooter_name"].to_numpy().astype(np.str_),
        season=df["season"].to_numpy().astype(np.str_),
        period_end=df["period_end"].to_numpy().astype(np.bool_),
    )
