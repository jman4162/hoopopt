"""Canonical shot table schema shared by every source adapter."""

from __future__ import annotations

import polars as pl

CANONICAL_SCHEMA: dict[str, pl.DataType] = {
    "league": pl.Utf8(),
    "season": pl.Utf8(),
    "game_id": pl.Utf8(),
    "event_id": pl.Int64(),
    "period": pl.Int8(),
    "period_seconds_left": pl.Int16(),
    "shooter_id": pl.Utf8(),
    "shooter_name": pl.Utf8(),
    "team_id": pl.Utf8(),
    "x_ft": pl.Float64(),
    "y_ft": pl.Float64(),
    "source_x": pl.Float64(),
    "source_y": pl.Float64(),
    "source_units": pl.Utf8(),
    "distance_ft": pl.Float64(),
    "angle_rad": pl.Float64(),
    "made": pl.Boolean(),
    "official_points": pl.Int8(),
    "action_type": pl.Utf8(),
    "shot_clock_ms": pl.Int32(),
    "score_diff_before": pl.Int16(),
    "source": pl.Utf8(),
    "source_sha256": pl.Utf8(),
}


class SchemaError(ValueError):
    """The frame does not match :data:`CANONICAL_SCHEMA`."""


def validate_schema(df: pl.DataFrame) -> None:
    """Raise ``SchemaError`` unless columns, order and dtypes match exactly."""
    expected = list(CANONICAL_SCHEMA)
    if df.columns != expected:
        missing = [c for c in expected if c not in df.columns]
        extra = [c for c in df.columns if c not in CANONICAL_SCHEMA]
        raise SchemaError(
            f"columns differ from canonical schema: missing={missing}, extra={extra}, "
            f"order_ok={[c for c in df.columns if c in CANONICAL_SCHEMA] == [c for c in expected if c in df.columns]}"
        )
    bad = {
        c: (str(df.schema[c]), str(CANONICAL_SCHEMA[c]))
        for c in expected
        if df.schema[c] != CANONICAL_SCHEMA[c]
    }
    if bad:
        raise SchemaError(f"dtype mismatch (got, expected): {bad}")
