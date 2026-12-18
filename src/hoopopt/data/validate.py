"""Validation report: exclusions, nulls, and geometry vs official point labels."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import polars as pl

from hoopopt.data.normalize import filter_valid
from hoopopt.geometry import in_bounds
from hoopopt.rules import RuleSet


@dataclass(frozen=True)
class ValidationReport:
    """Row counts, exclusions and label checks for one canonical shot table.

    ``excluded`` is :func:`~hoopopt.data.normalize.filter_valid`'s count per reason, with
    every key present: missing_coordinates, out_of_bounds, missing_period_clock and
    missing_outcome. The official-label counts use only the rows that pass those checks.
    """

    n_rows: int
    excluded: dict[str, int]
    official_agree: int
    official_disagree: int
    disagree_near_boundary: int
    null_counts: dict[str, int]
    rows_by_season: dict[str, int]
    official_missing: int
    null_counts_by_season: dict[str, dict[str, int]]
    null_counts_by_distance_band: dict[str, dict[str, int]]
    coordinate_quality: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_BAND_EDGES = (0.0, 24.0, 28.0, 32.0, 36.0, 40.0, float("inf"))
_BAND_LABELS = ("0-24", "24-28", "28-32", "32-36", "36-40", "40+")


def _null_counts(df: pl.DataFrame) -> dict[str, int]:
    return {c: int(n) for c, n in zip(df.columns, df.null_count().row(0), strict=True)}


def validation_report(df: pl.DataFrame, ruleset: RuleSet) -> ValidationReport:
    """Compare ``official_points`` with ``ruleset.points_for`` on valid rows."""
    kept, excluded = filter_valid(df, ruleset.court)
    labelled = kept.filter(pl.col("official_points").is_not_null())
    x = labelled["x_ft"].to_numpy()
    y = labelled["y_ft"].to_numpy()
    disagree = ruleset.points_for(x, y) != labelled["official_points"].to_numpy()
    near = ruleset.near_boundary(x, y)
    season_counts = df.group_by("season").len().sort("season")

    by_season = {
        str(key[0]): _null_counts(part)
        for key, part in df.partition_by("season", as_dict=True).items()
    }
    xa = df["x_ft"].to_numpy()
    ya = df["y_ft"].to_numpy()
    coord_ok = ~(np.isnan(xa) | np.isnan(ya))
    with np.errstate(invalid="ignore"):
        in_court = coord_ok & in_bounds(ruleset.court, xa, ya)
    dist = np.hypot(xa, ya)
    by_band: dict[str, dict[str, int]] = {}
    for lab, lo, hi in zip(_BAND_LABELS, _BAND_EDGES[:-1], _BAND_EDGES[1:], strict=True):
        with np.errstate(invalid="ignore"):
            sel = coord_ok & (dist >= lo) & (dist < hi)
        by_band[lab] = _null_counts(df.filter(pl.Series(sel)))
    quality = {
        "past_midcourt": int((in_court & (ya > ruleset.court.midcourt_y_ft)).sum()),
        "near_boundary": int(ruleset.near_boundary(xa, ya)[in_court].sum()),
    }
    return ValidationReport(
        n_rows=df.height,
        excluded=excluded,
        official_agree=int((~disagree).sum()),
        official_disagree=int(disagree.sum()),
        disagree_near_boundary=int((disagree & near).sum()),
        null_counts=_null_counts(df),
        rows_by_season=dict(zip(season_counts["season"], season_counts["len"], strict=True)),
        official_missing=int(kept.height - labelled.height),
        null_counts_by_season=by_season,
        null_counts_by_distance_band=by_band,
        coordinate_quality=quality,
    )
