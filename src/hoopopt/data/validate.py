"""Validation report: exclusions, nulls, and geometry vs official point labels."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import polars as pl

from hoopopt.data.normalize import filter_valid
from hoopopt.rules import RuleSet


@dataclass(frozen=True)
class ValidationReport:
    n_rows: int
    excluded: dict[str, int]
    official_agree: int
    official_disagree: int
    disagree_near_boundary: int
    null_counts: dict[str, int]
    rows_by_season: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validation_report(df: pl.DataFrame, ruleset: RuleSet) -> ValidationReport:
    """Compare ``official_points`` with ``ruleset.points_for`` on valid rows."""
    kept, excluded = filter_valid(df, ruleset.court)
    x = kept["x_ft"].to_numpy()
    y = kept["y_ft"].to_numpy()
    official = kept["official_points"].to_numpy()
    disagree = ruleset.points_for(x, y) != official
    near = ruleset.near_boundary(x, y)
    season_counts = df.group_by("season").len().sort("season")
    return ValidationReport(
        n_rows=df.height,
        excluded=excluded,
        official_agree=int((~disagree).sum()),
        official_disagree=int(disagree.sum()),
        disagree_near_boundary=int((disagree & near).sum()),
        null_counts={c: int(n) for c, n in zip(df.columns, df.null_count().row(0), strict=True)},
        rows_by_season=dict(zip(season_counts["season"], season_counts["len"], strict=True)),
    )
