"""Scoring rules: a three-point line plus optional radial zones worth more."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

from hoopopt.geometry import Court, distance_ft, in_bounds


class RuleSetError(ValueError):
    """Raised for an invalid rule set or rule-set file."""


@dataclass(frozen=True)
class ThreePointLine:
    radius_ft: float = 23.75
    corner_ft: float = 22.0

    @property
    def corner_y_ft(self) -> float:
        return math.sqrt(self.radius_ft**2 - self.corner_ft**2)


@dataclass(frozen=True)
class RadialZone:
    """Shots strictly farther than ``radius_ft`` from the rim are worth ``points``."""

    points: int
    radius_ft: float


@dataclass(frozen=True)
class RuleSet:
    id: str
    version: str
    court: Court
    three_point: ThreePointLine
    zones: tuple[RadialZone, ...] = ()
    shot_clock_s: int = 24
    period_s: int = 720
    overtime_s: int = 300
    touch_line: Literal["lower_value"] = "lower_value"
    eligibility: Literal["full_court"] = "full_court"
    boundary_tolerance_ft: float = 0.5

    def __post_init__(self) -> None:
        prev_pts = 3
        prev_r = self.three_point.radius_ft
        for z in self.zones:
            if z.points < 4:
                raise RuleSetError(f"zone points must be >= 4, got {z.points}")
            if z.points <= prev_pts:
                raise RuleSetError("zone points must be strictly increasing")
            if z.radius_ft <= prev_r:
                raise RuleSetError(
                    "zone radii must be strictly increasing and beyond the three-point arc"
                )
            prev_pts, prev_r = z.points, z.radius_ft

    @property
    def max_points(self) -> int:
        return self.zones[-1].points if self.zones else 3

    def points_for(self, x: ArrayLike, y: ArrayLike) -> NDArray[np.int8]:
        """Points for a made shot at (x, y); -1 where the location is invalid or off court."""
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        d = distance_ft(xa, ya)
        tp = self.three_point
        with np.errstate(invalid="ignore"):
            beyond = np.where(ya <= tp.corner_y_ft, np.abs(xa) > tp.corner_ft, d > tp.radius_ft)
            pts = np.where(beyond, 3, 2).astype(np.int8)
            for z in self.zones:
                pts = np.where(d > z.radius_ft, np.int8(z.points), pts).astype(np.int8)
        valid = in_bounds(self.court, xa, ya)
        return np.where(valid, pts, np.int8(-1)).astype(np.int8)

    def near_boundary(self, x: ArrayLike, y: ArrayLike) -> NDArray[np.bool_]:
        """True where the point is within tolerance of any scoring boundary."""
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        d = distance_ft(xa, ya)
        tp = self.three_point
        with np.errstate(invalid="ignore"):
            gap = np.where(
                ya <= tp.corner_y_ft,
                np.abs(np.abs(xa) - tp.corner_ft),
                np.abs(d - tp.radius_ft),
            )
            for z in self.zones:
                gap = np.minimum(gap, np.abs(d - z.radius_ft))
            return np.asarray(gap <= self.boundary_tolerance_ft, dtype=np.bool_)

    def with_zones(self, *zones: RadialZone, id: str | None = None) -> RuleSet:
        if id is None:
            parts = "".join(f"+{z.points}pt{z.radius_ft:g}" for z in zones)
            id = f"{self.id}{parts}"
        return replace(self, id=id, zones=tuple(zones))


_ALLOWED_KEYS = {"id", "version", "base", "zones", "boundary_tolerance_ft"}


def load_ruleset(path: str | Path) -> RuleSet:
    """Load a rule set from YAML with ``yaml.safe_load``; unknown keys are errors."""
    from hoopopt.rulesets.nba import nba_2025_26

    try:
        raw: Any = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as e:
        raise RuleSetError(f"invalid YAML in {path}: {e}") from e
    if not isinstance(raw, dict):
        raise RuleSetError("rule-set file must be a mapping")
    extra = set(raw) - _ALLOWED_KEYS
    if extra:
        raise RuleSetError(f"unknown keys: {sorted(extra)}")
    if raw.get("base") != "nba_2025_26":
        raise RuleSetError("base must be 'nba_2025_26'")
    zones_raw = raw.get("zones", [])
    if not isinstance(zones_raw, list):
        raise RuleSetError("zones must be a list")
    zones: list[RadialZone] = []
    for z in zones_raw:
        if not isinstance(z, dict) or set(z) != {"points", "radius_ft"}:
            raise RuleSetError("each zone needs exactly 'points' and 'radius_ft'")
        try:
            zones.append(RadialZone(int(z["points"]), float(z["radius_ft"])))
        except (TypeError, ValueError) as e:
            raise RuleSetError(f"bad zone {z!r}") from e
    rs = nba_2025_26()
    if "id" in raw:
        rs = replace(rs, id=str(raw["id"]))
    if "version" in raw:
        rs = replace(rs, version=str(raw["version"]))
    if "boundary_tolerance_ft" in raw:
        try:
            rs = replace(rs, boundary_tolerance_ft=float(raw["boundary_tolerance_ft"]))
        except (TypeError, ValueError) as e:
            raise RuleSetError("boundary_tolerance_ft must be a number") from e
    return replace(rs, zones=tuple(zones))
