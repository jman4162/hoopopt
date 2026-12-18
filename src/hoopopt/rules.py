"""Scoring rules: a three-point line plus optional radial zones worth more."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

from hoopopt.geometry import Court, distance_ft, in_bounds


class RuleSetError(ValueError):
    """Raised for an invalid rule set or rule-set file."""


CONTROL_ID = "nba_2025_26"
"""Id of the unmodified NBA rule set. A rule set with zones may never carry it."""


def _is_real(value: object) -> bool:
    """True for a real number other than a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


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
    """A court, a three-point line and optional radial zones worth more points.

    ``base_id`` names the zoneless rule set this one extends; :meth:`with_zones` builds
    derived ids from it. Left empty, it is taken from ``id``: a zone suffix that matches
    ``zones`` (``+4pt32`` and so on) is stripped, and any other id is used as it is. No
    rule set with zones may use the control id ``nba_2025_26``.
    """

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
    base_id: str = ""

    def __post_init__(self) -> None:
        if self.zones and self.id == CONTROL_ID:
            raise RuleSetError(f"a rule set with zones cannot use the control id {CONTROL_ID!r}")
        if not self.base_id:
            suffix = _zone_suffix(self.zones)
            base = self.id[: -len(suffix)] if suffix and self.id.endswith(suffix) else self.id
            object.__setattr__(self, "base_id", base or self.id)
        tol = self.boundary_tolerance_ft
        if not _is_real(tol) or not math.isfinite(tol) or tol < 0:
            raise RuleSetError(f"boundary_tolerance_ft must be finite and >= 0, got {tol!r}")
        prev_pts = 3
        prev_r = self.three_point.radius_ft
        for z in self.zones:
            if isinstance(z.points, bool) or not isinstance(z.points, int | np.integer):
                raise RuleSetError(f"zone points must be an integer, got {z.points!r}")
            if not _is_real(z.radius_ft) or not math.isfinite(z.radius_ft):
                raise RuleSetError(f"zone radius_ft must be a finite number, got {z.radius_ft!r}")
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
        """A copy with exactly ``zones``, replacing any this rule set has.

        Without ``id``, the copy is named ``base_id`` plus its zones, e.g.
        ``nba_2025_26+4pt32``, or ``base_id`` alone when ``zones`` is empty.
        """
        if id is None:
            id = self.base_id + _zone_suffix(zones)
        return replace(self, id=id, zones=tuple(zones))


def _zone_suffix(zones: tuple[RadialZone, ...]) -> str:
    """Id suffix for ``zones``, e.g. ``+4pt32+5pt36``; empty for no zones."""
    return "".join(f"+{z.points}pt{z.radius_ft:g}" for z in zones)


_ALLOWED_KEYS = {"id", "version", "base", "zones", "boundary_tolerance_ft"}


def _yaml_points(value: Any) -> int:
    """Zone points from YAML: an integer, or a float with no fractional part."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RuleSetError(f"zone points must be an integer, got {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise RuleSetError(f"zone points must be a whole number, got {value!r}")
    return int(value)


def _yaml_number(value: Any, name: str) -> float:
    """A finite number from YAML; bools and strings are rejected."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RuleSetError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise RuleSetError(f"{name} must be finite, got {value!r}")
    return float(value)


def load_ruleset(path: str | Path) -> RuleSet:
    """Load a rule set from YAML with ``yaml.safe_load``; unknown keys are errors.

    A file that defines zones but no ``id`` gets the id :meth:`RuleSet.with_zones` would
    give. A file that pairs zones with the control id ``nba_2025_26`` is rejected by
    :class:`RuleSet` itself.
    """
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
        zones.append(
            RadialZone(_yaml_points(z["points"]), _yaml_number(z["radius_ft"], "zone radius_ft"))
        )
    base = nba_2025_26()
    rs = base.with_zones(*zones, id=str(raw["id"]) if "id" in raw else None)
    if "version" in raw:
        rs = replace(rs, version=str(raw["version"]))
    if "boundary_tolerance_ft" in raw:
        tol = _yaml_number(raw["boundary_tolerance_ft"], "boundary_tolerance_ft")
        rs = replace(rs, boundary_tolerance_ft=tol)
    return rs
