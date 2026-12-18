"""Court geometry in feet.

Origin is the rim center projected to the floor, x is lateral (NBA.com LOC_X
sign), y points toward midcourt. ``angle_rad = atan2(x, y)``: 0 points at
midcourt, +pi/2 at the +x sideline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Court:
    length_ft: float = 94.0
    width_ft: float = 50.0
    basket_from_baseline_ft: float = 5.25

    @property
    def half_width_ft(self) -> float:
        return self.width_ft / 2

    @property
    def baseline_y_ft(self) -> float:
        return -self.basket_from_baseline_ft

    @property
    def midcourt_y_ft(self) -> float:
        return self.length_ft / 2 - self.basket_from_baseline_ft

    @property
    def far_baseline_y_ft(self) -> float:
        return self.length_ft - self.basket_from_baseline_ft


NBA_COURT = Court()


def distance_ft(x: ArrayLike, y: ArrayLike) -> FloatArray:
    """Distance from the rim center."""
    return np.hypot(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))


def angle_rad(x: ArrayLike, y: ArrayLike) -> FloatArray:
    """Angle from the midcourt direction: atan2(x, y)."""
    return np.arctan2(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))


def in_bounds(court: Court, x: ArrayLike, y: ArrayLike) -> NDArray[np.bool_]:
    """True where the point is on the court, edges included. NaN is False."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return (
            (np.abs(xa) <= court.half_width_ft)
            & (ya >= court.baseline_y_ft)
            & (ya <= court.far_baseline_y_ft)
        )


def _odd(n: int) -> int:
    return n if n % 2 == 1 else n + 1


def _max_theta(court: Court, radius_ft: float) -> float:
    """Largest |angle| from the +y axis at which the circle is on the court."""
    if radius_ft > court.half_width_ft:
        return math.asin(court.half_width_ft / radius_ft)
    return math.acos(max(-1.0, court.baseline_y_ft / radius_ft))


def arc_points(court: Court, radius_ft: float, n: int = 200) -> tuple[FloatArray, FloatArray]:
    """The in-court part of the circle about the rim, ordered from -x to +x.

    ``n`` is rounded up to an odd count so the point at angle 0 is included.
    """
    tmax = _max_theta(court, radius_ft)
    theta = np.linspace(-tmax, tmax, _odd(n))
    return radius_ft * np.sin(theta), radius_ft * np.cos(theta)


def three_point_line_points(
    court: Court,
    radius_ft: float = 23.75,
    corner_ft: float = 22.0,
    n: int = 200,
) -> tuple[FloatArray, FloatArray]:
    """Polyline from the left baseline, up the corner, over the arc, down the right corner."""
    y_corner = math.sqrt(radius_ft**2 - corner_ft**2)
    tmax = math.asin(corner_ft / radius_ft)
    theta = np.linspace(-tmax, tmax, _odd(n))
    ax = radius_ft * np.sin(theta)
    ay = radius_ft * np.cos(theta)
    ax[0], ax[-1] = -corner_ft, corner_ft
    ay[0] = ay[-1] = y_corner
    x = np.concatenate(([-corner_ft], ax, [corner_ft]))
    y = np.concatenate(([court.baseline_y_ft], ay, [court.baseline_y_ft]))
    return x, y
