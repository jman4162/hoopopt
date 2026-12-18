"""What-if make rates past the range where the data support a fitted curve.

Implements "Five and six points" of Amendment 1 in
``experiments/multi_point/preregistration.md``. Every rate here is an assumption about shots
that players rarely take, so every ``WhatIfLine`` carries a label that starts with "what-if".
Distances are in feet from the rim center, rates are probabilities and values are points per
attempt.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hoopopt.shots.calibration import BASE_FT, rate_just_beyond

WHAT_IF_EXPONENTS: Mapping[str, float] = {"optimistic": 1.0, "central": 2.0, "pessimistic": 4.0}


def what_if_rate(
    distance_ft: ArrayLike, *, rate_at_base: float, exponent: float, base_ft: float = BASE_FT
) -> NDArray[np.float64]:
    """What-if make probability: ``rate_at_base * (base_ft / distance_ft) ** exponent``.

    ``distance_ft`` and ``base_ft`` are in feet, and ``rate_at_base`` is the shooter's make
    probability at ``base_ft``. Exponent 2 is the rate at which a fixed-size target gets harder to
    hit when the spread of shots grows in proportion to distance. The result has the shape of
    ``distance_ft``. Raises ``ValueError`` for a distance under ``base_ft``, where the fitted
    curve applies, for a ``rate_at_base`` outside [0, 1] and for a negative or infinite
    ``exponent``.
    """
    if not 0.0 <= rate_at_base <= 1.0:
        raise ValueError("rate_at_base must be a probability from 0 to 1")
    if not (math.isfinite(exponent) and exponent >= 0):
        raise ValueError("exponent must be non-negative and finite")
    d = np.asarray(distance_ft, dtype=np.float64)
    if not np.all(d >= base_ft):
        raise ValueError(f"distance_ft must be at least base_ft ({base_ft:g} ft)")
    return np.asarray(rate_at_base * (base_ft / d) ** exponent, dtype=np.float64)


@dataclass(frozen=True)
class WhatIfLine:
    """An assumed make rate and shot value for a line past the supported range.

    ``label`` starts with "what-if" and names the scenario. ``radius_ft`` is the line's distance
    in feet. ``make_rate`` is the mean make probability over the 1 ft beyond the line, and
    ``value`` is ``points * make_rate``, in points per attempt.
    """

    label: str
    points: int
    radius_ft: float
    exponent: float
    make_rate: float
    value: float


def what_if_line(
    scenario: str, *, points: int, radius_ft: float, rate_at_base: float
) -> WhatIfLine:
    """Make rate and value of a ``points``-point line at ``radius_ft`` under a named scenario.

    ``scenario`` is a key of ``WHAT_IF_EXPONENTS``. ``radius_ft`` is in feet and at least 33.5.
    ``rate_at_base`` is the shooter's modeled make probability at 33.5 ft. The make rate is the
    ``rate_just_beyond`` average of ``what_if_rate`` over the 1 ft beyond the line. Raises
    ``ValueError`` for an unknown scenario or a radius under 33.5 ft.
    """
    if scenario not in WHAT_IF_EXPONENTS:
        raise ValueError(
            f"unknown scenario {scenario!r}; choose from {', '.join(WHAT_IF_EXPONENTS)}"
        )
    if not radius_ft >= BASE_FT:
        raise ValueError(f"radius_ft must be at least {BASE_FT:g} ft")
    exponent = WHAT_IF_EXPONENTS[scenario]

    def rate(d: NDArray[np.float64]) -> NDArray[np.float64]:
        return what_if_rate(d, rate_at_base=rate_at_base, exponent=exponent)

    make_rate = float(rate_just_beyond(rate, radius_ft))
    return WhatIfLine(
        label=f"what-if, {scenario}: {points} points from {radius_ft:g} ft",
        points=points,
        radius_ft=float(radius_ft),
        exponent=exponent,
        make_rate=make_rate,
        value=points * make_rate,
    )
