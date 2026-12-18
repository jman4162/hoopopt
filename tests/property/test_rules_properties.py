import math

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st

from hoopopt import NBA_COURT, RadialZone, nba_2025_26
from hoopopt.geometry import distance_ft, in_bounds

C = nba_2025_26()
M = C.with_zones(RadialZone(4, 32.0), RadialZone(5, 36.0), RadialZone(6, 40.0))

xs = st.floats(-25, 25)
ys = st.floats(-5.25, 88.75)


@given(
    theta=st.floats(-math.pi / 2, math.pi / 2),
    r1=st.floats(0, 80),
    r2=st.floats(0, 80),
)
def test_points_monotone_along_a_ray(theta: float, r1: float, r2: float) -> None:
    assume(r1 < r2)
    p1 = (r1 * math.sin(theta), r1 * math.cos(theta))
    p2 = (r2 * math.sin(theta), r2 * math.cos(theta))
    assume(bool(in_bounds(NBA_COURT, *p1)) and bool(in_bounds(NBA_COURT, *p2)))
    assert M.points_for(*p1).item() <= M.points_for(*p2).item()


@given(x=xs, y=ys)
def test_extra_zones_never_change_inner_scoring(x: float, y: float) -> None:
    assume(float(distance_ft(x, y)) <= 32.0)
    assert M.points_for(x, y).item() == C.points_for(x, y).item()


@given(x=xs, y=ys)
def test_points_in_allowed_set(x: float, y: float) -> None:
    assume(bool(in_bounds(NBA_COURT, x, y)))
    assert np.isin(M.points_for(x, y), [2, 3, 4, 5, 6]).all()
