import numpy as np
from hypothesis import assume, example, given
from hypothesis import strategies as st

from hoopopt import NBA_COURT, RadialZone, nba_2025_26
from hoopopt.geometry import distance_ft, in_bounds

C = nba_2025_26()
M = C.with_zones(RadialZone(4, 32.0), RadialZone(5, 36.0), RadialZone(6, 40.0))

xs = st.floats(-25, 25)
ys = st.floats(-5.25, 88.75)


@given(x=xs, y=ys, t=st.floats(0, 1))
# One step over each zone edge; random pairs rarely land on both sides of a single edge.
@example(x=0.0, y=34.0, t=30 / 34)
@example(x=0.0, y=38.0, t=34 / 38)
@example(x=0.0, y=42.0, t=38 / 42)
def test_points_monotone_along_a_ray(x: float, y: float, t: float) -> None:
    # The rim is the origin and the court is convex, so (t * x, t * y) is on the court too.
    assert M.points_for(t * x, t * y).item() <= M.points_for(x, y).item()


@given(x=xs, y=ys)
def test_extra_zones_never_change_inner_scoring(x: float, y: float) -> None:
    assume(float(distance_ft(x, y)) <= 32.0)
    assert M.points_for(x, y).item() == C.points_for(x, y).item()


@given(x=xs, y=ys)
def test_points_in_allowed_set(x: float, y: float) -> None:
    assume(bool(in_bounds(NBA_COURT, x, y)))
    assert np.isin(M.points_for(x, y), [2, 3, 4, 5, 6]).all()
