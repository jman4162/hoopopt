import math

import numpy as np

from hoopopt.geometry import (
    NBA_COURT,
    angle_rad,
    arc_points,
    distance_ft,
    in_bounds,
    three_point_line_points,
)


def test_distance_and_angle() -> None:
    assert distance_ft(3, 4) == 5
    assert angle_rad(0, 10) == 0
    assert math.isclose(float(angle_rad(10, 0)), math.pi / 2)
    assert math.isclose(float(angle_rad(-10, 0)), -math.pi / 2)


def test_court_landmarks() -> None:
    c = NBA_COURT
    assert (c.half_width_ft, c.baseline_y_ft, c.midcourt_y_ft, c.far_baseline_y_ft) == (
        25.0,
        -5.25,
        41.75,
        88.75,
    )


def test_in_bounds_edges() -> None:
    xs = np.array([0, 25, 25.01, 0, 0, 0, 0, np.nan])
    ys = np.array([0, 0, 0, -5.25, -5.3, 88.75, 88.8, 0])
    assert in_bounds(NBA_COURT, xs, ys).tolist() == [
        True,
        True,
        False,
        True,
        False,
        True,
        False,
        False,
    ]


def test_arc_clipped_to_sidelines() -> None:
    x, y = arc_points(NBA_COURT, 32.0)
    assert np.all(np.abs(x) <= 25 + 1e-9)
    assert np.allclose(np.hypot(x, y), 32.0)
    assert math.isclose(x[0], -25.0) and math.isclose(x[-1], 25.0)
    assert math.isclose(y[0], math.sqrt(32**2 - 25**2), rel_tol=1e-9)  # 19.975


def test_short_arc_meets_baseline() -> None:
    x, y = arc_points(NBA_COURT, 20.0)
    assert math.isclose(y[0], -5.25) and math.isclose(x[0], -math.sqrt(400 - 5.25**2))


def test_three_point_polyline() -> None:
    x, y = three_point_line_points(NBA_COURT)
    assert (x[0], y[0]) == (-22.0, -5.25) and (x[-1], y[-1]) == (22.0, -5.25)
    assert math.isclose(y.max(), 23.75)
    yc = math.sqrt(23.75**2 - 22**2)
    assert np.any(np.isclose(x, -22.0) & np.isclose(y, yc))
