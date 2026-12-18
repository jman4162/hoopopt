import math

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from hoopopt.shots.calibration import line_radius, order_percentile

targets = st.floats(0.0, 2.0)
draws = st.lists(st.floats(25.0, 33.0) | st.just(math.inf), min_size=1, max_size=60)


@given(
    steps=st.lists(st.floats(0.001, 0.2), min_size=1, max_size=40),
    target_1=targets,
    target_2=targets,
)
def test_lower_target_never_moves_the_line_in(
    steps: list[float], target_1: float, target_2: float
) -> None:
    value = 2.0 - np.cumsum(steps)  # strictly decreasing
    radii = 25.0 + 0.05 * np.arange(len(steps))
    low, high = sorted((target_1, target_2))
    assert line_radius(radii, value, low) >= line_radius(radii, value, high)


@given(values=draws, q=st.floats(0.0, 1.0))
def test_order_percentile_is_one_of_the_draws(values: list[float], q: float) -> None:
    assert order_percentile(values, q) in values
