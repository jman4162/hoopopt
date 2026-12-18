import math

import numpy as np
import pytest

from hoopopt.shots.scenarios import WHAT_IF_EXPONENTS, what_if_line, what_if_rate


def test_exponents_are_the_preregistered_ones() -> None:
    assert WHAT_IF_EXPONENTS == {"optimistic": 1.0, "central": 2.0, "pessimistic": 4.0}


def test_what_if_matches_the_hand_numbers() -> None:
    hand = {1.0: (0.286, 0.258), 2.0: (0.263, 0.213), 4.0: (0.221, 0.146)}
    for exponent, expected in hand.items():
        got = what_if_rate([36.5, 40.5], rate_at_base=0.312, exponent=exponent)
        np.testing.assert_allclose(got, expected, atol=0.001)


def test_what_if_is_continuous_at_the_base_and_rejects_inner_distances() -> None:
    just_past = np.nextafter(33.5, 34.0)
    for exponent in (1.0, 2.0, 4.0):
        got = what_if_rate([33.5, just_past], rate_at_base=0.312, exponent=exponent)
        np.testing.assert_allclose(got, 0.312, rtol=1e-12)
        for inner in (33.4, [36.0, np.nextafter(33.5, 0.0)], math.nan):
            with pytest.raises(ValueError, match="distance_ft"):
                what_if_rate(inner, rate_at_base=0.312, exponent=exponent)


def test_what_if_rate_follows_another_base() -> None:
    got = what_if_rate([[30.0], [60.0]], rate_at_base=0.4, exponent=2.0, base_ft=30.0)
    np.testing.assert_allclose(got, [[0.4], [0.1]], rtol=1e-12)
    with pytest.raises(ValueError, match="distance_ft"):
        what_if_rate(33.5, rate_at_base=0.4, exponent=2.0, base_ft=34.0)


def test_what_if_rate_rejects_rates_that_are_not_probabilities() -> None:
    for rate in (-0.1, 31.2, math.nan):
        with pytest.raises(ValueError, match="rate_at_base"):
            what_if_rate(36.0, rate_at_base=rate, exponent=2.0)
    for exponent in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="exponent"):
            what_if_rate(36.0, rate_at_base=0.3, exponent=exponent)


def test_every_what_if_line_says_so() -> None:
    labels = set()
    for scenario in WHAT_IF_EXPONENTS:
        for points, radius in ((5, 36.0), (6, 40.0)):
            line = what_if_line(scenario, points=points, radius_ft=radius, rate_at_base=0.312)
            assert line.label.startswith("what-if")
            assert scenario in line.label
            labels.add(line.label)
    assert len(labels) == 6


def test_what_if_line_averages_the_foot_beyond_the_line() -> None:
    p, base = 0.312, 33.5
    for points, r in ((5, 36.0), (6, 40.0)):
        # Integrals of p * (base / d)**m from r to r + 1.
        exact = {
            "optimistic": p * base * math.log((r + 1.0) / r),
            "central": p * base**2 * (1.0 / r - 1.0 / (r + 1.0)),
            "pessimistic": p * base**4 * (r**-3 - (r + 1.0) ** -3) / 3.0,
        }
        for scenario, rate in exact.items():
            line = what_if_line(scenario, points=points, radius_ft=r, rate_at_base=p)
            assert (line.points, line.radius_ft) == (points, r)
            assert line.exponent == WHAT_IF_EXPONENTS[scenario]
            assert line.make_rate == pytest.approx(rate, abs=5e-7)
            assert line.value == pytest.approx(points * rate, abs=3e-6)


def test_what_if_line_must_start_at_or_past_the_base() -> None:
    at_base = what_if_line("central", points=4, radius_ft=33.5, rate_at_base=0.312)
    assert 0.29 < at_base.make_rate < 0.312
    for radius in (33.0, 33.49, math.nan):
        with pytest.raises(ValueError, match="radius_ft"):
            what_if_line("central", points=4, radius_ft=radius, rate_at_base=0.312)


def test_unknown_scenario_is_an_error() -> None:
    with pytest.raises(ValueError, match="'hopeful'.*optimistic, central, pessimistic"):
        what_if_line("hopeful", points=5, radius_ft=36.0, rate_at_base=0.312)
