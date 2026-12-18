import dataclasses

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from hoopopt.simulation.endgame import NO_MOVE, FoulRule, Zone, base_zones, deep_zone, solve
from hoopopt.simulation.rates import LateRates

SECONDS = slice(0, 31)  # the checks read at most 30 s
CLOCKS = slice(1, None)  # a shot clock of 0 is no state
ROUNDING = 1e-12

chances = st.floats(0.0, 1.0)
late_rates = st.builds(
    LateRates,
    **{f.name: chances for f in dataclasses.fields(LateRates) if f.name != "k"},
    k=st.integers(1, 12),
)
foul_rules: st.SearchStrategy[FoulRule] = st.sampled_from(["trailing", "any", "none"])
deep_zones = st.builds(
    Zone,
    points=st.integers(3, 6),
    look=chances,
    rate=chances,
    rate_must=chances,
    rate_end=chances,
    rebound=chances,
    foul_share=st.just(0.0),
)


def _one_three_point_rate(rates: LateRates) -> LateRates:
    return dataclasses.replace(rates, p3_must=rates.p3, p3_end=rates.p3)


@settings(deadline=None)
@given(rates=late_rates, a2=chances, a3=chances, deep=deep_zones, foul=foul_rules)
def test_win_chances_are_probabilities(
    rates: LateRates, a2: float, a3: float, deep: Zone, foul: FoulRule
) -> None:
    win = solve(rates, (*base_zones(rates, a2=a2, a3=a3), deep), foul=foul).win[SECONDS, CLOCKS]
    assert np.all((win >= 0) & (win <= 1))


@settings(deadline=None)
@given(rates=late_rates, a2=chances, a3=chances)
def test_a_larger_margin_never_hurts_without_fouls_and_rate_groups(
    rates: LateRates, a2: float, a3: float
) -> None:
    rates = _one_three_point_rate(rates)
    win = solve(rates, base_zones(rates, a2=a2, a3=a3), foul="none").win[SECONDS, CLOCKS]
    assert np.all(np.diff(win, axis=-1) >= -ROUNDING)


@settings(deadline=None)
@given(rates=late_rates, a2=chances, a3=chances, foul=foul_rules, points=st.integers(4, 6))
def test_no_line_added_changes_nothing(
    rates: LateRates, a2: float, a3: float, foul: FoulRule, points: int
) -> None:
    zones = base_zones(rates, a2=a2, a3=a3)
    # With any rebound rate, a shot that never falls is a pass to the rebounder when the shot
    # clock runs out, and at some of these rates (r3 near 1) that is the offense's best choice.
    unused = deep_zone(points, 0.0, moves=NO_MOVE, look=0.0, rates=rates)
    unused = dataclasses.replace(unused, rebound=0.0)
    before = solve(rates, zones, foul=foul)
    after = solve(rates, (*zones, unused), foul=foul)
    np.testing.assert_array_equal(after.win[SECONDS], before.win[SECONDS])
    np.testing.assert_array_equal(after.fouls[SECONDS], before.fouls[SECONDS])


@settings(deadline=None)
@given(rates=late_rates, a2=chances, a3=chances, deep=deep_zones)
def test_another_zone_never_hurts_in_the_last_second(
    rates: LateRates, a2: float, a3: float, deep: Zone
) -> None:
    zones = base_zones(rates, a2=a2, a3=a3)
    before = solve(rates, zones, foul="none").win[1, CLOCKS]
    after = solve(rates, (*zones, deep), foul="none").win[1, CLOCKS]
    assert np.all(after >= before - ROUNDING)
