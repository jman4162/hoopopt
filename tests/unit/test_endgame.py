import dataclasses
import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

from hoopopt.simulation.endgame import (
    MARGIN_CAP,
    MAX_SECONDS,
    NO_MOVE,
    REBOUND_CLOCK,
    SHOT_CLOCK,
    FoulRule,
    Moves,
    Zone,
    base_zones,
    deep_zone,
    solve,
)
from hoopopt.simulation.rates import LateRates

MADE_UP = LateRates(
    p2=0.50, p3=0.345, p3_must=0.27, p2_end=0.36, p3_end=0.23,
    s2=0.14, ft=0.78, r2=0.27, r3=0.25, r_ft=0.12, h=0.008, k=3,
)  # fmt: skip
MARGINS = np.arange(-MARGIN_CAP, MARGIN_CAP + 1)


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


MOVES = Moves(*(_logit(rate) - _logit(0.3667) for rate in (0.345, 0.27, 0.23)))


def _deep(points: int, base_rate: float = 0.29) -> Zone:
    return deep_zone(points, base_rate, moves=MOVES, look=0.06, rates=MADE_UP)


A = base_zones(MADE_UP, a2=0.06, a3=0.06)
B = (*A, _deep(4))
D = (*B, _deep(5, 0.22), _deep(6, 0.16))


def _index(margin: int) -> int:
    return margin + MARGIN_CAP


def _brute_force(
    rates: LateRates, zones: Sequence[Zone], foul: FoulRule
) -> Callable[[int, int, int], float]:
    """The offense's win chance by recursion, straight from the amendment's numbered order."""
    known: dict[tuple[int, int, int], float] = {}

    def value(t: int, clock: int, margin: int) -> float:
        if t == 0 or abs(margin) > 20:
            return 0.5 if margin == 0 else float(margin > 0)
        state = (t, clock, margin)
        if state not in known:
            known[state] = second(t, clock, margin)
        return known[state]

    def other_ball(t: int, margin: int) -> float:
        return 1 - value(t, 24, -margin)

    def two_free_throws(t: int, margin: int) -> float:
        total = 0.0
        for first, last in itertools.product((0, 1), repeat=2):
            chance = (rates.ft if first else 1 - rates.ft) * (rates.ft if last else 1 - rates.ft)
            after = margin + first + last
            result = other_ball(t, after)
            if not last:
                result = rates.r_ft * value(t, 14, after) + (1 - rates.r_ft) * result
            total += chance * result
        return total

    def shot(zone: Zone, t: int, clock: int, margin: int) -> float:
        if t <= 3 or clock == 1:
            rate = zone.rate_end
        elif zone.points >= 3 and margin <= -3 and t <= 24:
            rate = zone.rate_must
        else:
            rate = zone.rate
        miss = zone.rebound * value(t - 1, 14, margin)
        miss += (1 - zone.rebound) * other_ball(t - 1, margin)
        no_foul = rate * other_ball(t - 1, margin + zone.points) + (1 - rate) * miss
        return zone.foul_share * two_free_throws(t - 1, margin) + (1 - zone.foul_share) * no_foul

    def second(t: int, clock: int, margin: int) -> float:
        last_second = t == 1 or clock == 1
        wait = other_ball(t - 1, margin) if clock == 1 else value(t - 1, clock - 1, margin)
        shots = [shot(zone, t, clock, margin) for zone in zones]
        looks = 0.0
        for seen in itertools.product((False, True), repeat=len(zones)):
            chance = 1.0
            for zone, has_look in zip(zones, seen, strict=True):
                look = 1.0 if last_second else zone.look
                chance *= look if has_look else 1 - look
            if chance > 0:
                looks += chance * max([wait, *itertools.compress(shots, seen)])
        defend = rates.h * other_ball(t - 1, margin) + (1 - rates.h) * looks
        may_foul = t > rates.k and (foul == "any" or (foul == "trailing" and margin > 0))
        return min(defend, two_free_throws(t - rates.k, margin)) if may_foul else defend

    return value


def _assert_matches_brute_force(
    rates: LateRates, zones: Sequence[Zone], foul: FoulRule, seconds: int
) -> None:
    expected = _brute_force(rates, zones, foul)
    win = solve(rates, zones, foul=foul).win
    for t in range(seconds + 1):
        for clock in range(1, 25):
            by_hand = [expected(t, clock, int(margin)) for margin in MARGINS]
            np.testing.assert_allclose(win[t, clock], by_hand, rtol=0, atol=1e-12)


@pytest.mark.parametrize("points, rate, win", [(4, 0.24, 0.12), (5, 0.18, 0.18), (6, 0.12, 0.12)])
def test_hand_computed_last_shot(points: int, rate: float, win: float) -> None:
    rates = dataclasses.replace(MADE_UP, h=0.0)
    deep = deep_zone(points, rate, moves=NO_MOVE, look=0.06, rates=rates)
    for zones in ((deep,), (*base_zones(rates, a2=0.06, a3=0.06), deep)):
        assert abs(solve(rates, zones, foul="none").win_chance(1, -4) - win) < 1e-12


def test_made_up_rates_match_the_second_solver() -> None:
    expected: dict[FoulRule, tuple[float, float, list[float]]] = {
        "trailing": (4.4, 9.0, [0.8, 5.6, 5.7, 4.6, 3.3, 2.0]),
        "any": (4.2, 7.8, [0.9, 5.3, 4.2, 3.6, 2.0, 0.8]),
    }
    deficits = -np.arange(1, 7)
    for foul, (today, with_four, gains) in expected.items():
        before = 100 * solve(MADE_UP, A, foul=foul).win_chance(24, deficits)
        after = 100 * solve(MADE_UP, B, foul=foul).win_chance(24, deficits)
        assert before[3] == pytest.approx(today, abs=0.05)
        assert after[3] == pytest.approx(with_four, abs=0.05)
        np.testing.assert_allclose(after - before, gains, rtol=0, atol=0.05)


def test_the_same_look_worth_three_adds_six_tenths() -> None:
    today = solve(MADE_UP, A).win_chance(24, -4)
    extra_three = solve(MADE_UP, (*A, _deep(3))).win_chance(24, -4)
    assert 100 * (extra_three - today) == pytest.approx(0.6, abs=0.05)


@pytest.mark.parametrize("foul", ["trailing", "any", "none"])
@pytest.mark.parametrize("zones", [A, D], ids=["A", "D"])
@pytest.mark.parametrize("k", [1, 3])
def test_small_case_by_brute_force(zones: tuple[Zone, ...], foul: FoulRule, k: int) -> None:
    _assert_matches_brute_force(dataclasses.replace(MADE_UP, k=k), zones, foul, seconds=5)


@pytest.mark.parametrize("foul", ["trailing", "any"])
def test_longer_case_by_brute_force(foul: FoulRule) -> None:
    # 30 s is past every boundary in the clock: 3 s, a rebound's 14 s, 24 s and the shot clock.
    _assert_matches_brute_force(MADE_UP, B, foul, seconds=30)


@pytest.mark.parametrize("seed", range(8))
def test_extreme_rates_by_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    p = [float(x) for x in rng.random(11)]
    rates = LateRates(*p, k=int(rng.integers(1, 5)))
    zones = [
        Zone(points, *(float(x) for x in rng.random(6)))
        if points > 2
        else base_zones(rates, a2=float(rng.random()), a3=0.5)[0]
        for points in (2, 3, 4, 6)
    ]
    foul: FoulRule = "any" if seed % 2 else "trailing"
    _assert_matches_brute_force(rates, zones, foul, seconds=8)


def test_foul_needs_more_than_k_seconds() -> None:
    for k in (1, 3, 7):
        rates = dataclasses.replace(MADE_UP, k=k)
        trailing = solve(rates, B).fouls
        anyone = solve(rates, B, foul="any").fouls
        for fouls in (trailing, anyone):
            assert not fouls[: k + 1].any()
            assert fouls[k + 1].any()
        assert not trailing[:, :, MARGINS <= 0].any()
        assert anyone[:, :, MARGINS < 0].any()
    assert not solve(MADE_UP, B, foul="none").fouls.any()


@pytest.mark.parametrize("ft, points", [(0.0, 0), (1.0, 2)])
def test_a_foul_costs_k_seconds_and_gives_two_free_throws(ft: float, points: int) -> None:
    # With both throws sure to miss or sure to fall, a foul has one outcome: the other ball.
    solution = solve(dataclasses.replace(MADE_UP, ft=ft, r_ft=0.0), A)
    states = np.argwhere(solution.fouls[:, :, : _index(19)])
    assert len(states) > 0
    for t, clock, m in states:
        margin = int(m) - MARGIN_CAP
        after = solution.win[t - MADE_UP.k, SHOT_CLOCK, _index(-(margin + points))]
        assert solution.win[t, clock, m] == 1 - after


def test_end_rates_apply_at_three_seconds_and_at_the_last_shot_clock_second() -> None:
    # The probe has three rates, and each reference zone has one of them in every group.
    def zone(points: int, regular: float, must: float, end: float) -> Zone:
        return Zone(points, 0.05, regular, must, end, 0.25, 0.0)

    for points in (3, 5):
        probe = zone(points, 0.2, 0.3, 0.4)
        references = [zone(points, rate, rate, rate) for rate in (0.2, 0.3, 0.4)]
        shots = solve(MADE_UP, (*A, probe, *references)).shot_value[:, :, 2:]
        for t in range(1, MAX_SECONDS + 1):
            for last in (0, 1):
                got, *by_rate = shots[t, last]
                end = t <= 3 or last == 1
                must = not end and t <= 24
                for margin, value in zip(MARGINS, got, strict=True):
                    group = 2 if end else 1 if must and margin <= -3 else 0
                    assert value == by_rate[group][_index(margin)]
        middle = shots[10, :, 1:, _index(-3)]
        assert np.all(np.diff(middle, axis=1) > 1e-4)  # the three rates do tell the groups apart


def test_base_zones_take_the_late_rates() -> None:
    two, three = base_zones(MADE_UP, a2=0.04, a3=0.08)
    assert two == Zone(2, 0.04, 0.50, 0.50, 0.36, rebound=0.27, foul_share=0.14)
    assert three == Zone(3, 0.08, 0.345, 0.27, 0.23, rebound=0.25, foul_share=0.0)


def test_deep_zone_follows_the_move_of_its_three_point_group() -> None:
    # At the benchmark's own rate the moves give back the three-point rates they came from.
    zone = deep_zone(4, 0.3667, moves=MOVES, look=0.03, rates=MADE_UP)
    assert (zone.rate, zone.rate_must, zone.rate_end) == pytest.approx((0.345, 0.27, 0.23))
    assert (zone.points, zone.look, zone.rebound, zone.foul_share) == (4, 0.03, 0.25, 0.0)
    unmoved = deep_zone(4, 0.29, moves=NO_MOVE, look=0.03, rates=MADE_UP)
    assert (unmoved.rate, unmoved.rate_must, unmoved.rate_end) == pytest.approx((0.29,) * 3)


def test_game_ends_at_zero_with_half_for_a_tie() -> None:
    end = solve(MADE_UP, A).win[0, 1:]
    assert np.all(end == np.where(MARGINS > 0, 1.0, np.where(MARGINS == 0, 0.5, 0.0)))


def test_margin_beyond_the_cap_is_decided() -> None:
    # Every two goes in, or is fouled and both free throws go in: 19 becomes 21, 18 becomes 20.
    # A trailing team that makes every six can still come back from 20 down.
    rates = dataclasses.replace(MADE_UP, ft=1.0, h=0.0)
    six = Zone(6, 0.5, 1.0, 1.0, 1.0, 0.0, 0.0)
    for foul_share in (0.0, 1.0):
        two = Zone(2, 0.5, 1.0, 1.0, 1.0, 0.0, foul_share)
        shots = solve(rates, (two, six)).shot_value[1:, :, 0]
        assert np.all(shots[:, :, _index(19) :] == 1.0)
        assert np.all(shots[60:, :, _index(18)] < 1.0)
    # An intentional foul at 19 up ends the game the same way, so the defense gains nothing by it.
    solution = solve(rates, (six,))
    assert not solution.fouls[:, :, _index(19) :].any()


def test_a_first_free_throw_past_the_cap_decides_the_game() -> None:
    # From 20 up, only two misses leave the game open, and the offense gets every rebound.
    rates = dataclasses.replace(MADE_UP, ft=0.5, r_ft=1.0)
    always_fouled = Zone(2, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0)
    solution = solve(rates, (always_fouled, Zone(6, 0.5, 1.0, 1.0, 1.0, 0.0, 0.0)))
    up_20 = solution.win[60:-1, REBOUND_CLOCK, _index(20)]
    assert np.all(up_20 < 0.999)
    got = solution.shot_value[61:, 0, 0, _index(20)]
    np.testing.assert_allclose(got, 0.75 + 0.25 * up_20, rtol=0, atol=1e-12)


def test_shot_clock_turnover_gives_the_other_team_the_ball() -> None:
    solution = solve(MADE_UP, B)
    win, wait = solution.win, solution.wait_value
    assert np.all(wait[1:, 1] == 1 - win[:-1, SHOT_CLOCK, ::-1])
    assert np.all(wait[1:, 2:] == win[:-1, 1:-1])


def test_every_zone_has_a_look_in_the_last_second() -> None:
    # With no looks before it, a team ahead or behind still shoots when a clock runs out.
    rates = dataclasses.replace(MADE_UP, h=0.0)
    solution = solve(rates, base_zones(rates, a2=0.0, a3=0.0), foul="none")
    best = np.maximum(solution.wait_value, solution.shot_value[:, 1].max(axis=1)[:, None])
    assert np.all(solution.win[1:, 1] == best[1:, 1])
    assert np.all(solution.win[1, 1:] == best[1, 1:])
    assert np.all(solution.win[2:, 2:] == solution.wait_value[2:, 2:])
    assert np.any(solution.win[1:, 1] > solution.wait_value[1:, 1])


@pytest.mark.parametrize("foul", ["trailing", "any"])
def test_equal_choices_mean_defending_and_waiting(foul: FoulRule) -> None:
    # Where the result is certain every choice is equal, and rounding must not break the tie.
    solution = solve(MADE_UP, D, foul=foul)
    won, lost = solution.win == 1, solution.win == 0
    assert won[5, SHOT_CLOCK, _index(20)] and won[1, SHOT_CLOCK, _index(1)]
    assert lost[5, SHOT_CLOCK, _index(-20)] and lost[1, SHOT_CLOCK, _index(-7)]
    assert not solution.fouls[won].any()
    # A lead can be made safe by a foul, which is a real choice and no tie.
    tied = (won | lost) & ~solution.fouls
    shoots = (solution.shot_value[:, :, :, None] > solution.wait_value[:, None, None]).any(axis=2)
    assert not (shoots[:, 1] & tied)[:, 1].any()
    assert not (shoots[:, 0] & tied)[:, 2:].any()


def test_no_line_added_changes_nothing() -> None:
    unused = deep_zone(4, 0.0, moves=MOVES, look=0.0, rates=MADE_UP)
    for foul in ("trailing", "any", "none"):
        before, after = (solve(MADE_UP, zones, foul=foul) for zones in (A, (*A, unused)))
        np.testing.assert_array_equal(after.win, before.win)
        np.testing.assert_array_equal(after.fouls, before.fouls)


def test_the_arrays_hold_the_choices_behind_the_win_chances() -> None:
    # A simulation can play from these arrays alone only if they give back every win chance.
    for foul in ("trailing", "any"):
        solution = solve(MADE_UP, D, foul=foul)
        looks = np.array([zone.look for zone in D])
        for t, clock, margin in itertools.product((1, 2, 9, 40), (1, 2, 14, 24), (-7, -3, 0, 4)):
            m = _index(margin)
            if solution.fouls[t, clock, m]:
                continue
            last = t == 1 or clock == 1
            wait = solution.wait_value[t, clock, m]
            shots = solution.shot_value[t, int(last), :, m]
            chance, total = 1.0, 0.0
            for zone in np.argsort(-shots):
                if shots[zone] > wait:
                    look = 1.0 if last else looks[zone]
                    total += chance * look * shots[zone]
                    chance *= 1 - look
            lost = 1 - solution.win[t - 1, SHOT_CLOCK, _index(-margin)]
            expected = MADE_UP.h * lost + (1 - MADE_UP.h) * (total + chance * wait)
            assert solution.win[t, clock, m] == pytest.approx(expected, abs=1e-12)


def test_array_shapes_and_states_that_do_not_occur() -> None:
    solution = solve(MADE_UP, B)
    assert (MAX_SECONDS, SHOT_CLOCK, REBOUND_CLOCK, MARGIN_CAP) == (120, 24, 14, 20)
    shape = (121, 25, 41)
    assert solution.win.shape == solution.fouls.shape == solution.wait_value.shape == shape
    assert solution.shot_value.shape == (121, 2, 3, 41)
    assert (solution.rates, solution.zones, solution.foul) == (MADE_UP, B, "trailing")
    assert np.all(np.isnan(solution.win[:, 0])) and np.all(np.isfinite(solution.win[:, 1:]))
    assert np.all(np.isnan(solution.wait_value[0])) and np.all(np.isnan(solution.shot_value[0]))
    assert np.all(np.isfinite(solution.wait_value[1:, 1:]))
    assert np.all(np.isfinite(solution.shot_value[1:]))


def test_win_chance_reads_the_table() -> None:
    solution = solve(MADE_UP, A)
    assert solution.win_chance(24, -4).shape == ()
    assert solution.win_chance(24, -4) == solution.win[24, 24, 16]
    assert solution.win_chance(24, -4, shot_clock=14) == solution.win[24, 14, 16]
    grid = solution.win_chance(np.array([[24], [60]]), np.array([-1, 0, 20]), [1, 14, 24])
    assert grid.shape == (2, 3)
    assert grid[1, 2] == solution.win[60, 24, 40]


@pytest.mark.parametrize(
    "arguments, name",
    [
        ((-1, 0), "seconds"),
        ((121, 0), "seconds"),
        ((1.5, 0), "seconds"),
        ((np.nan, 0), "seconds"),
        ((24, 21), "margin"),
        ((24, [-21, 0]), "margin"),
        ((24, 0.5), "margin"),
        ((24, 0, 0), "shot_clock"),
        ((24, 0, 25), "shot_clock"),
    ],
)
def test_win_chance_rejects_states_out_of_range(arguments: tuple[Any, ...], name: str) -> None:
    with pytest.raises(ValueError, match=name):
        solve(MADE_UP, A).win_chance(*arguments)


@pytest.mark.parametrize("name", [f.name for f in dataclasses.fields(LateRates) if f.name != "k"])
@pytest.mark.parametrize("bad", [-0.01, 1.01, math.nan])
def test_solve_rejects_a_rate_that_is_no_probability(name: str, bad: float) -> None:
    with pytest.raises(ValueError, match=rf"rates\.{name} "):
        solve(dataclasses.replace(MADE_UP, **{name: bad}), A)


@pytest.mark.parametrize("bad", [0, -1, 2.5, math.nan])
def test_solve_rejects_a_foul_time_below_one_second(bad: Any) -> None:
    with pytest.raises(ValueError, match=r"rates\.k "):
        solve(dataclasses.replace(MADE_UP, k=bad), A)


@pytest.mark.parametrize("name", ["look", "rate", "rate_must", "rate_end", "rebound", "foul_share"])
@pytest.mark.parametrize("bad", [-0.01, 1.01, math.nan])
def test_solve_rejects_a_zone_out_of_range(name: str, bad: float) -> None:
    with pytest.raises(ValueError, match=rf"zones\[1\]\.{name} "):
        solve(MADE_UP, (A[0], dataclasses.replace(A[1], **{name: bad})))


@pytest.mark.parametrize("bad", [0, -2, 2.5, math.nan])
def test_solve_rejects_zones_without_whole_points(bad: Any) -> None:
    with pytest.raises(ValueError, match=r"zones\[0\]\.points "):
        solve(MADE_UP, (dataclasses.replace(A[0], points=bad),))


def test_solve_rejects_no_zones_and_an_unknown_foul_rule() -> None:
    with pytest.raises(ValueError, match="zones"):
        solve(MADE_UP, ())
    unknown: Any = "leading"
    with pytest.raises(ValueError, match="foul"):
        solve(MADE_UP, A, foul=unknown)


def test_zone_builders_name_a_bad_input() -> None:
    with pytest.raises(ValueError, match="a2"):
        base_zones(MADE_UP, a2=1.5, a3=0.06)
    with pytest.raises(ValueError, match="a3"):
        base_zones(MADE_UP, a2=0.06, a3=-0.1)
    with pytest.raises(ValueError, match="look"):
        deep_zone(4, 0.29, moves=NO_MOVE, look=1.5, rates=MADE_UP)
    with pytest.raises(ValueError, match="base_rate"):
        deep_zone(4, 1.29, moves=NO_MOVE, look=0.06, rates=MADE_UP)
    with pytest.raises(ValueError, match=r"moves\.p3_must"):
        deep_zone(4, 0.29, moves=Moves(0.0, math.inf, 0.0), look=0.06, rates=MADE_UP)
