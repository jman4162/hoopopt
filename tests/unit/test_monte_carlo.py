import dataclasses
import functools
import math
from collections import Counter
from collections.abc import Collection
from typing import Any

import numpy as np
import pytest

from hoopopt.simulation.endgame import (
    MARGIN_CAP,
    MAX_SECONDS,
    SHOT_CLOCK,
    FoulRule,
    Moves,
    Solution,
    Zone,
    base_zones,
    deep_zone,
    solve,
)
from hoopopt.simulation.monte_carlo import SimulatedGames, simulate_games
from hoopopt.simulation.rates import LateRates

SEED = 20261218
MADE_UP = LateRates(
    p2=0.50, p3=0.345, p3_must=0.27, p2_end=0.36, p3_end=0.23,
    s2=0.14, ft=0.78, r2=0.27, r3=0.25, r_ft=0.12, h=0.008, k=3,
)  # fmt: skip
NOTHING = LateRates(
    p2=0.0, p3=0.0, p3_must=0.0, p2_end=0.0, p3_end=0.0,
    s2=0.0, ft=0.0, r2=0.0, r3=0.0, r_ft=0.0, h=0.0, k=1,
)  # fmt: skip
MOVES = Moves(p3=-0.1, p3_must=-0.4, p3_end=-0.6)


def _rule_sets(rates: LateRates) -> dict[str, tuple[Zone, ...]]:
    four, five, six = (
        deep_zone(points, rate, moves=MOVES, look=0.06, rates=rates)
        for points, rate in ((4, 0.29), (5, 0.22), (6, 0.16))
    )
    today = base_zones(rates, a2=0.06, a3=0.06)
    return {"A": today, "B": (*today, four), "D": (*today, four, five, six)}


@functools.cache
def _solved(rule_set: str, foul: FoulRule) -> Solution:
    return solve(MADE_UP, _rule_sets(MADE_UP)[rule_set], foul=foul)


def _zone(points: int = 2, **changes: float) -> Zone:
    """A look every second and a sure make, with no shooting fouls, unless told otherwise."""
    zone = Zone(
        points, look=1.0, rate=1.0, rate_must=1.0, rate_end=1.0, rebound=0.0, foul_share=0.0
    )
    return dataclasses.replace(zone, **changes)


State = tuple[int, int, int]  # seconds left, shot clock, margin of the team with the ball


def _script(
    *zones: Zone,
    shoot: Collection[State] = (),
    foul: Collection[State] = (),
    always_shoot: bool = False,
    **rates: Any,
) -> Solution:
    """A policy written by hand. It waits, and does not foul, in every state that is not listed.

    The states belong to whichever team has the ball. Earlier zones have higher shot values. The
    win chances are NaN, since the simulation may not read them.
    """
    states = (MAX_SECONDS + 1, SHOT_CLOCK + 1, 2 * MARGIN_CAP + 1)
    fouls = np.zeros(states, dtype=np.bool_)
    wait_value = np.full(states, 0.0 if always_shoot else 1.0)
    for seconds, clock, margin in foul:
        fouls[seconds, clock, margin + MARGIN_CAP] = True
    for seconds, clock, margin in shoot:
        wait_value[seconds, clock, margin + MARGIN_CAP] = 0.0
    shot_value = np.empty((MAX_SECONDS + 1, 2, len(zones), 2 * MARGIN_CAP + 1))
    shot_value[:] = 0.5 - 0.01 * np.arange(len(zones))[:, np.newaxis]
    return Solution(
        rates=dataclasses.replace(NOTHING, **rates),
        zones=zones,
        foul="any",
        win=np.full(states, np.nan),
        fouls=fouls,
        shot_value=shot_value,
        wait_value=wait_value,
    )


def _play(solution: Solution, seconds: int, margin: int, n_games: int = 50) -> SimulatedGames:
    return simulate_games(solution, seconds=seconds, margin=margin, n_games=n_games, seed=SEED)


def _assert_close(share: float, exact: float, n_games: int) -> None:
    """Within four standard errors of the exact value."""
    assert abs(share - exact) < 4 * math.sqrt(exact * (1 - exact) / n_games)


# The solver against the simulation


@pytest.mark.parametrize("state", [(24, -4), (24, 2), (60, -6), (120, 0)])
@pytest.mark.parametrize("foul", ["trailing", "any"])
@pytest.mark.parametrize("rule_set", ["A", "B", "D"])
def test_simulation_agrees_with_the_solver(
    rule_set: str, foul: FoulRule, state: tuple[int, int]
) -> None:
    solution = _solved(rule_set, foul)
    games = _play(solution, *state, n_games=100_000)
    gap = abs(games.win_chance - float(solution.win_chance(*state)))
    assert gap < 0.005
    assert gap < 4 * games.standard_error  # sharper where the win chance is near 0 or 1


def test_simulation_catches_a_wrong_value() -> None:
    solution = _solved("B", "trailing")
    rates = dataclasses.replace(MADE_UP, r3=0.60)
    other = dataclasses.replace(solution, rates=rates, zones=_rule_sets(rates)["B"])
    games = _play(other, 60, -6, n_games=100_000)
    assert abs(games.win_chance - float(solution.win_chance(60, -6))) > 0.01


# What comes back


def test_shares_sum_to_one() -> None:
    for rule_set, deep in (("A", []), ("B", ["4"]), ("D", ["4", "5", "6"])):
        shares = _play(_solved(rule_set, "any"), 60, 1, n_games=5_000).first_possession
        assert list(shares) == ["2", "3", *deep, "foul", "turnover", "none"]
        assert sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
        assert all(share >= 0 for share in shares.values())


def test_same_seed_same_result() -> None:
    def play(seed: int) -> SimulatedGames:
        return simulate_games(
            _solved("B", "trailing"), seconds=60, margin=-3, n_games=2_000, seed=seed
        )

    assert play(1) == play(1)
    assert play(1) != play(2)


def test_tie_is_worth_half() -> None:
    solution = solve(NOTHING, base_zones(NOTHING, a2=0.0, a3=0.0))
    games = _play(solution, 1, 0, n_games=100)
    assert (games.win_chance, games.standard_error, games.n_games) == (0.5, 0.0, 100)


def test_nothing_is_left_to_play_at_zero_seconds() -> None:
    for margin, win in ((-1, 0.0), (0, 0.5), (1, 1.0)):
        games = _play(_script(_zone(), always_shoot=True), 0, margin)
        assert games.win_chance == win
        assert games.first_possession["none"] == 1.0


def test_standard_error_is_that_of_the_mean_outcome() -> None:
    games = _play(_script(_zone(rate_end=0.3), always_shoot=True), 1, -1, n_games=500)
    win = games.win_chance
    assert 0 < win < 1
    assert games.standard_error == pytest.approx(math.sqrt(win * (1 - win) / 499))


def test_the_solvers_win_chances_are_not_read() -> None:
    solution = _solved("B", "any")
    blind = dataclasses.replace(solution, win=np.full_like(solution.win, np.nan))
    assert _play(blind, 30, -2, n_games=2_000) == _play(solution, 30, -2, n_games=2_000)


# The rules of a second, one at a time. Every chance is 0 or 1, so the results are exact.


def test_a_shot_takes_a_second_and_a_make_gives_the_other_team_a_new_shot_clock() -> None:
    answered = _script(_zone(), shoot=[(9, 24, 0), (8, 24, -2)])
    assert _play(answered, 9, 0).win_chance == 0.5
    unanswered = _script(_zone(), shoot=[(9, 24, 0)])
    assert _play(unanswered, 9, 0).win_chance == 1.0


def test_an_offensive_rebound_sets_the_shot_clock_to_14() -> None:
    # Miss at 16 s, then 13 waits: the last second of the new shot clock comes with 2 s left.
    zone = _zone(rate=0.0, rebound=1.0)
    games = _play(_script(zone, shoot=[(16, 24, -1), (2, 1, -1)]), 16, -1)
    assert games.win_chance == 1.0
    assert games.first_possession["2"] == 1.0


def test_a_defensive_rebound_gives_the_other_team_the_ball() -> None:
    # The shot at 4 s misses. The other team's, at 3 s with the end rate, goes in.
    zone = _zone(rate=0.0, rate_end=1.0)
    games = _play(_script(zone, shoot=[(4, 24, 1), (3, 24, -1)]), 4, 1)
    assert games.win_chance == 0.0


def test_a_foul_takes_k_seconds_and_gives_two_free_throws() -> None:
    # Ahead by 1, fouled at 10 s, both made: the other team has the ball at 6 s, 3 behind.
    solution = _script(_zone(4), foul=[(10, 24, 1)], shoot=[(6, 24, -3)], ft=1.0, k=4)
    games = _play(solution, 10, 1)
    assert games.win_chance == 0.0
    assert games.first_possession["foul"] == 1.0


def test_a_missed_last_free_throw_rebounds_at_its_own_rate() -> None:
    fouled = {"foul": [(10, 24, -1)], "shoot": [(6, 14, -1)], "k": 4}
    for zone_rebound in (0.0, 1.0):
        zone = _zone(rebound=zone_rebound)
        assert _play(_script(zone, r_ft=1.0, **fouled), 10, -1).win_chance == 1.0
        assert _play(_script(zone, r_ft=0.0, **fouled), 10, -1).win_chance == 0.0


def test_a_foul_needs_more_than_k_seconds_and_a_defense_the_rule_allows() -> None:
    # The policy asks for a foul in every state. The offense waits and would make both.
    everywhere = _script(_zone(), ft=1.0, k=4)
    everywhere = dataclasses.replace(everywhere, fouls=np.ones_like(everywhere.fouls))
    for rule, seconds, margin, share in (
        ("any", 4, 1, 0.0),
        ("any", 5, 1, 1.0),
        ("any", 5, -1, 1.0),
        ("trailing", 4, 1, 0.0),
        ("trailing", 5, 1, 1.0),
        ("trailing", 5, 0, 0.0),
        ("trailing", 5, -1, 0.0),
        ("none", 5, 1, 0.0),
    ):
        solution = dataclasses.replace(everywhere, foul=rule)  # type: ignore[arg-type]
        assert _play(solution, seconds, margin).first_possession["foul"] == share


def test_a_shooting_foul_takes_a_second_and_gives_two_free_throws() -> None:
    zone = _zone(foul_share=1.0)  # the make that would follow does not count
    made = _play(_script(zone, shoot=[(9, 24, -1)], foul=[(8, 24, -1)], ft=1.0, k=7), 9, -1)
    # Ahead by 1 after two makes; the other team, fouled at 8 s, makes two and wins by 1.
    assert made.win_chance == 0.0
    assert made.first_possession["2"] == 1.0
    # Both missed: the offense rebounds at the free-throw rate, with 14 s on the shot clock.
    kept = _play(_script(zone, shoot=[(9, 24, -1)], foul=[(8, 14, -1)], r_ft=1.0), 9, -1)
    assert kept.first_possession["foul"] == 1.0


def test_a_turnover_comes_before_any_look() -> None:
    games = _play(_script(_zone(), always_shoot=True, h=1.0), 5, 0)
    assert games.win_chance == 0.5
    assert games.first_possession["turnover"] == 1.0


def test_a_foul_comes_before_a_turnover() -> None:
    games = _play(_script(_zone(), foul=[(5, 24, 0)], ft=1.0, h=1.0), 5, 0)
    assert games.win_chance == 1.0
    assert games.first_possession["foul"] == 1.0


def test_every_zone_has_a_look_in_the_last_second_of_either_clock() -> None:
    zone = _zone(look=0.0)
    assert _play(_script(zone, shoot=[(1, 24, -1)]), 1, -1).win_chance == 1.0
    assert _play(_script(zone, shoot=[(7, 1, -1)]), 30, -1).win_chance == 1.0
    assert _play(_script(zone, shoot=[(8, 2, -1)]), 30, -1).win_chance == 0.0
    assert _play(_script(zone, shoot=[(2, 24, -1)]), 2, -1).win_chance == 0.0


def test_a_shot_clock_violation_gives_the_other_team_the_ball() -> None:
    games = _play(_script(_zone(), shoot=[(6, 24, 0)]), 30, 0)
    assert games.win_chance == 0.0
    assert games.first_possession["turnover"] == 1.0


@pytest.mark.parametrize(
    ("seconds", "margin", "group"),
    [
        (25, -3, "rate"),
        (24, -3, "rate_must"),
        (24, -2, "rate"),
        (4, -3, "rate_must"),
        (4, -2, "rate"),
        (3, -3, "rate_end"),
        (3, -2, "rate_end"),
        (1, 0, "rate_end"),
    ],
)
def test_rate_groups(seconds: int, margin: int, group: str) -> None:
    for name in ("rate", "rate_must", "rate_end"):
        zone = _zone(6, **{"rate": 0.0, "rate_must": 0.0, "rate_end": 0.0, name: 1.0})
        games = _play(_script(zone, shoot=[(seconds, 24, margin)]), seconds, margin)
        assert games.win_chance == (1.0 if name == group else 0.5 if margin == 0 else 0.0)


def test_a_team_ahead_by_three_shoots_at_the_regular_rate() -> None:
    # After a miss the other team, 3 behind, wins with a sure four in the last second.
    for name, win in (("rate", 1.0), ("rate_must", 0.0), ("rate_end", 0.0)):
        tested = _zone(6, **{"rate": 0.0, "rate_must": 0.0, "rate_end": 0.0, name: 1.0})
        solution = _script(_zone(4, look=0.0), tested, shoot=[(24, 24, 3), (1, 2, -3)])
        assert _play(solution, 24, 3).win_chance == win


def test_the_last_second_of_the_shot_clock_uses_the_end_rate() -> None:
    for margin in (-3, -1):
        for name, win in (("rate", 0.0), ("rate_must", 0.0), ("rate_end", 1.0)):
            zone = _zone(6, **{"rate": 0.0, "rate_must": 0.0, "rate_end": 0.0, name: 1.0})
            assert _play(_script(zone, shoot=[(7, 1, margin)]), 30, margin).win_chance == win


@pytest.mark.parametrize(("points", "win"), [(20, 0.5), (21, 1.0)])
def test_a_margin_beyond_20_ends_the_game(points: int, win: float) -> None:
    # Both teams make every shot, so the second one draws level unless the game is decided.
    assert _play(_script(_zone(points), always_shoot=True), 2, 0).win_chance == win


def test_the_offense_takes_the_best_look_and_waits_when_equal() -> None:
    both = _script(_zone(2), _zone(3), always_shoot=True)
    assert _play(both, 10, 0).first_possession["2"] == 1.0
    better_three = dataclasses.replace(both, shot_value=both.shot_value[:, :, ::-1])
    assert _play(better_three, 10, 0).first_possession["3"] == 1.0
    equal = dataclasses.replace(both, wait_value=np.full_like(both.wait_value, 0.5))
    assert _play(equal, 10, 0).first_possession["none"] == 1.0


def test_the_last_event_names_the_first_possession() -> None:
    # Fouled at 10 s with both missed, the offense keeps the ball and then waits or shoots.
    fouled = {"foul": [(10, 24, 0)], "r_ft": 1.0, "k": 4}
    waits = _play(_script(_zone(), **fouled), 10, 0)
    assert waits.first_possession["foul"] == 1.0
    shoots = _play(_script(_zone(), shoot=[(6, 14, 0)], **fouled), 10, 0)
    assert shoots.first_possession["2"] == 1.0
    # A later possession does not count, and waiting until the end is none of them.
    later = _play(_script(_zone(), _zone(3), shoot=[(6, 24, 0)]), 30, 0)
    assert later.first_possession["turnover"] == 1.0
    assert _play(_script(_zone()), 10, 0).first_possession["none"] == 1.0
    assert _play(_script(_zone()), 24, 0).first_possession["none"] == 1.0


def test_a_miss_an_offensive_rebound_and_then_a_violation_is_a_turnover() -> None:
    # The two misses at 30 s, the offense rebounds, and nobody shoots in the 14 s that follow.
    zone = _zone(rate=0.0, rebound=1.0)
    games = _play(_script(zone, shoot=[(30, 24, 0)]), 30, 0)
    assert games.first_possession == {"2": 0.0, "foul": 0.0, "turnover": 1.0, "none": 0.0}
    # If the game ends before the new shot clock does, the two is the last event.
    ends = _play(_script(zone, shoot=[(14, 24, 0)]), 14, 0)
    assert ends.first_possession["2"] == 1.0


def test_a_deep_look_worth_three_has_its_own_share() -> None:
    zones = (_zone(2, look=0.0), _zone(3, look=0.0), _zone(3))
    shares = _play(_script(*zones, always_shoot=True), 10, 0).first_possession
    assert list(shares) == ["2", "3", "3 (deep)", "foul", "turnover", "none"]
    assert shares["3 (deep)"] == 1.0


# Chances between 0 and 1, with the exact value worked out by hand


def test_a_turnover_takes_a_second() -> None:
    # Ahead by 1 with 2 s left; every shot is taken and made. The offense shoots half the time and
    # wins. Otherwise the other team has 1 s, and loses the ball half the time.
    games = _play(_script(_zone(), always_shoot=True, h=0.5), 2, 1, n_games=40_000)
    _assert_close(games.win_chance, 0.75, 40_000)


def test_looks_appear_independently() -> None:
    # A three is taken when seen (0.5), else a two (0.5 x 0.3), in each of 4 s; a three at the end.
    zones = (_zone(3, look=0.5), _zone(2, look=0.3))
    games = _play(_script(*zones, always_shoot=True), 5, 0, n_games=40_000)
    _assert_close(games.first_possession["2"], 0.15 * (1 - 0.35**4) / (1 - 0.35), 40_000)


def test_each_free_throw_is_its_own_draw() -> None:
    # Tied, fouled, no rebounds and no shots: the offense wins with one make and ties with none.
    games = _play(_script(_zone(), foul=[(10, 24, 0)], ft=0.7, k=4), 10, 0, n_games=40_000)
    _assert_close(2 * (1 - games.win_chance), 0.3 * 0.3, 40_000)


def _exact_shares(solution: Solution, seconds: int, margin: int) -> dict[str, float]:
    """Share of first possessions by their last event, summed over every way they can go.

    The choices come from the policy and the chances from the rates and zones, second by second in
    the amendment's order. Nothing is drawn at random.
    """
    rates, zones = solution.rates, solution.zones

    def ends(kind: str) -> Counter[str]:
        return Counter({kind: 1.0})

    def mix(*parts: tuple[float, Counter[str]]) -> Counter[str]:
        total: Counter[str] = Counter()
        for chance, shares in parts:
            for kind, share in shares.items():
                total[kind] += chance * share
        return total

    @functools.cache
    def free_throws(t: int, m: int, kind: str) -> Counter[str]:
        """Two free throws by the offense with ``t`` seconds left after them."""
        kept = mix((rates.ft, play(t, 14, m + 1, kind)), (1 - rates.ft, play(t, 14, m, kind)))
        lost = rates.ft + (1 - rates.ft) * (1 - rates.r_ft)
        return mix((lost, ends(kind)), (1 - lost, kept))

    @functools.cache
    def shot(t: int, clock: int, m: int, place: int) -> Counter[str]:
        zone, kind = zones[place], str(zones[place].points)
        if t <= 3 or clock == 1:
            rate = zone.rate_end
        else:
            rate = zone.rate_must if t <= 24 and m <= -3 else zone.rate
        kept = (1 - zone.foul_share) * (1 - rate) * zone.rebound
        return mix(
            (zone.foul_share, free_throws(t - 1, m, kind)),
            (kept, play(t - 1, 14, m, kind)),
            (1 - zone.foul_share - kept, ends(kind)),
        )

    @functools.cache
    def play(t: int, clock: int, m: int, last: str) -> Counter[str]:
        """Shares from a state of the possession whose last event so far is ``last``."""
        if t == 0 or abs(m) > MARGIN_CAP:
            return ends(last)
        at = m + MARGIN_CAP
        if solution.fouls[t, clock, at]:
            return free_throws(t - rates.k, m, "foul")
        if clock == 1 and t > 1:
            waited = ends("turnover")
        else:
            waited = play(t - 1, clock - 1, m, last) if t > 1 else ends(last)
        worth = solution.shot_value[t, int(clock == 1), :, at]
        parts, unseen = [(rates.h, ends("turnover"))], 1 - rates.h
        for place in sorted(range(len(zones)), key=lambda z: -worth[z]):  # the best look first
            if worth[place] > solution.wait_value[t, clock, at]:
                look = 1.0 if clock == 1 or t == 1 else zones[place].look
                parts.append((unseen * look, shot(t, clock, m, place)))
                unseen *= 1 - look
        return mix(*parts, (unseen, waited))

    return dict(play(seconds, SHOT_CLOCK, margin, "none"))


@pytest.mark.parametrize(
    ("rule_set", "foul", "state"),
    [("B", "trailing", (24, -4)), ("D", "any", (40, 2))],
)
def test_the_shares_equal_exact_values(
    rule_set: str, foul: FoulRule, state: tuple[int, int]
) -> None:
    solution, n_games = _solved(rule_set, foul), 100_000
    exact = _exact_shares(solution, *state)
    assert sum(exact.values()) == pytest.approx(1.0, abs=1e-12)
    shares = _play(solution, *state, n_games=n_games).first_possession
    assert set(exact) <= set(shares)
    for kind, share in shares.items():
        if exact.get(kind, 0.0) == 0.0:
            assert share == 0.0, kind
        else:
            _assert_close(share, exact[kind], n_games)
    # The states reach shots, turnovers and fouls on purpose, so each of these is tested.
    common = {kind for kind, share in exact.items() if share > 0.02}
    assert common >= ({"2", "4", "turnover"} if rule_set == "B" else {"foul", "turnover"})


@pytest.mark.parametrize(
    ("change", "name"),
    [
        ({"seconds": -1}, "seconds"),
        ({"seconds": 121}, "seconds"),
        ({"seconds": 2.5}, "seconds"),
        ({"margin": 21}, "margin"),
        ({"margin": -21}, "margin"),
        ({"margin": math.nan}, "margin"),
        ({"n_games": 1}, "n_games"),
        ({"n_games": 10.5}, "n_games"),
    ],
)
def test_bad_inputs_are_named(change: dict[str, Any], name: str) -> None:
    arguments: dict[str, Any] = {"seconds": 10, "margin": 0, "n_games": 10, "seed": 1} | change
    with pytest.raises(ValueError, match=name):
        simulate_games(_script(_zone()), **arguments)
