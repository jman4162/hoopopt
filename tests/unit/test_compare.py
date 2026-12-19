import itertools
import math
from typing import Any

import numpy as np
import pytest

from hoopopt.simulation import compare
from hoopopt.simulation.compare import (
    LOOK_GRID,
    PREDICTION_FLOOR,
    TIME_BINS_S,
    cell_share_prediction,
    cell_test,
    possession_log_loss,
    tune_looks,
)
from hoopopt.simulation.endgame import base_zones, solve
from hoopopt.simulation.rates import ClosePossessions, LateRates

MADE_UP = LateRates(
    p2=0.50, p3=0.345, p3_must=0.27, p2_end=0.36, p3_end=0.23,
    s2=0.14, ft=0.78, r2=0.27, r3=0.25, r_ft=0.12, h=0.008, k=3,
)  # fmt: skip


def _possessions(rows: list[tuple[int, int, bool]], games: list[int] | None = None):
    """Close possessions from (start second, margin, won) rows; each its own game by default."""
    start, margin, won = (np.array(x) for x in zip(*rows, strict=True))
    game = np.arange(len(rows)) if games is None else np.array(games)
    return ClosePossessions(
        start_s=start.astype(np.int64),
        margin=margin.astype(np.int64),
        won=won.astype(np.bool_),
        game=game.astype(np.int64),
        season=np.full(len(rows), "2020-21"),
    )


def _cell(n: int, wins: int, start: int, margin: int) -> list[tuple[int, int, bool]]:
    return [(start, margin, i < wins) for i in range(n)]


def _cells(*cells: list[tuple[int, int, bool]]) -> ClosePossessions:
    return _possessions([row for cell in cells for row in cell])


# ---- log loss


def test_log_loss_survives_a_certain_upset():
    assert possession_log_loss([0.0], [True]) == pytest.approx(-math.log(PREDICTION_FLOOR))
    assert possession_log_loss([1.0], [False]) == pytest.approx(-math.log(PREDICTION_FLOOR))


def test_log_loss_holds_predictions_at_the_floor_on_each_side():
    low = possession_log_loss([0.0005, 0.0005], [True, False])
    assert low == pytest.approx((-math.log(0.001) - math.log(0.999)) / 2)
    high = possession_log_loss([0.9995, 0.9995], [False, True])
    assert high == pytest.approx((-math.log(0.001) - math.log(0.999)) / 2)
    assert possession_log_loss([0.3], [True]) == pytest.approx(-math.log(0.3))


def test_log_loss_is_a_weighted_mean_over_possessions():
    got = possession_log_loss([0.5, 0.9], [True, True], [1, 3])
    assert got == pytest.approx((-math.log(0.5) - 3 * math.log(0.9)) / 4)
    assert possession_log_loss([0.5, 0.9], [True, True]) == pytest.approx(
        (-math.log(0.5) - math.log(0.9)) / 2
    )


@pytest.mark.parametrize(
    ("args", "name"),
    [
        (([0.5], [1, 0]), "equal length"),
        (([float("nan")], [1]), "predicted"),
        (([1.1], [1]), "predicted"),
        (([-0.1], [1]), "predicted"),
        (([0.5], [2]), "won"),
        (([0.5], [1], [-1]), "weight"),
        (([0.5], [1], [float("inf")]), "weight"),
        (([0.5], [1], [0]), "total above zero"),
    ],
)
def test_log_loss_rejects_bad_input(args: tuple[Any, ...], name: str):
    with pytest.raises(ValueError, match=name):
        possession_log_loss(*args)


# ---- tuning


class _Stub:
    """Stands in for a Solution: a constant win chance chosen by the pair of looks."""

    def __init__(self, zones, chance):
        self.p = chance(zones[0].look, zones[1].look)

    def win_chance(self, seconds, margin, shot_clock=24):
        return np.full(np.shape(seconds), self.p)


def _stub_solver(monkeypatch, chance):
    monkeypatch.setattr(
        compare, "solve", lambda rates, zones, foul="trailing": _Stub(zones, chance)
    )


def test_ties_go_to_the_smaller_a3_then_a2():
    poss = _possessions([(1, 8, True), (1, -8, False)])
    tuning = tune_looks(MADE_UP, poss)
    assert (tuning.a2, tuning.a3) == (0.02, 0.02)
    assert len(tuning.log_loss) == 25


def test_tie_order_with_partial_ties(monkeypatch):
    best = {(0.06, 0.04), (0.12, 0.04), (0.02, 0.08)}
    _stub_solver(monkeypatch, lambda a2, a3: 0.9 if (a2, a3) in best else 0.5)
    tuning = tune_looks(MADE_UP, _possessions([(10, 0, True)]))
    assert (tuning.a2, tuning.a3) == (0.06, 0.04)


def test_tuning_keys_are_a2_then_a3(monkeypatch):
    _stub_solver(monkeypatch, lambda a2, a3: 0.9 if (a2, a3) == (0.12, 0.02) else 0.5)
    tuning = tune_looks(MADE_UP, _possessions([(10, 0, True)]))
    assert (tuning.a2, tuning.a3) == (0.12, 0.02)
    assert set(tuning.log_loss) == set(itertools.product(LOOK_GRID, LOOK_GRID))
    assert tuning.log_loss[(0.12, 0.02)] == pytest.approx(-math.log(0.9))
    assert tuning.log_loss[(0.02, 0.12)] == pytest.approx(-math.log(0.5))


def test_tuning_weights_each_possession_by_its_game(monkeypatch):
    chance = {(0.02, 0.02): 0.8}
    _stub_solver(monkeypatch, lambda a2, a3: chance.get((a2, a3), 0.2))
    poss = _possessions([(10, 0, True), (10, 0, False)])
    heavy_win = tune_looks(MADE_UP, poss, game_weight=[3, 1])
    assert (heavy_win.a2, heavy_win.a3) == (0.02, 0.02)
    heavy_loss = tune_looks(MADE_UP, poss, game_weight=[1, 3])
    assert (heavy_loss.a2, heavy_loss.a3) == (0.04, 0.02)  # first pair that predicts 0.2
    assert heavy_loss.log_loss[(0.02, 0.02)] == pytest.approx(
        (-math.log(0.8) - 3 * math.log(0.2)) / 4
    )
    # a game with two possessions counts twice
    two = _possessions([(10, 0, True), (10, 0, True), (10, 0, False)], games=[0, 0, 1])
    got = tune_looks(MADE_UP, two, game_weight=[1, 4]).log_loss[(0.02, 0.02)]
    assert got == pytest.approx((2 * -math.log(0.8) + 4 * -math.log(0.2)) / 6)


def test_tuning_rejects_bad_weights():
    poss = _possessions([(10, 0, True), (10, 0, False)])
    for bad, message in (
        ([1.0], r"^possessions\.game must hold positions in game_weight"),
        ([1.0, -1.0], "^game_weight must be finite and not negative"),
        ([1.0, float("nan")], "^game_weight must be finite and not negative"),
        ([[1.0, 1.0]], "^game_weight must be a 1-D array"),
        ([0.0, 0.0], "^weight must have a total above zero"),
    ):
        with pytest.raises(ValueError, match=message):
            tune_looks(MADE_UP, poss, game_weight=bad)


def test_tuning_finds_the_truth_from_exact_chances():
    truth = solve(MADE_UP, base_zones(MADE_UP, a2=0.06, a3=0.08))
    rows, weights = [], []
    for start in range(1, 121):
        for margin in range(-8, 9):
            p = float(truth.win_chance(start, margin))
            rows += [(start, margin, True), (start, margin, False)]
            weights += [p, 1 - p]
    tuning = tune_looks(MADE_UP, _possessions(rows), game_weight=weights)
    assert (tuning.a2, tuning.a3) == (0.06, 0.08)
    assert tuning.log_loss[(0.06, 0.08)] == min(tuning.log_loss.values())


def test_tuning_with_another_foul_rule_uses_it(monkeypatch):
    seen = []

    def solver(rates, zones, foul="trailing"):
        seen.append(foul)
        return _Stub(zones, lambda a2, a3: 0.5)

    monkeypatch.setattr(compare, "solve", solver)
    tune_looks(MADE_UP, _possessions([(10, 0, True)]), foul="any")
    assert set(seen) == {"any"}


# ---- cell test


def test_bins_split_at_24_and_60():
    rows = [(24, 0, True), (25, 0, True), (60, 0, True), (61, 0, True), (1, -1, True)]
    result = cell_test(np.full(5, 0.5), _possessions(rows))
    assert TIME_BINS_S == ((1, 24), (25, 60), (61, 120))
    at = {
        (int(b), int(m)): int(n)
        for b, m, n in zip(result.time_bin, result.margin, result.n, strict=True)
    }
    assert at[(0, 0)] == 1 and at[(1, 0)] == 2 and at[(2, 0)] == 1 and at[(0, -1)] == 1
    assert result.n.sum() == 5


def test_cells_are_ordered_by_time_bin_then_margin():
    result = cell_test(np.array([0.5]), _possessions([(100, -1, True)]))
    assert len(result.n) == 51
    assert list(result.time_bin[:17]) == [0] * 17 and result.time_bin[17] == 1
    assert list(result.margin[:17]) == list(range(-8, 9))
    assert list(result.margin[17:34]) == list(range(-8, 9))
    assert result.n[2 * 17 + 7] == 1  # bin 2, margin -1


def test_gap_is_weighted_by_possessions():
    poss = _cells(_cell(10, 5, 10, -3), _cell(30, 15, 30, -3))
    predicted = np.array([0.6] * 10 + [0.52] * 30)
    result = cell_test(predicted, poss)
    assert result.average_gap == pytest.approx(0.04)  # not (.10 + .02) / 2


def test_gap_is_predicted_minus_actual_and_size_is_absolute():
    poss = _cells(_cell(10, 5, 10, -3), _cell(30, 15, 30, -3))
    predicted = np.array([0.4] * 10 + [0.52] * 30)
    result = cell_test(predicted, poss)
    assert result.average_gap == pytest.approx(0.04)
    assert result.trailing_bias == pytest.approx((10 * -0.10 + 30 * 0.02) / 40)
    over = cell_test(np.full(40, 0.6), poss)
    assert over.trailing_bias == pytest.approx(0.10)  # predicted above actual is positive


def test_bias_is_the_signed_gap_for_deficits_one_to_six():
    cells = [
        _cell(10, 5, 10, -1),  # in
        _cell(10, 5, 10, -6),  # in
        _cell(10, 5, 10, -7),  # out
        _cell(10, 5, 10, -8),  # out
        _cell(10, 5, 10, 0),  # out
        _cell(10, 5, 10, 1),  # out
        _cell(10, 5, 10, 8),  # out
    ]
    gaps = [0.10, -0.04, 0.30, 0.30, 0.30, 0.30, 0.30]
    poss = _cells(*cells)
    predicted = np.concatenate([np.full(10, 0.5 + g) for g in gaps])
    result = cell_test(predicted, poss)
    assert result.trailing_bias == pytest.approx((10 * 0.10 + 10 * -0.04) / 20)
    assert result.average_gap == pytest.approx((0.10 + 0.04 + 5 * 0.30) / 7)


def test_bias_ignores_empty_cells():
    poss = _cells(_cell(10, 5, 10, -2))
    result = cell_test(np.full(10, 0.55), poss)
    assert result.trailing_bias == pytest.approx(0.05)
    assert result.average_gap == pytest.approx(0.05)


def test_pass_rule_at_the_boundary():
    poss = _cells(_cell(20, 10, 10, -3))
    assert cell_test(np.full(20, 0.55), poss).passed  # an exact 5 points, up to rounding
    assert cell_test(np.full(20, 0.45), poss).passed
    assert not cell_test(np.full(20, 0.5501), poss).passed
    assert not cell_test(np.full(20, 0.4499), poss).passed


def test_pass_rule_fails_on_either_part():
    # average gap too big, bias near zero
    cells = _cells(_cell(10, 5, 10, -3), _cell(10, 5, 30, -3))
    predicted = np.array([0.5501] * 10 + [0.4499] * 10)
    result = cell_test(predicted, cells)
    assert abs(result.trailing_bias) < 1e-9 and not result.passed
    # bias too big, average gap small because many other possessions are exact
    cells = _cells(_cell(10, 5, 10, -3), _cell(200, 100, 10, 2))
    predicted = np.array([0.5501] * 10 + [0.5] * 200)
    result = cell_test(predicted, cells)
    assert result.average_gap < 0.05 < result.trailing_bias and not result.passed
    # the same with a negative bias: its size counts
    predicted = np.array([0.4499] * 10 + [0.5] * 200)
    result = cell_test(predicted, cells)
    assert result.average_gap < 0.05 < -result.trailing_bias and not result.passed


@pytest.mark.parametrize("start", [0, 121])
def test_zero_seconds_or_beyond_two_minutes_is_an_error(start: int):
    poss = _possessions([(start, 0, True), (10, -1, True)])
    with pytest.raises(ValueError, match="start_s"):
        cell_test(np.full(2, 0.5), poss)
    with pytest.raises(ValueError, match="start_s"):
        tune_looks(MADE_UP, poss)


@pytest.mark.parametrize("margin", [9, -9])
def test_margin_nine_is_an_error(margin: int):
    poss = _possessions([(10, margin, True), (10, -1, True)])
    with pytest.raises(ValueError, match="margin"):
        cell_test(np.full(2, 0.5), poss)
    with pytest.raises(ValueError, match="margin"):
        tune_looks(MADE_UP, poss)
    with pytest.raises(ValueError, match="margin"):
        cell_share_prediction(poss, poss)


def test_empty_cell_has_no_gap():
    poss = _cells(_cell(10, 5, 10, -3))
    result = cell_test(np.full(10, 0.5), poss)
    empty = result.n == 0
    assert empty.sum() == 50
    assert np.all(np.isnan(result.predicted[empty])) and np.all(np.isnan(result.actual[empty]))
    assert result.average_gap == 0.0 and result.passed


def test_cell_prediction_is_the_mean_prediction_of_the_cell():
    poss = _cells(_cell(4, 1, 10, -3))
    result = cell_test(np.array([0.1, 0.2, 0.3, 0.4]), poss)
    cell = int(np.flatnonzero(result.n)[0])
    assert result.predicted[cell] == pytest.approx(0.25)
    assert result.actual[cell] == pytest.approx(0.25)


def test_no_trailing_possession_makes_the_bias_an_error():
    poss = _cells(_cell(10, 5, 10, 0), _cell(10, 5, 10, -7))
    with pytest.raises(ValueError, match="trails by 1 to 6"):
        cell_test(np.full(20, 0.5), poss)


def test_cell_test_rejects_bad_input():
    poss = _cells(_cell(4, 2, 10, -3))
    with pytest.raises(ValueError, match="equal length"):
        cell_test(np.full(3, 0.5), poss)
    with pytest.raises(ValueError, match="predicted"):
        cell_test(np.array([0.5, 0.5, 0.5, 1.5]), poss)
    short = ClosePossessions(
        start_s=poss.start_s,
        margin=poss.margin[:3],
        won=poss.won,
        game=poss.game,
        season=poss.season,
    )
    with pytest.raises(ValueError, match="equal length"):
        cell_test(np.full(4, 0.5), short)


def test_cell_test_uses_predictions_as_they_are():
    poss = _cells(_cell(10, 5, 10, -3))
    result = cell_test(np.zeros(10), poss)
    assert result.predicted[np.flatnonzero(result.n)[0]] == 0.0


# ---- training share


def test_training_share_prediction_gives_each_cell_its_share():
    train = _cells(_cell(4, 1, 10, -3), _cell(5, 4, 30, 2), _cell(2, 2, 100, 0))
    test = _possessions([(24, -3, True), (30, 2, False), (61, 0, True), (1, -3, True)])
    assert list(cell_share_prediction(train, test)) == pytest.approx([0.25, 0.8, 1.0, 0.25])


def test_training_share_prediction_needs_every_cell():
    train = _cells(_cell(4, 1, 10, -3))
    test = _possessions([(10, -3, True), (70, 5, False)])
    with pytest.raises(ValueError, match=r"margin 5.*time bin 2"):
        cell_share_prediction(train, test)
    other_bin = _possessions([(30, -3, True)])
    with pytest.raises(ValueError, match=r"margin -3.*time bin 1"):
        cell_share_prediction(train, other_bin)
