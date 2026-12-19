"""The table behind the comeback explorer: its values, its shape and its stops.

The script reads two numbers files and no raw data, so these tests need no downloads. They are
skipped without polars and matplotlib, which part2_solver.py imports.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

pytest.importorskip("polars")  # part2_solver.py, which the script imports, needs both
pytest.importorskip("matplotlib")

from hoopopt.simulation.endgame import (  # noqa: E402
    FoulRule,
    Moves,
    Solution,
    base_zones,
    deep_zone,
    solve,
)
from hoopopt.simulation.rates import LateRates  # noqa: E402

EXPERIMENT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "multi_point"
EXPLORER = EXPERIMENT_DIR / "part2_explorer.json"
SOLVED = json.loads((EXPERIMENT_DIR / "part2_solver_numbers.json").read_text())
CALIBRATION = json.loads((EXPERIMENT_DIR / "part2_numbers.json").read_text())
RATES = SOLVED["rates"]
MAKE_RATES = SOLVED["moves"]["deep_make_rates"]

SECONDS = [*range(1, 25), *range(25, 121, 5)]
DEFICITS = list(range(1, 13))
LEVELS = ("optimistic", "central", "pessimistic")
IDS = ["A", "B", *(f"{rule_set}_{level}" for rule_set in "CD" for level in LEVELS)]
SHOTS = {"A": [2, 3], "B": [2, 3, 4], "C": [2, 3, 4, 5], "D": [2, 3, 4, 5, 6]}


@pytest.fixture(scope="module")
def export() -> Iterator[ModuleType]:
    """The script, loaded with the two that it imports under their own names."""
    names = ("part2_calibration", "part2_solver", "part2_export")
    for name in names:
        spec = importlib.util.spec_from_file_location(name, EXPERIMENT_DIR / f"{name}.py")
        assert spec is not None and spec.loader is not None
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    yield sys.modules["part2_export"]
    for name in names:
        del sys.modules[name]


@pytest.fixture(scope="module")
def table() -> dict[str, Any]:
    return dict(json.loads(EXPLORER.read_text()))


@pytest.fixture(scope="module")
def rule_sets(table: dict[str, Any]) -> dict[str, Any]:
    return {rule_set["id"]: rule_set for rule_set in table["rule_sets"]}


def _make_rates(name: str, points: int) -> dict[str, float]:
    """A shot's make rates in the numbers file, by group of late threes."""
    _, _, level = name.partition("_")
    if points == 3:
        return {group: RATES[group] for group in ("p3", "p3_must", "p3_end")}
    label = {4: "four", 5: f"five_{level}", 6: f"six_{level}"}[points]
    return dict(MAKE_RATES[label])


def _solve(name: str, foul: FoulRule = "trailing") -> Solution:
    """A rule set solved from the numbers file, without the script."""
    rates, look = LateRates(**RATES), SOLVED["tuning"]["a3"]
    moves = Moves(**SOLVED["moves"]["log_odds"])
    deep = (
        deep_zone(p, _make_rates(name, p)["before"], moves=moves, look=look, rates=rates)
        for p in SHOTS[name[0]][2:]
    )
    return solve(rates, (*base_zones(rates, a2=SOLVED["tuning"]["a2"], a3=look), *deep), foul=foul)


# --- the pinned file and the stops ----------------------------------------------------------


def test_the_pinned_file_equals_a_fresh_run(
    export: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    export.main([])
    assert "match part2_explorer.json" in capsys.readouterr().out

    monkeypatch.setattr(export, "EXPLORER", tmp_path / "explorer.json")
    with pytest.raises(SystemExit, match="--update"):
        export.main([])
    export.main(["--update"])
    assert (tmp_path / "explorer.json").read_bytes() == EXPLORER.read_bytes()


@pytest.mark.parametrize("flags", [[], ["--update"]])
@pytest.mark.parametrize(
    ("constant", "name"),
    [("NUMBERS", "part2_solver_numbers.json"), ("CALIBRATION_NUMBERS", "part2_numbers.json")],
)
def test_a_missing_numbers_file_stops_the_run_and_is_named(
    export: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    constant: str,
    name: str,
    flags: list[str],
) -> None:
    assert getattr(export, constant).name == name
    monkeypatch.setattr(export, constant, tmp_path / name)
    if flags:
        monkeypatch.setattr(export, "EXPLORER", tmp_path / "explorer.json")
    with pytest.raises(SystemExit, match=f"^{name} does not exist"):
        export.main(flags)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("path", "step"),
    [
        (("rule_sets", 1, "shot", 2, 23, 3), 1),
        (("after_the_run", "points_of_deficit", "24", "4"), 0.0001),
        (("_about",), " "),
    ],
)
def test_a_difference_from_the_pinned_file_stops_the_run(
    export: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: tuple[str | int, ...],
    step: Any,
) -> None:
    wrong = json.loads(EXPLORER.read_text())
    at = wrong
    for key in path[:-1]:
        at = at[key]
    at[path[-1]] += step
    pinned = tmp_path / "explorer.json"
    pinned.write_text(json.dumps(wrong))
    monkeypatch.setattr(export, "EXPLORER", pinned)
    with pytest.raises(SystemExit, match="CHECK FAILED.*" + "/".join(map(str, path))):
        export.main([])


@pytest.mark.parametrize(
    ("seconds", "deficit", "foul", "name"),
    [
        ("24", "4", "trailing", "A"),
        ("60", "7", "trailing", "B"),
        ("120", "12", "trailing", "C_optimistic"),
        ("24", "1", "trailing", "D_pessimistic"),
        ("24", "4", "any", "A"),
    ],
)
def test_a_changed_table_row_stops_the_run_and_is_named(
    export: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seconds: str,
    deficit: str,
    foul: str,
    name: str,
) -> None:
    numbers, written = tmp_path / "numbers.json", tmp_path / "explorer.json"
    monkeypatch.setattr(export, "NUMBERS", numbers)
    monkeypatch.setattr(export, "EXPLORER", written)
    key = f"{name}_pct_points"
    for step, stops in ((5e-6, False), (2e-5, True)):  # the limit is 1e-5 percentage points
        written.unlink(missing_ok=True)
        changed = json.loads(json.dumps(SOLVED))
        changed["table"][seconds][deficit][foul][key] += step
        numbers.write_text(json.dumps(changed))
        if not stops:
            export.main(["--update"])
            continue
        with pytest.raises(SystemExit, match=f"table/{seconds}/{deficit}/{foul}/{key}"):
            export.main(["--update"])
        assert not written.exists()


# --- the values -----------------------------------------------------------------------------


def test_order_and_lengths(table: dict[str, Any]) -> None:
    assert list(table) == ["_about", "seconds", "deficits", "rule_sets", "after_the_run"]
    assert table["seconds"] == SECONDS and len(SECONDS) == 44
    assert table["deficits"] == DEFICITS
    assert [rule_set["id"] for rule_set in table["rule_sets"]] == IDS
    for rule_set in table["rule_sets"]:
        assert list(rule_set) == ["id", "shots", "win", "wait", "shot"]
        assert rule_set["shots"] == SHOTS[rule_set["id"][0]]
        assert len(rule_set["shot"]) == len(rule_set["shots"])
        for grid in (rule_set["win"], rule_set["wait"], *rule_set["shot"]):
            assert [len(row) for row in grid] == [len(DEFICITS)] * len(SECONDS)
            assert all(type(v) is int and 0 <= v <= 100_000 for row in grid for v in row)


def test_the_file_is_compact_and_has_one_rule_set_per_line() -> None:
    text = EXPLORER.read_text()
    assert len(text.encode()) < 175_000
    lines = [line for line in text.splitlines() if '"id":' in line]
    assert [json.loads(line.rstrip(","))["id"] for line in lines] == IDS


def test_a_last_shot_by_hand(rule_sets: dict[str, Any]) -> None:
    """With 1 s left a make that ties is worth half, one that leads wins, and any other loses."""

    def check(name: str, points: int, rate: float) -> None:
        rule_set = rule_sets[name]
        row = rule_set["shot"][rule_set["shots"].index(points)][0]
        by_hand = [0.5 * rate if d == points else rate if d < points else 0.0 for d in DEFICITS]
        assert row == [round(100_000 * chance) for chance in by_hand]

    four = rule_sets["B"]["shot"][2][0][3]  # trailing by 4
    assert four == round(100_000 * MAKE_RATES["four"]["p3_end"] / 2) == 8596
    for name in IDS:
        assert rule_sets[name]["wait"][0] == [0] * len(DEFICITS)
        for points in rule_sets[name]["shots"][1:]:
            check(name, points, _make_rates(name, points)["p3_end"])

    # A two that ties: a make, or a shooting foul and two free throws.
    tie = (1 - RATES["s2"]) * RATES["p2_end"] + RATES["s2"] * RATES["ft"] ** 2
    assert rule_sets["A"]["shot"][0][0][1] == round(100_000 * tie / 2)


@pytest.mark.parametrize("name", IDS)
def test_every_value_follows_from_the_second_after_it(rule_sets: dict[str, Any], name: str) -> None:
    """Waiting and shooting worked out from the solved win chances one second later."""
    solution, rule_set = _solve(name), rule_sets[name]
    d = np.array(DEFICITS)

    def close(row: list[int], chance: NDArray[np.float64]) -> None:
        # Half a unit of rounding, or a whole one for a value moved off a tie, which then ends in
        # 49, and a little for the rounded rates of the numbers file.
        stored = np.array(row)
        limit = np.where(stored % 100 == 49, 1.002, 0.502)
        assert np.all(np.abs(stored - 100_000 * chance) <= limit)

    for i, t in enumerate(SECONDS):
        close(rule_set["win"][i], solution.win_chance(t, -d))
        lost = 1 - solution.win_chance(t - 1, d)
        if t > 1:  # with 1 s left, waiting loses
            close(rule_set["wait"][i], solution.win_chance(t - 1, -d, shot_clock=23))
        for j, points in enumerate(rule_set["shots"][1:], start=1):
            rates = _make_rates(name, points)
            must = np.where(d >= 3, rates["p3_must"], rates["p3"])
            rate = rates["p3_end"] if t <= 3 else must if t <= 24 else rates["p3"]
            made = 1 - solution.win_chance(t - 1, d - points)
            own = solution.win_chance(t - 1, -d, shot_clock=14)
            missed = RATES["r3"] * own + (1 - RATES["r3"]) * lost
            close(rule_set["shot"][j][i], rate * made + (1 - rate) * missed)


@pytest.mark.parametrize("name", IDS)
def test_one_decimal_is_the_same_from_the_file_and_the_solver(
    rule_sets: dict[str, Any], name: str
) -> None:
    """Rounding a stored value to a tenth of a percentage point, halves up, is not a second one."""
    solution, rule_set = _solve(name), rule_sets[name]
    margin = [20 - d for d in DEFICITS]
    for i, t in enumerate(SECONDS):
        exact = [solution.win[t, 24, margin], solution.wait_value[t, 24, margin]]
        exact += [solution.shot_value[t, 0, j, margin] for j in range(len(rule_set["shots"]))]
        rows = [rule_set["win"][i], rule_set["wait"][i], *(grid[i] for grid in rule_set["shot"])]
        for row, chances in zip(rows, exact, strict=True):
            tenths = [math.floor(1000 * float(chance) + 0.5) for chance in chances]
            assert [(value + 50) // 100 for value in row] == tenths


def test_a_value_lifted_onto_a_tie_is_stored_below_it(export: ModuleType) -> None:
    # 8.3499% is 8.3% to one decimal, but 8.350 is 8.4. 8.3501% and 8.3504% are 8.4% either way.
    percent = [8.3499, 8.3501, 8.3504, 8.3494, 8.3456, 0.0, 100.0, 0.0499]
    chances = np.array(percent) / 100
    stored = [8349, 8350, 8350, 8349, 8346, 0, 100_000, 49]
    assert export.thousandths(chances).tolist() == stored
    export.check_tenths(np.array(stored), chances, "B/win")
    with pytest.raises(SystemExit, match="CHECK FAILED.*B/win: 2 values"):
        export.check_tenths(np.rint(100_000 * chances).astype(int), chances, "B/win")


# --- after the run --------------------------------------------------------------------------


def test_a_four_worth_a_share_of_a_three(table: dict[str, Any]) -> None:
    runs = table["after_the_run"]["four_worth_pct_of_three"]
    required = CALIBRATION["point_estimates"]["shooters"]["median"]["required_rate"]
    expected = {"100": (27.50, 8.40, 4.17), "90": (24.75, 7.63, 3.40)}  # from a separate script
    assert list(runs) == list(expected)
    for share, (make_rate, with_four, change) in expected.items():
        run = runs[share]
        assert run["make_rate_pct"] == pytest.approx(make_rate, abs=0.005)
        assert run["make_rate_pct"] == round(100 * required[str(int(share) / 100)], 4)
        main = run["table"]["24"]["4"]
        assert main["A_pct_points"] == pytest.approx(4.23, abs=0.005)
        assert main["B_pct_points"] == pytest.approx(with_four, abs=0.005)
        assert main["change_pct_points"] == pytest.approx(change, abs=0.005)
        assert {t: list(rows) for t, rows in run["table"].items()} == {
            t: [str(d) for d in DEFICITS] for t in ("24", "60", "120")
        }
        for seconds, rows in run["table"].items():
            for deficit, row in rows.items():
                pinned = SOLVED["table"][seconds][deficit]["trailing"]
                assert row["A_pct_points"] == pytest.approx(pinned["A_pct_points"], abs=6e-5)
                assert 0 < row["change_pct_points"] < pinned["change_pct_points"]
        pinned = SOLVED["main_result"]["any"]
        assert run["main_state_any"]["A_pct_points"] == round(pinned["A_pct_points"], 4)
        assert 0 < run["main_state_any"]["change_pct_points"] < pinned["change_pct_points"]
        assert run["main_state_any"]["change_pct_points"] < main["change_pct_points"]
    for seconds, rows in runs["90"]["table"].items():
        for deficit, row in rows.items():
            more = runs["100"]["table"][seconds][deficit]
            assert row["B_pct_points"] < more["B_pct_points"]


def test_points_of_deficit_give_back_the_win_chance_with_a_four(table: dict[str, Any]) -> None:
    after = table["after_the_run"]
    points = after["points_of_deficit"]
    assert [points[t]["4"] for t in ("24", "60", "120")] == pytest.approx(
        [0.67, 0.66, 0.67], abs=0.005
    )
    for seconds, rows in points.items():
        assert list(rows) == [str(x) for x in range(1, 10)]
        pinned = SOLVED["table"][seconds]
        today = [
            after["offense_ahead"][seconds]["0"]["A_pct_points"],
            *(pinned[str(d)]["trailing"]["A_pct_points"] for d in DEFICITS),
        ]
        for x, gained in rows.items():
            same_as = np.interp(int(x) - gained, range(13), today)
            assert same_as == pytest.approx(pinned[x]["trailing"]["B_pct_points"], abs=2e-3)


def test_the_offense_ahead(table: dict[str, Any]) -> None:
    ahead = table["after_the_run"]["offense_ahead"]
    assert ahead["60"]["3"]["A_pct_points"] == pytest.approx(89.9, abs=0.05)
    assert ahead["60"]["3"]["B_pct_points"] == pytest.approx(85.2, abs=0.05)
    solved = {name: _solve(name) for name in "AB"}
    assert list(ahead) == ["24", "60", "120"]
    for seconds, rows in ahead.items():
        assert list(rows) == [str(lead) for lead in range(9)]
        for lead, row in rows.items():
            for name, solution in solved.items():
                chance = 100 * float(solution.win_chance(int(seconds), int(lead)))
                assert row[f"{name}_pct_points"] == pytest.approx(chance, abs=6e-5)


def test_the_breakdown_of_a_shot_adds_up_to_its_win_chance(
    export: ModuleType, table: dict[str, Any], rule_sets: dict[str, Any]
) -> None:
    breakdown = table["after_the_run"]["shot_breakdown"]
    expected = {  # from a separate script: factors as probabilities, products in points
        "three_under_A": ((0.24551, 0.19600), (4.812, 1.031, 0.323, 6.166)),
        "four_under_B": ((0.18924, 0.35409, 0.08701, 0.02705), (6.701, 2.132, 1.530, 10.363)),
    }
    factors = ["make_rate", "after_make", "after_offensive_rebound", "after_defensive_rebound"]
    parts = ["from_make", "from_offensive_rebound", "from_defensive_rebound"]
    assert list(breakdown) == list(expected)
    for (name, (chances, points)), shot in zip(expected.items(), (3, 4), strict=True):
        row, rule_set = breakdown[name], name[-1]
        assert list(row) == [*factors, "rebound_rate", *parts, "total"]
        assert [row[key] for key in factors[: len(chances)]] == pytest.approx(chances, abs=6e-6)
        assert [row[key] for key in (*parts, "total")] == pytest.approx(points, abs=6e-4)
        assert row["rebound_rate"] == round(RATES["r3"], 6)
        make, made, own_ball, other_ball = (row[key] for key in factors)
        miss, rebound = 1 - make, row["rebound_rate"]
        assert [row[key] for key in parts] == pytest.approx(
            [
                100 * make * made,
                100 * miss * rebound * own_ball,
                100 * miss * (1 - rebound) * other_ball,
            ],
            abs=3e-4,
        )
        assert row["total"] == pytest.approx(sum(row[key] for key in parts), abs=2.1e-4)
        stored = rule_sets[rule_set]["shot"][SHOTS[rule_set].index(shot)][23][3]
        assert stored == round(1000 * row["total"])

        solution = _solve(rule_set)
        wrong = replace(solution, shot_value=solution.shot_value + 2e-9)
        with pytest.raises(SystemExit, match=f"shot_breakdown of the shot worth {shot}"):
            export.shot_breakdown(wrong, shot)


def test_the_seconds_in_which_the_four_is_best(table: dict[str, Any]) -> None:
    counts = table["after_the_run"]["seconds_four_is_best"]
    expected = [117, 117, 116, 116, 112, 116, 35, *[0] * 10]  # from a separate script
    assert counts == {str(m): n for m, n in zip(range(-8, 9), expected, strict=True)}
    solution = _solve("B")
    for margin, n in counts.items():
        i, best = int(margin) + 20, 0
        for t in range(4, 121):
            two, three, four = solution.shot_value[t, 0, :, i]
            best += bool(four > max(two, three, solution.wait_value[t, 24, i]))
        assert n == best


def test_the_file_says_its_units_and_what_came_after_the_run(table: dict[str, Any]) -> None:
    about = table["_about"]
    for words in (
        "thousandths of a percentage point",
        "one thousandth lower",
        "the four is the best choice if every shot is open",
        "Only a trailing defense fouls on purpose",
        "24 s on the shot clock",
        "make rates of the five and the six are assumed",
        "computed after the solver's results were known",
        "not in the preregistered rules",
        "cover 24, 60 and 120 s left",
        "make_rate_pct, with 4 decimals",
        "14 s on the shot clock after an offensive rebound",
        "total is their sum before rounding",
    ):
        assert words in about
