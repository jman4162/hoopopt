"""The late-game solver script on made-up seasons: its rates, its results and its stops.

``late_game_files`` writes the seasons, so the true rates are known and the tests run the script
from the raw files to the figures. Only the test marked ``data`` reads the real files.
"""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import io
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("matplotlib")

from late_game_files import (  # noqa: E402
    START_YEARS,
    TEST_YEAR,
    MadeUpFiles,
    read_rows,
    source_path,
    write_files,
    write_rows,
)

from hoopopt.data.provenance import ProvenanceError  # noqa: E402
from hoopopt.shots.adjusted import AdjustedDesign  # noqa: E402
from hoopopt.shots.calibration import order_percentile  # noqa: E402
from hoopopt.simulation.endgame import Zone, solve  # noqa: E402
from hoopopt.simulation.monte_carlo import simulate_games  # noqa: E402
from hoopopt.simulation.rates import ClosePossessions, LateRates  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = REPO_ROOT / "experiments" / "multi_point"
RAW_DIR = REPO_ROOT / "data" / "raw"
SCRIPT = EXPERIMENT_DIR / "part2_solver.py"
PREREGISTRATION = "experiments/multi_point/preregistration.md"
PLAN = "docs/superpowers/plans/2026-12-18-plan-3-late-game-solver.md"

SEED = 20261218
N_DRAWS = 8  # stands in for the script's 200
N_GAMES = 20_000  # stands in for the script's 100,000 simulated games
MADE_UP_GAMES = 120  # per season
TRAIN_YEARS = START_YEARS[:4]
TRAIN_SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24"]
PAIRS = [(a2, a3) for a3 in (0.02, 0.04, 0.06, 0.08, 0.12) for a2 in (0.02, 0.04, 0.06, 0.08, 0.12)]
SCENARIOS = {"optimistic": 1, "central": 2, "pessimistic": 4}


# --- running the script ---------------------------------------------------------------------


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, EXPERIMENT_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def part2() -> Iterator[ModuleType]:
    """The calibration script, under the name by which the solver script imports it."""
    yield _load("part2_calibration")
    del sys.modules["part2_calibration"]


@pytest.fixture(scope="module")
def solver(part2: ModuleType) -> Iterator[ModuleType]:
    yield _load("part2_solver")
    del sys.modules["part2_solver"]


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> MadeUpFiles:
    return write_files(tmp_path_factory.mktemp("raw"), games=MADE_UP_GAMES, seed=3)


@contextlib.contextmanager
def _made_up_pins(
    part2: ModuleType, solver: ModuleType, files: MadeUpFiles
) -> Iterator[pytest.MonkeyPatch]:
    """Point both scripts at made-up files and leave out the check that the rules are public."""
    with pytest.MonkeyPatch.context() as patch:
        for module in (part2, solver):
            pins = tuple(replace(f, sha256=files.sha256[f.filename]) for f in module.PINS)
            patch.setattr(module, "PINS", pins)
            patch.setattr(module, "check_rules_are_public", lambda: None)
        patch.setattr(solver, "N_DRAWS", N_DRAWS)
        patch.setattr(solver, "N_GAMES", N_GAMES)
        yield patch


@pytest.fixture(scope="module")
def pinned_calibration(
    part2: ModuleType,
    solver: ModuleType,
    files: MadeUpFiles,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """What part2_numbers.json would hold for the made-up shots, from the calibration script."""
    path = tmp_path_factory.mktemp("calibration") / "part2_numbers.json"
    with _made_up_pins(part2, solver, files):
        shots = part2.load_fit_shots(files.folder)
        part2.check_designs(shots)  # the support limit is 34 ft, and so on
        numbers = part2.point_estimates(shots).numbers
    path.write_text(json.dumps({"point_estimates": part2.plain(numbers)}))
    return path


@pytest.fixture(scope="module")
def setup(part2: ModuleType, solver: ModuleType, pinned_calibration: Path) -> Callable[..., Any]:
    @contextlib.contextmanager
    def context(files: MadeUpFiles, numbers: Path) -> Iterator[pytest.MonkeyPatch]:
        with _made_up_pins(part2, solver, files) as patch:
            patch.setattr(solver, "NUMBERS", numbers)
            patch.setattr(solver, "CALIBRATION_NUMBERS", pinned_calibration)
            yield patch

    return context


def _run(solver: ModuleType, files: MadeUpFiles, out_dir: Path, *flags: str) -> str:
    """Run the script's ``main`` and return what it printed."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        solver.main(["--raw-dir", str(files.folder), "--out-dir", str(out_dir), *flags])
    return printed.getvalue()


@dataclass
class Call:
    """One call that the script made. ``given`` has its arguments by parameter name."""

    name: str
    given: dict[str, Any]
    result: Any


SPIED = (
    "check_rules_are_public",
    "check_last_shot",
    "check_no_line",
    "check_assumptions",
    "check_calibration",
    "check_training_only",
    "game_places",
    "check_simulation",
    "check_draws",
    "verify_file",
    "read_possessions",
    "read_events",
    "read_shots",
    "first_quarter_layout",
    "solve",
    "load_fit_shots",
    "point_estimates",
    "late_sample",
    "estimate_rates",
    "log_odds_move",
    "tune_looks",
    "simulate_games",
    "close_possessions",
    "games_without_winner",
    "cell_test",
    "bootstrap_calibration",
    "measure",
    "main_result",
    "run_all",
    "write_numbers",
    "describe",
    "solver_check_figure",
    "comeback_gain_figure",
)


def _spy(solver: ModuleType, patch: pytest.MonkeyPatch) -> list[Call]:
    calls: list[Call] = []

    def wrap(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(function)

        def call(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            record = Call(name, dict(bound.arguments), None)
            calls.append(record)
            record.result = function(*args, **kwargs)
            return record.result

        return call

    for name in SPIED:
        patch.setattr(solver, name, wrap(name, getattr(solver, name)))
    return calls


def _complete(
    solver: ModuleType,
    files: MadeUpFiles,
    setup: Callable[..., Any],
    folder: Path,
    **changed: Callable[..., Any],
) -> Any:
    """One complete run with ``--update-numbers``, with the library calls it made.

    ``changed`` replaces functions of the script by name.
    """
    with setup(files, folder / "numbers.json") as patch:
        for name, function in changed.items():
            patch.setattr(solver, name, function)
        calls = _spy(solver, patch)
        printed = _run(solver, files, folder / "out", "--update-numbers")

    def results(name: str) -> list[Any]:
        return [c.result for c in calls if c.name == name]

    return SimpleNamespace(
        folder=folder,
        text=(folder / "numbers.json").read_text(),
        numbers=json.loads((folder / "numbers.json").read_text()),
        printed=printed,
        calls=calls,
        named=lambda name: [c for c in calls if c.name == name],
        results=results("run_all")[0],
        sample=results("late_sample")[0],
        point=results("point_estimates")[0],
    )


@pytest.fixture(scope="module")
def done(
    solver: ModuleType,
    files: MadeUpFiles,
    setup: Callable[..., Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> Any:
    """The made-up seasons as they are. Chance decides whether the solver passes on 2024-25."""
    return _complete(solver, files, setup, tmp_path_factory.mktemp("done"))


def _season_like_the_solver(numbers: Any) -> ClosePossessions:
    """2024-25 possessions that win as often as the solver says, to 1.25 points in every cell."""
    win = solve(LateRates(**numbers["rates"]), _zones(numbers, "A"), foul="trailing").win
    rows = [
        (start, margin, i < round(40 * win[start, 24, margin + 20]))
        for start in (12, 45, 90)
        for margin in range(-8, 9)
        for i in range(40)
    ]
    start_s, margins, won = (np.array(column) for column in zip(*rows, strict=True))
    season = np.full(len(rows), "2024-25")
    return ClosePossessions(start_s, margins, won, game=np.arange(len(rows)), season=season)


@pytest.fixture(scope="module")
def passing(
    solver: ModuleType,
    files: MadeUpFiles,
    setup: Callable[..., Any],
    done: Any,
    tmp_path_factory: pytest.TempPathFactory,
) -> Any:
    """A complete run on a 2024-25 season that is made to pass the test on real games."""
    held = _season_like_the_solver(done.numbers)
    folder = tmp_path_factory.mktemp("passing")
    return _complete(
        solver, files, setup, folder, close_possessions=lambda possessions, events: held
    )


def _leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, item in items:
        here = f"{path}/{key}"
        if isinstance(item, dict | list):
            yield from _leaves(item, here)
        else:
            yield here, item


def _only_progress(printed: str) -> bool:
    """Whether every line is a time and the name of a step, with no other number."""
    return all(re.fullmatch(r" +\d+\.\d s  [^\d%]+", line) for line in printed.splitlines())


# --- a second count of the raw rows ---------------------------------------------------------
# Nothing in this part calls the package. It follows the amendment and the plan's readings 1 to 9.

TECHNICAL = (11, 12, 13, 16, 17, 18, 19, 25, 30, 32, 33)  # foul codes


@dataclass
class Recount:
    """Trials and successes by rate, with the parts that other tests need."""

    counts: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    threes: dict[str, list[tuple[str, str, bool]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    waits: list[int] = field(default_factory=list)
    turnovers: int = 0
    seconds: int = 0
    # season, game, start second, margin, whether the offense won
    possessions: list[tuple[str, str, int, int, bool]] = field(default_factory=list)
    dropped: Counter[str] = field(default_factory=Counter)
    out_of: Counter[str] = field(default_factory=Counter)
    trips: Counter[str] = field(default_factory=Counter)  # by foul code
    calibration: Counter[str] = field(default_factory=Counter)
    games: int = 0

    def add(self, rate: str, success: bool) -> None:
        self.counts[rate][0] += 1
        self.counts[rate][1] += int(success)


def _clock(text: str) -> int:
    minutes, seconds = text.split(":")
    return 60 * int(minutes) + int(seconds)


def _by_game(rows: list[dict[str, str]], column: str) -> dict[str, list[dict[str, str]]]:
    games: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row not in games[row[column]][-2:]:  # the file repeats a few rows
            games[row[column]].append(row)
    return games


def recount(folder: Path, years: tuple[int, ...]) -> Recount:
    out = Recount()
    for year in years:
        shots = {
            (s["GAME_ID"], s["GAME_EVENT_ID"]): s
            for s in read_rows(source_path(folder, "shotdetail", year))
        }
        for s in shots.values():
            clock = 60 * int(s["MINUTES_REMAINING"]) + int(s["SECONDS_REMAINING"])
            feet = math.hypot(int(s["LOC_X"]), int(s["LOC_Y"])) / 10
            if s["SHOT_TYPE"].startswith("3") and feet < 34 and clock > 3:
                late = s["PERIOD"] == "4" and clock <= 120
                out.calibration["fitted"] += 1
                out.calibration["fitted_late"] += late
                out.calibration["fitted_32_to_34_ft"] += feet >= 32
                out.calibration["fitted_32_to_34_ft_late"] += feet >= 32 and late
        possessions = _by_game(read_rows(source_path(folder, "pbpstats", year)), "GAMEID")
        events = _by_game(read_rows(source_path(folder, "nbastats", year)), "GAME_ID")
        for game, rows in events.items():
            out.games += 1
            for count in ("games_without_possessions", "games_without_winner"):
                out.out_of[count] += 1
            _recount_game(out, f"{year}-{(year + 1) % 100}", game, rows, possessions[game], shots)
    return out


def _recount_game(
    out: Recount,
    season: str,
    game: str,
    rows: list[dict[str, str]],
    possession_rows: list[dict[str, str]],
    shots: dict[tuple[str, str], dict[str, str]],
) -> None:
    names = {r["PLAYER1_TEAM_ID"]: r["PLAYER1_TEAM_ABBREVIATION"] for r in rows}
    home = next(
        r["PLAYER1_TEAM_ABBREVIATION"]
        for r in rows
        if r["HOMEDESCRIPTION"] and not r["VISITORDESCRIPTION"] and r["PLAYER1_TEAM_ID"]
    )
    (away,) = set(names.values()) - {home, ""}

    score = (0, 0)  # visitor, home
    late: list[dict[str, Any]] = []
    for r in rows:
        before = score
        if r["SCORE"]:
            visitor, host = r["SCORE"].split(" - ")
            score = int(visitor), int(host)
        if r["PERIOD"] != "4" or _clock(r["PCTIMESTRING"]) > 120:
            continue
        team = r["PLAYER1_TEAM_ABBREVIATION"] or names.get(r["PLAYER1_ID"], "")
        lead = before[1] - before[0]
        late.append(
            {
                "team": team,
                "margin": lead if team == home else -lead,
                "clock": _clock(r["PCTIMESTRING"]),
                "type": int(r["EVENTMSGTYPE"]),
                "action": int(r["EVENTMSGACTIONTYPE"]),
                "number": r["EVENTNUM"],
                "missed": "MISS " in r["HOMEDESCRIPTION"] + r["VISITORDESCRIPTION"],
                "three": "3PT" in r["HOMEDESCRIPTION"] + r["VISITORDESCRIPTION"],
                "step": {home: score[1] - before[1], away: score[0] - before[0]},
            }
        )
    home_won = score[1] > score[0]
    tied = score[0] == score[1]
    out.dropped["games_without_winner"] += tied

    # A possession is the first row of its key.
    kept: dict[tuple[str, ...], dict[str, str]] = {}
    records: dict[tuple[str, ...], set[tuple[str, ...]]] = defaultdict(set)
    for p in possession_rows:
        key = (p["PERIOD"], p["OPPONENT"], p["STARTTIME"], p["ENDTIME"])
        kept.setdefault(key, p)
        records[key].add((p["STARTSCOREDIFFERENTIAL"], p["TURNOVERS"], p["EVENTS"]))
    out.dropped["games_without_possessions"] += not kept
    quarter = []
    for key, p in kept.items():
        start, end, margin = _clock(key[2]), _clock(key[3]), int(p["STARTSCOREDIFFERENTIAL"])
        if key[0] != "4":
            continue
        quarter.append({"defense": key[1], "start": start, "end": end, "margin": margin})
        if not 1 <= start <= 120:
            continue
        out.dropped["possessions_with_two_records"] += len(records[key]) > 1
        out.out_of["possessions_with_two_records"] += 1
        if abs(margin) <= 8:
            out.turnovers += int(p["TURNOVERS"]) - ("Shot Clock" in p["EVENTS"])
            out.seconds += start - end
            if not tied:
                out.possessions.append((season, game, start, margin, (key[1] == away) == home_won))

    trip_fouls: list[int] = []
    for i, e in enumerate(late):
        close = abs(e["margin"]) <= 8
        shot_or_trip = e["type"] in (1, 2) or (e["type"] == 3 and 10 <= e["action"] <= 15)
        if e["type"] == 1 or (e["type"] == 3 and not e["missed"]):
            points = 1 if e["type"] == 3 else 3 if e["three"] else 2
            other = away if e["team"] == home else home
            out.dropped["makes_with_wrong_score"] += e["step"] != {e["team"]: points, other: 0}
            out.out_of["makes_with_wrong_score"] += 1
        out.out_of["attempts_without_team"] += shot_or_trip
        if not (shot_or_trip and close):
            continue
        group = ""
        if e["type"] == 3:
            out.add("ft", not e["missed"])
            group = "r_ft" if e["action"] in (10, 12, 15) and e["missed"] else ""
            if e["action"] == 11:
                behind = [
                    j
                    for j in range(i)
                    if late[j]["type"] == 6
                    and late[j]["team"] not in ("", e["team"])
                    and late[j]["clock"] == e["clock"]
                    and late[j]["action"] not in TECHNICAL
                ]
                out.dropped["free_throws_without_foul"] += not behind
                out.out_of["free_throws_without_foul"] += 1
                out.trips[str(late[behind[-1]]["action"]) if behind else "none"] += 1
        else:
            out.out_of["events_without_shot"] += 1
            shot = shots.get((game, e["number"]))
            if shot is None:
                out.dropped["events_without_shot"] += 1
                continue
            made = e["type"] == 1
            feet = math.hypot(int(shot["LOC_X"]), int(shot["LOC_Y"])) / 10
            if shot["SHOT_TYPE"].startswith("2"):
                out.add("p2_end" if e["clock"] <= 3 else "p2", made)
                out.add("s2", False)
                group = "" if made else "r2"
            elif feet < 34:
                must = e["margin"] <= -3 and e["clock"] <= 24
                rate = "p3_end" if e["clock"] <= 3 else "p3_must" if must else "p3"
                out.add(rate, made)
                out.threes[rate].append((game, e["number"], made))
                group = "" if made else "r3"
        if group:
            out.out_of["misses_without_rebound"] += 1
            out.out_of["rebounds_at_zero"] += 1
            following = next((n for n in late[i + 1 :] if n["type"] in (1, 2, 3, 4)), None)
            if following is None or following["type"] != 4 or not following["team"]:
                out.dropped["misses_without_rebound"] += 1
            elif following["clock"] == 0:
                out.dropped["rebounds_at_zero"] += 1
            else:
                out.add(group, following["team"] == e["team"])

    for i, e in enumerate(late):  # the fouls behind every "1 of 2", at any margin
        if e["type"] == 3 and e["action"] == 11:
            for j in range(i - 1, -1, -1):
                f = late[j]
                technical = f["action"] in TECHNICAL
                if f["type"] == 6 and f["team"] != e["team"] and f["clock"] == e["clock"]:
                    if technical:
                        continue
                    if j not in trip_fouls:
                        trip_fouls.append(j)
                    break
    seen = set()
    for j in trip_fouls:
        f = late[j]
        if f["action"] == 2 and abs(f["margin"]) <= 8:
            out.add("s2", True)
        if f["action"] in (1, 28):
            fits = [
                p
                for p in quarter
                if p["defense"] == f["team"] and p["start"] >= f["clock"] >= p["end"]
            ]
            if not fits:
                continue
            first = max(fits, key=lambda p: (p["start"], p["end"]))
            place = (first["start"], first["end"])
            if place not in seen:
                seen.add(place)
                if 1 <= first["start"] <= 120 and 1 <= first["margin"] <= 8:
                    out.waits.append(first["start"] - f["clock"])

    numbers = {r["EVENTNUM"] for r in rows if r["EVENTMSGTYPE"] in ("1", "2")}
    late_shots = [
        number
        for (g, number), s in shots.items()
        if g == game
        and s["PERIOD"] == "4"
        and 60 * int(s["MINUTES_REMAINING"]) + int(s["SECONDS_REMAINING"]) <= 120
    ]
    out.dropped["shots_without_event"] += sum(number not in numbers for number in late_shots)
    out.out_of["shots_without_event"] += len(late_shots)


@pytest.fixture(scope="module")
def counted(files: MadeUpFiles) -> Recount:
    return recount(files.folder, TRAIN_YEARS)


@pytest.fixture(scope="module")
def counted_test(files: MadeUpFiles) -> Recount:
    return recount(files.folder, (TEST_YEAR,))


# --- the made-up files ----------------------------------------------------------------------


def test_the_files_hold_every_case_of_the_readings(files: MadeUpFiles) -> None:
    for name in (
        "team rebound",
        "team turnover",
        "technical",
        "technical between foul and free throws",
        "bench technical",
        "flagrant",
        "clear path",
        "one of one",
        "one of three",
        "intentional foul",
        "take foul",
        "loose-ball foul",
        "foul while not behind",
        "free throws without a foul",
        "miss without a rebound",
        "rebound at 0 s",
        "shot-clock violation",
        "touching possessions",
        "possession with two records",
        "foul that fits two possessions",
        "tied last score",
        "overtime",
        "shooter the calibration never saw",
        "three from 34 ft or farther",
        "shot missing from the shot file",
        "shot without an event",
        "score not raised",
        "copied event row",
    ):
        assert files.cases[name] > 0, name
    assert files.test_cases["tied last score"] == 1


# --- the rates ------------------------------------------------------------------------------


def test_rates_come_back_from_the_files(files: MadeUpFiles, counted: Recount, done: Any) -> None:
    truth, rates, counts = files.truth, done.numbers["rates"], done.numbers["sample"]["counts"]
    want = {name: getattr(truth, name) for name in ("p2", "p2_end", "s2", "ft", "r2", "r3", "r_ft")}
    for group, shots in counted.threes.items():
        want[group] = float(np.mean([files.three_rates[game, event] for game, event, _ in shots]))
    for name, p in want.items():
        error = math.sqrt(p * (1 - p) / counts[name]["trials"])
        assert abs(rates[name] - p) < 4 * error, name
    error = math.sqrt(truth.h / counts["h"]["seconds"])
    assert abs(rates["h"] - truth.h) < 4 * error
    assert rates["k"] == truth.k and isinstance(rates["k"], int)
    assert set(rates) == {*want, "h", "k"}

    for group, shots in counted.threes.items():
        p = np.array([files.three_rates[game, event] for game, event, _ in shots])
        error = 1 / math.sqrt(np.sum(p * (1 - p)))
        assert abs(done.numbers["moves"]["log_odds"][group] - truth.move(group)) < 4 * error, group


def test_counts_match_a_second_count(counted: Recount, done: Any) -> None:
    sample, rates = done.numbers["sample"], done.numbers["rates"]
    names = ("p2", "p3", "p3_must", "p2_end", "p3_end", "s2", "ft", "r2", "r3", "r_ft")
    assert set(sample["counts"]) == {*names, "h", "k"}
    for name in names:
        trials, successes = counted.counts[name]
        assert sample["counts"][name] == {"trials": trials, "successes": successes}, name
        assert rates[name] == pytest.approx(successes / trials, abs=1e-8)
    assert sample["counts"]["h"] == {"turnovers": counted.turnovers, "seconds": counted.seconds}
    assert rates["h"] == pytest.approx(counted.turnovers / counted.seconds, abs=1e-8)
    waits = sorted(counted.waits)
    assert sample["counts"]["k"] == {"fouls": len(waits)}
    middle = (waits[(len(waits) - 1) // 2] + waits[len(waits) // 2]) / 2
    assert rates["k"] == max(1, math.floor(middle + 0.5))

    assert sample["games"] == counted.games == 4 * MADE_UP_GAMES
    by_season = Counter(season for season, *_ in counted.possessions)
    assert sample["close_possessions"] == dict(by_season) and len(by_season) == 4
    assert {k: v for k, v in sample["dropped"].items() if v} == {
        k: v for k, v in counted.dropped.items() if v
    }
    assert sum(v > 0 for v in sample["dropped"].values()) == len(sample["dropped"]) - 1
    assert sample["dropped"]["attempts_without_team"] == 0
    assert list(sample["dropped_out_of"]) == list(sample["dropped"])
    assert sample["dropped_out_of"] == dict(counted.out_of)
    assert sample["trips_by_foul_code"] == dict(counted.trips)
    assert {"1", "2", "3", "28", "none"} <= set(counted.trips)
    assert sum(counted.trips.values()) == counted.out_of["free_throws_without_foul"]


def test_the_calibrations_late_threes_match_a_second_count(counted: Recount, done: Any) -> None:
    count = done.numbers["sample"]["calibration_threes"]
    assert count == dict(counted.calibration) and len(count) == 4
    assert count["fitted"] == done.point.fitted.design.n
    assert 0 < count["fitted_32_to_34_ft_late"] < count["fitted_32_to_34_ft"]
    assert count["fitted_32_to_34_ft_late"] < count["fitted_late"] < count["fitted"]


def test_shots_that_are_not_the_calibrations_stop_the_run(solver: ModuleType, done: Any) -> None:
    (call,) = done.named("late_sample")
    shots = call.given["shots"]
    solver.calibration_threes(done.point, shots)
    for other in (shots.reverse(), shots.filter(pl.col("season") != "2021-22")):
        with pytest.raises(SystemExit, match="calibration was fit to"):
            solver.calibration_threes(done.point, other)


def test_moves_make_expected_makes_equal_actual_makes(counted: Recount, done: Any) -> None:
    fit, players = done.point.fit, done.point.fitted.player_ids.tolist()
    unseen = 0
    for group, threes in done.sample.threes.items():
        assert int(threes.made.sum()) == sum(made for *_, made in counted.threes[group])
        intercept = [
            fit.player_intercept[players.index(p)] if p in players else 0.0
            for p in threes.shooter_id.tolist()
        ]
        unseen += sum(p not in players for p in threes.shooter_id.tolist())
        p = fit.make_rate(threes.distance_ft, intercept=intercept, corner=threes.corner)
        odds = p / (1 - p) * math.exp(done.numbers["moves"]["log_odds"][group])
        assert np.sum(odds / (1 + odds)) == pytest.approx(threes.made.sum(), abs=1e-4)
    assert unseen > 0


def test_tuning_takes_the_lowest_log_loss(counted: Recount, done: Any) -> None:
    tuning, rates = done.numbers["tuning"], LateRates(**done.numbers["rates"])
    losses = {(row["a2"], row["a3"]): row["log_loss"] for row in tuning["log_loss"]}
    assert set(losses) == set(PAIRS) and len(tuning["log_loss"]) == 25
    best = min(PAIRS, key=lambda pair: (losses[pair], pair[1], pair[0]))
    assert (tuning["a2"], tuning["a3"]) == best
    for a2, a3 in ((0.02, 0.12), best):
        win = solve(rates, _zones(done.numbers, "A", a2=a2, a3=a3), foul="trailing").win
        loss = 0.0
        for _, _, start, margin, won in counted.possessions:
            p = min(max(win[start, 24, margin + 20], 0.001), 0.999)
            loss -= math.log(p if won else 1 - p)
        assert losses[a2, a3] == pytest.approx(loss / len(counted.possessions), abs=1e-7)


# --- 2024-25 stays out ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def replaced(
    solver: ModuleType,
    files: MadeUpFiles,
    setup: Callable[..., Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> Any:
    """A run in which every make of 2024-25 is a miss, every miss a make, and the losers win.

    The solver has to fail this season: a team it gives 95% wins about 5% of the time.
    """
    folder = tmp_path_factory.mktemp("replaced")
    shutil.copytree(files.folder / "shufinskiy", folder / "shufinskiy")
    shots = source_path(folder, "shotdetail", TEST_YEAR)
    shot_rows = read_rows(shots)
    for row in shot_rows:
        row["SHOT_MADE_FLAG"] = str(1 - int(row["SHOT_MADE_FLAG"]))
    events = source_path(folder, "nbastats", TEST_YEAR)
    event_rows = read_rows(events)
    for row in event_rows:
        if int(row["PERIOD"]) < 4:
            continue
        row["EVENTMSGTYPE"] = {"1": "2", "2": "1"}.get(row["EVENTMSGTYPE"], row["EVENTMSGTYPE"])
        if row["EVENTMSGTYPE"] in ("1", "2", "3"):
            for column in ("HOMEDESCRIPTION", "VISITORDESCRIPTION"):
                text = row[column]
                row[column] = (
                    text.replace("MISS ", "") if "MISS " in text else text and "MISS " + text
                )
        row["SCORE"] = " - ".join(reversed(row["SCORE"].split(" - ")))
    sha256 = dict(files.sha256)
    for path, rows in ((shots, shot_rows), (events, event_rows)):
        sha256[path.name] = write_rows(path, rows, list(rows[0]))
    changed = replace(files, folder=folder, sha256=sha256)
    return _complete(solver, changed, setup, folder)


def test_2024_25_never_reaches_a_rate_or_the_tuning(done: Any, replaced: Any) -> None:
    sections = set(done.numbers) - {"_about", "real_game_test"}
    assert sections == {
        "settings",
        "sample",
        "rates",
        "moves",
        "tuning",
        "checks",
        "main_result",
        "table",
        "possession_endings",
        "bootstrap",
    }
    for section in sections:
        assert replaced.numbers[section] == done.numbers[section], section

    # The replacement did reach the one place where the season counts.
    before, after = done.numbers["real_game_test"], replaced.numbers["real_game_test"]
    assert before["possessions"] == after["possessions"]
    for old, new in zip(before["cells"], after["cells"], strict=True):
        if old["possessions"]:
            both = old["actual_pct_points"] + new["actual_pct_points"]
            assert both == pytest.approx(100, abs=1e-6)
    assert before["training_seasons"] == after["training_seasons"]


def test_the_late_sample_holds_training_seasons_only(done: Any) -> None:
    (call,) = done.named("late_sample")
    for table in ("possessions", "events", "shots"):
        assert sorted(call.given[table]["season"].unique()) == TRAIN_SEASONS
    assert {g[7:9] for g in done.sample.game_ids.tolist()} == {"20", "21", "22", "23"}


@pytest.mark.parametrize("table", ["possessions", "events", "shots"])
@pytest.mark.parametrize("column", ["game_id", "season"])
def test_a_row_of_2024_25_stops_the_run_before_the_rates(
    table: str, column: str, solver: ModuleType, done: Any
) -> None:
    (call,) = done.named("late_sample")
    tables = {name: call.given[name] for name in ("possessions", "events", "shots")}
    solver.check_training_only(**tables)
    wrong = {"game_id": "nba:0022400001", "season": "2024-25"}[column]
    last = pl.int_range(pl.len()) == pl.len() - 1
    tables[table] = tables[table].with_columns(
        pl.when(last).then(pl.lit(wrong)).otherwise(pl.col(column)).alias(column)
    )
    with pytest.raises(SystemExit, match=table):
        solver.check_training_only(**tables)


def test_the_guard_runs_before_the_sample_is_built(
    solver: ModuleType, files: MadeUpFiles, setup: Callable[..., Any], tmp_path: Path
) -> None:
    read = solver.read_tables

    def test_season_for_the_last(paths: Any, season: str) -> Any:
        return read(paths, "2024-25" if season == "2023-24" else season)

    with setup(files, tmp_path / "numbers.json") as patch:
        patch.setattr(solver, "late_sample", lambda *args: pytest.fail("the sample was built"))
        patch.setattr(solver, "read_tables", test_season_for_the_last)
        with pytest.raises(SystemExit, match="rows of possessions are not from a training season"):
            solver.training_sample(solver.find_files(files.folder))


# --- the test against real games ------------------------------------------------------------


def _by_hand(
    predicted: dict[tuple[int, int], float], possessions: list[tuple[str, str, int, int, bool]]
) -> tuple[float, float, dict[tuple[int, int], tuple[int, float, float]]]:
    """Average gap and trailing bias in points, and (n, predicted, actual) by cell."""
    cells: dict[tuple[int, int], list[tuple[float, bool]]] = defaultdict(list)
    for _, _, start, margin, won in possessions:
        time_bin = 0 if start <= 24 else 1 if start <= 60 else 2
        cells[time_bin, margin].append((100 * predicted[start, margin], won))
    table = {
        cell: (len(v), sum(p for p, _ in v) / len(v), 100 * sum(w for _, w in v) / len(v))
        for cell, v in cells.items()
    }
    average = sum(n * abs(p - a) for n, p, a in table.values()) / len(possessions)
    behind = [(n, p - a) for (_, margin), (n, p, a) in table.items() if -6 <= margin <= -1]
    bias = sum(n * gap for n, gap in behind) / sum(n for n, _ in behind)
    return average, bias, table


def test_real_game_test_uses_only_2024_25(
    counted: Recount, counted_test: Recount, done: Any
) -> None:
    test = done.numbers["real_game_test"]
    assert test["season"] == "2024-25"
    assert {season for season, *_ in counted_test.possessions} == {"2024-25"}
    assert test["possessions"] == len(counted_test.possessions)
    assert test["games_without_winner"] == counted_test.dropped["games_without_winner"] == 1
    (call,) = done.named("close_possessions")
    for table in ("possessions", "events"):
        assert call.given[table]["season"].unique().to_list() == ["2024-25"]

    rates, states = (
        LateRates(**done.numbers["rates"]),
        [(t, m) for t in range(1, 121) for m in range(-8, 9)],
    )
    win = {
        foul: solve(rates, _zones(done.numbers, "A"), foul=foul).win for foul in ("trailing", "any")
    }
    chance = {foul: {(t, m): float(w[t, 24, m + 20]) for t, m in states} for foul, w in win.items()}

    def same(row: dict[str, Any], predicted: Any, possessions: Any) -> Any:
        average, bias, cells = _by_hand(predicted, possessions)
        assert row["possessions"] == len(possessions)
        assert row["average_gap_pct_points"] == _close(average)
        assert row["trailing_bias_pct_points"] == _close(bias)
        return average, bias, cells

    average, bias, cells = same(test, chance["trailing"], counted_test.possessions)
    assert test["passed"] is (average <= 5 and abs(bias) <= 5)
    assert test["max_gap_pct_points"] == 5
    same(test["any_defense"], chance["any"], counted_test.possessions)
    for season in TRAIN_SEASONS:
        own = [p for p in counted.possessions if p[0] == season]
        same(test["training_seasons"][season], chance["trailing"], own)
    assert list(test["training_seasons"]) == TRAIN_SEASONS
    _, _, trained = _by_hand(chance["trailing"], counted.possessions)
    share = {
        (t, m): trained.get((0 if t <= 24 else 1 if t <= 60 else 2, m), (0, 0, math.nan))[2] / 100
        for t, m in states
    }
    same(test["training_win_share"], share, counted_test.possessions)

    # The amendment's deficits of 3 to 6, and the two starts that its last section singles out.
    assert list(test["short_deficits"]) == ["0", "1", "3", "4", "5", "6"]
    for deficit, row in test["short_deficits"].items():
        n, predicted, actual = cells.get((0, -int(deficit)), (0, None, None))
        assert row["possessions"] == n
        assert row["predicted_pct_points"] == _close(predicted)
        assert row["actual_pct_points"] == _close(actual)
    assert len(test["cells"]) == 51
    for row in test["cells"]:
        place = ([[1, 24], [25, 60], [61, 120]].index(row["seconds_left"]), row["margin"])
        n, predicted, actual = cells.get(place, (0, None, None))
        assert row["possessions"] == n
        assert row["predicted_pct_points"] == _close(predicted)
        assert row["actual_pct_points"] == _close(actual)


def test_a_failed_real_game_test_is_a_result(replaced: Any) -> None:
    test = replaced.numbers["real_game_test"]
    assert test["passed"] is False and test["average_gap_pct_points"] > 20
    assert "the solver failed" in replaced.printed and "passed" not in replaced.printed
    assert "main_result" in replaced.numbers
    for name in ("solver-check", "comeback-gain"):
        assert (replaced.folder / "out" / f"{name}.webp").is_file()
    # The gaps of the short deficits print, and neither of the two shares.
    for deficit, row in test["short_deficits"].items():
        start = "tied" if deficit == "0" else f"trailing by {deficit}"
        line = _line(replaced.printed, f"{start}, {row['possessions']} possessions:")
        gap = row["predicted_pct_points"] - row["actual_pct_points"]
        assert line.endswith(f"possessions: predicted minus actual {gap:+.2f}")
    assert not re.search(
        r"actual \d|predicted \d|from \d+\.\d+ to|Win chances under", replaced.printed
    )


def test_a_pass_goes_through_to_the_text_and_the_figures(done: Any, passing: Any) -> None:
    numbers, text, test = passing.numbers, passing.printed, passing.numbers["real_game_test"]
    assert test["passed"] is True and test["possessions"] == 51 * 40
    assert test["average_gap_pct_points"] <= 1.25 and abs(test["trailing_bias_pct_points"]) <= 1.25
    for section in set(numbers) - {"real_game_test"}:
        assert numbers[section] == done.numbers[section], section

    assert "the solver passed" in text and "failed" not in text
    assert "changes between rule sets only" not in text
    for deficit, row in test["short_deficits"].items():
        start = "tied" if deficit == "0" else f"trailing by {deficit}"
        line = _line(text, f"{start}, 40 possessions:")
        shares = (f"{row[f'{side}_pct_points']:.2f}" for side in ("predicted", "actual"))
        assert line.endswith("predicted {}, actual {}".format(*shares))
    row = numbers["main_result"]["trailing"]
    levels = f"from {row['A_pct_points']:.2f} to {row['B_pct_points']:.2f}"
    assert _line(text, "only a trailing defense fouls").endswith(levels)
    section = _section(text, "Win chances under A")
    levels_by_row = re.findall(r"^ +(\d+) +(\d+)  (\S+) (\S+)$", section, re.M)
    assert levels_by_row == [
        (s, d, *(f"{row['trailing'][f'{name}_pct_points']:.2f}" for name in "AB"))
        for s, rows in numbers["table"].items()
        for d, row in rows.items()
    ]
    shares = numbers["possession_endings"]["shares"]["B"].items()
    assert _line(text, "B: ") == "B: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in shares)

    cells = passing.named("solver_check_figure")[0].given["test"]
    assert cells.passed and cells.n.tolist() == [40] * 51
    for name in ("solver-check", "comeback-gain"):
        path = passing.folder / "out" / f"{name}.webp"
        assert path.is_file() and text.index("Main result") < text.index(str(path))


def _line(text: str, start: str) -> str:
    """The one line of ``text`` that starts with ``start``, without its indent."""
    (found,) = [row.strip() for row in text.splitlines() if row.strip().startswith(start)]
    return found


LEVEL = re.compile(r"(A|B|[CD]_\w+|predicted|actual|simulated)_pct_points")


def _raise_levels(value: Any) -> Any:
    """The numbers with 5,000 added to every win chance, which leaves their differences alone."""

    def lift(inner: Any) -> Any:
        if isinstance(inner, dict):
            return {key: lift(v) for key, v in inner.items()}
        return inner if inner is None else inner + 5000

    if isinstance(value, dict):
        return {k: lift(v) if LEVEL.fullmatch(k) else _raise_levels(v) for k, v in value.items()}
    return [_raise_levels(v) for v in value] if isinstance(value, list) else value


ENDINGS = ("2", "3", "4", "5", "6", "foul", "turnover", "none")


def test_a_failed_test_prints_changes_and_no_level(solver: ModuleType, done: Any) -> None:
    texts, levels = {}, {}
    for passed in (False, True):
        numbers = _raise_levels(json.loads(done.text))
        numbers["real_game_test"]["passed"] = passed
        endings = numbers["possession_endings"]
        endings["shares"] = {  # 5,000% more of every ending in every rule set
            name: {kind: 50 + shares.get(kind, 0) for kind in ENDINGS}
            for name, shares in endings["shares"].items()
        }
        texts[passed] = solver.describe(numbers)
        levels[passed] = re.findall(r"\b5\d{3}\.\d+", texts[passed])
    # Main result under two foul rules, 36 rows of the table, the short deficits that had games,
    # and eight endings in eight rule sets.
    short = done.numbers["real_game_test"]["short_deficits"].values()
    assert len(levels[True]) == 2 * (2 + 36 + sum(row["possessions"] > 0 for row in short)) + 64
    assert levels[False] == []
    main = done.numbers["main_result"]["trailing"]["change_pct_points"]
    assert all(f"{main:+.2f}" in text for text in texts.values())
    assert "failed" in texts[False] and "changes between rule sets only" in texts[False]
    assert "passed" in texts[True] and "failed" not in texts[True]


def test_a_failed_test_prints_how_each_ending_changes_from_today(
    solver: ModuleType, done: Any
) -> None:
    numbers = json.loads(done.text)
    shares = numbers["possession_endings"]["shares"]
    sections = {}
    for passed in (False, True):
        numbers["real_game_test"]["passed"] = passed
        (sections[passed],) = [
            part for part in solver.describe(numbers).split("\n\n") if "first possession" in part
        ]
    heading, *lines = sections[False].splitlines()
    assert "from A" in heading and "percentage points" in heading and "20000" in heading
    assert "%" not in sections[False]
    want = []
    for name, of_set in shares.items():
        if name == "A":
            continue
        changes = (f"{k} {100 * (v - shares['A'].get(k, 0)):+.1f}" for k, v in of_set.items())
        want.append(f"  {name.replace('_', ' ')}: {', '.join(changes)}")
    assert lines == want and len(want) == 7
    assert sum(100 * (v - shares["A"].get(k, 0)) for k, v in shares["B"].items()) == (
        pytest.approx(0, abs=1e-5)
    )
    for name, of_set in shares.items():  # after a pass, the levels
        levels = ", ".join(f"{kind} {100 * share:.1f}%" for kind, share in of_set.items())
        assert f"  {name.replace('_', ' ')}: {levels}" in sections[True].splitlines()


# --- the main result, worked out again from the rates in the numbers file -------------------


def _moved(rate: float, move: float) -> float:
    odds = rate / (1 - rate) * math.exp(move)
    return odds / (1 + odds)


def _zones(
    numbers: Any,
    rule_set: str,
    *,
    scenario: str = "central",
    a2: float | None = None,
    a3: float | None = None,
    multiple: float = 1.0,
    moved: bool = True,
    four_points: int = 4,
    rates: Any = None,
    moves: Any = None,
    four: float | None = None,
) -> list[Zone]:
    """The zones of a rule set, written out field by field from the amendment's text."""
    r = rates or numbers["rates"]
    m = moves or numbers["moves"]["log_odds"]
    a2 = numbers["tuning"]["a2"] if a2 is None else a2
    a3 = numbers["tuning"]["a3"] if a3 is None else a3
    deep = numbers["moves"]["deep_make_rates"]
    four = deep["four"]["before"] if four is None else four
    lines = [(four_points, four)]
    lines += [(p, deep[f"{n}_{scenario}"]["before"]) for p, n in ((5, "five"), (6, "six"))]
    zones = [
        Zone(2, a2, r["p2"], r["p2"], r["p2_end"], r["r2"], r["s2"]),
        Zone(3, a3, r["p3"], r["p3_must"], r["p3_end"], r["r3"], 0.0),
    ]
    for points, before in lines[: "ABCD".index(rule_set)]:
        after = [_moved(before, m[g] if moved else 0.0) for g in ("p3", "p3_must", "p3_end")]
        zones.append(Zone(points, multiple * a3, *after, r["r3"], 0.0))
    return zones


def _win(
    numbers: Any, rule_set: str, foul: str, *, seconds: int = 24, deficit: int = 4, **kw: Any
) -> float:
    """Win chance in points of a team that has just gained the ball, trailing by ``deficit``."""
    rates = LateRates(**(kw.get("rates") or numbers["rates"]))
    solution = solve(rates, _zones(numbers, rule_set, **kw), foul=foul)
    return 100 * float(solution.win[seconds, 24, 20 - deficit])


def _close(value: float | None) -> Any:
    """Equal but for the rounding of the file's rates to 8 decimals, which moves a win chance."""
    return pytest.approx(value, abs=1e-5)


def test_deep_rates_come_from_the_calibration(files: MadeUpFiles, done: Any) -> None:
    point = done.point.numbers
    deep = done.numbers["moves"]["deep_make_rates"]
    assert deep["four"]["before"] == _close(point["shooters"]["median"]["by_radius"]["33"]["rate"])
    for name, points, radius in (("five", 5, 36), ("six", 6, 40)):
        for scenario, exponent in SCENARIOS.items():
            label = f"what-if, {scenario}: {points} points from {radius} ft"
            before = point["what_if"]["median"][label]["what_if_make_rate"]
            assert deep[f"{name}_{scenario}"]["before"] == _close(before)
            base = point["shooters"]["median"]["rate_at_33_5_ft"]
            falls = [(33.5 / (radius + (i + 0.5) / 20)) ** exponent for i in range(20)]
            assert before == _close(base * float(np.mean(falls)))
    moves = done.numbers["moves"]["log_odds"]
    assert len(deep) == 7
    for row in deep.values():
        for group, move in moves.items():
            assert row[group] == _close(_moved(row["before"], move))
    truth = float(np.mean(files.truth.three_rate(33 + (np.arange(20) + 0.5) / 20)))
    assert abs(deep["four"]["before"] - truth) < 0.04


def test_the_main_result_follows_from_the_rates(done: Any) -> None:
    n, main = done.numbers, done.numbers["main_result"]
    for foul in ("trailing", "any"):
        a, b = _win(n, "A", foul), _win(n, "B", foul)
        assert main[foul]["A_pct_points"] == _close(a) and main[foul]["B_pct_points"] == _close(b)
        assert main[foul]["change_pct_points"] == _close(b - a)
    a = _win(n, "A", "trailing")
    worth_three = _win(n, "B", "trailing", four_points=3)
    assert main["worth_three"]["B_pct_points"] == _close(worth_three)
    assert main["worth_three"]["change_pct_points"] == _close(worth_three - a)
    no_move = _win(n, "B", "trailing", moved=False)
    assert main["no_move"]["B_pct_points"] == _close(no_move)
    assert main["no_move"]["change_pct_points"] == _close(no_move - a)
    for name, multiple in (("low", 0.5), ("high", 2.0)):
        row = main["deep_looks"][name]
        b = _win(n, "B", "trailing", multiple=multiple)
        assert row["multiple_of_a3"] == multiple
        assert row["looks_per_second"] == _close(multiple * n["tuning"]["a3"])
        assert row["B_pct_points"] == _close(b) and row["change_pct_points"] == _close(b - a)
    # The runs differ, so none of these could stand in for another.
    values = [row["change_pct_points"] for row in (main["trailing"], main["any"])]
    values += [main["worth_three"]["change_pct_points"], main["no_move"]["change_pct_points"]]
    values += [row["change_pct_points"] for row in main["deep_looks"].values()]
    assert len({round(v, 4) for v in values}) == 6


def test_the_range_covers_all_25_pairs_under_both_foul_rules(done: Any) -> None:
    n = done.numbers
    for foul in ("trailing", "any"):
        changes = {
            pair: _win(n, "B", foul, a2=pair[0], a3=pair[1])
            - _win(n, "A", foul, a2=pair[0], a3=pair[1])
            for pair in PAIRS
        }
        row = n["main_result"]["range_over_pairs"][foul]
        for end, pick in (("lowest", min), ("highest", max)):
            pair = pick(changes, key=lambda p: changes[p])
            assert (row[end]["a2"], row[end]["a3"]) == pair
            assert row[end]["change_pct_points"] == _close(changes[pair])


def test_the_table_follows_from_the_rates(done: Any) -> None:
    n, table = done.numbers, done.numbers["table"]
    assert list(table) == ["24", "60", "120"]
    assert all(list(rows) == [str(d) for d in range(1, 13)] for rows in table.values())
    for seconds, deficit in ((24, 1), (24, 4), (24, 12), (60, 4), (60, 7), (120, 4), (120, 11)):
        row, at = table[str(seconds)][str(deficit)], {"seconds": seconds, "deficit": deficit}
        for foul in ("trailing", "any"):
            a, b = _win(n, "A", foul, **at), _win(n, "B", foul, **at)
            assert row[foul]["A_pct_points"] == _close(a)
            assert row[foul]["B_pct_points"] == _close(b)
            assert row[foul]["change_pct_points"] == _close(b - a)
        for rule_set in "CD":
            for scenario in SCENARIOS:
                want = _win(n, rule_set, "trailing", scenario=scenario, **at)
                assert row["trailing"][f"{rule_set}_{scenario}_pct_points"] == _close(want)
        assert len(row["trailing"]) == 9 and len(row["any"]) == 3


def test_the_main_result_is_its_row_of_the_table(done: Any) -> None:
    row = done.numbers["table"]["24"]["4"]
    for foul in ("trailing", "any"):
        for key, value in done.numbers["main_result"][foul].items():
            assert row[foul][key] == value


def test_possession_endings_come_from_the_simulation(done: Any) -> None:
    n, endings = done.numbers, done.numbers["possession_endings"]
    assert (endings["seconds_left"], endings["deficit"]) == (24, 4)
    assert endings["simulated_games"] == N_GAMES
    runs = {"A": ("A", "central"), "B": ("B", "central")}
    runs |= {f"{s}_{scenario}": (s, scenario) for s in "CD" for scenario in SCENARIOS}
    assert set(endings["shares"]) == set(runs)
    # The last eight simulations made them, each from the zones of its rule set. Games played again
    # from the file's rounded rates could differ, since one draw that tips changes all that follow.
    simulated = done.named("simulate_games")
    assert len(simulated) == 2 + len(runs)
    for (name, (rule_set, scenario)), call in zip(runs.items(), simulated[2:], strict=True):
        solution = call.given["solution"]
        for zone, want in zip(solution.zones, _zones(n, rule_set, scenario=scenario), strict=True):
            assert vars(zone) == pytest.approx(vars(want), abs=1e-7), name
        assert vars(solution.rates) == pytest.approx(n["rates"], abs=1e-7)
        shares = endings["shares"][name]
        assert sum(shares.values()) == pytest.approx(1, abs=1e-6)
        assert shares == pytest.approx(dict(call.result.first_possession), abs=1e-8), name
    for call in simulated:
        assert call.given["seed"] == SEED and call.given["n_games"] == N_GAMES
        assert (call.given["seconds"], call.given["margin"]) == (24, -4)
        assert call.given["solution"].foul == "trailing"


def test_the_simulation_gap_is_simulated_minus_exact(done: Any) -> None:
    rows, main = done.numbers["checks"]["simulation"], done.numbers["main_result"]["trailing"]
    assert list(rows) == ["A", "B"]
    for rule_set, row in rows.items():
        gap = row["simulated_pct_points"] - main[f"{rule_set}_pct_points"]
        assert row["gap_pct_points"] == pytest.approx(gap, abs=1e-7) and abs(gap) <= 0.5
        assert row["gap_pct_points"] != 0


# --- the interval draws ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def drawn(solver: ModuleType, done: Any) -> list[dict[str, int]]:
    """How often each draw of the calibration's bootstrap picked each game, by game ID.

    The counts are read off the shot weights that the fits received.
    """
    (call,) = done.named("bootstrap_calibration")
    seen: list[Any] = []
    fit = AdjustedDesign.fit

    def keep_weight(self: AdjustedDesign, made: Any, **kwargs: Any) -> Any:
        if kwargs.get("weight") is not None:
            seen.append(kwargs["weight"])
        return fit(self, made, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(AdjustedDesign, "fit", keep_weight)
        solver.bootstrap_calibration(**{**call.given, "radii_ft": [25.0]})
    games = done.point.fitted.shots.game_id.tolist()
    return [dict(zip(games, w.astype(int).tolist(), strict=True)) for w in seen]


def test_interval_draws_regenerate_the_calibrations_weights(
    solver: ModuleType, done: Any, drawn: list[dict[str, int]]
) -> None:
    (call,) = done.named("bootstrap_calibration")
    assert call.given["n_boot"] == N_DRAWS and call.given["seed"] == SEED
    assert call.given["sd"] == done.point.cv.best and call.given["sd_slope"] == 0
    np.testing.assert_array_equal(call.given["cluster"], done.point.fitted.shots.game)

    weights = solver.draw_weights(len(drawn[0]), N_DRAWS)
    ids = sorted(drawn[0])
    np.testing.assert_array_equal(weights, [[draw[g] for g in ids] for draw in drawn])

    # Refitting draw 0 with the regenerated weights gives the calibration's draw 0.
    shots, design = done.point.fitted.shots, done.point.fitted.design
    place = {g: i for i, g in enumerate(ids)}
    weight = weights[0][[place[g] for g in shots.game_id.tolist()]].astype(float)
    fit = design.fit(shots.made, sd=done.point.cv.best, weight=weight)
    np.testing.assert_allclose(fit.beta, call.result.beta[0], atol=1e-7)
    np.testing.assert_allclose(fit.player_intercept, call.result.player_intercept[0], atol=1e-7)


@pytest.mark.parametrize("draw", [0, -1])
@pytest.mark.parametrize("part", ["beta", "player_intercept"])
def test_draws_with_other_weights_stop_the_run(
    draw: int, part: str, solver: ModuleType, done: Any
) -> None:
    (call,) = done.named("bootstrap_calibration")
    weights = solver.draw_weights(len(np.unique(done.point.fitted.shots.game)), N_DRAWS)
    solver.check_draws(done.point, call.result, weights)
    changed = getattr(call.result, part).copy()
    changed[draw, 1] += 1e-4
    with pytest.raises(SystemExit, match="bootstrap"):
        solver.check_draws(done.point, replace(call.result, **{part: changed}), weights)


def test_wrong_draw_weights_stop_the_run_before_2024_25_is_scored(
    solver: ModuleType, files: MadeUpFiles, setup: Callable[..., Any], tmp_path: Path
) -> None:
    right, numbers, printed = solver.draw_weights, tmp_path / "numbers.json", io.StringIO()
    with setup(files, numbers) as patch:
        patch.setattr(solver, "draw_weights", lambda *args: np.roll(right(*args), 1, axis=1))
        for name in ("real_game_test", "close_possessions", "main_result"):
            patch.setattr(solver, name, lambda *args: pytest.fail("the season was scored"))
        with contextlib.redirect_stdout(printed), pytest.raises(SystemExit, match="draw 0"):
            solver.main(
                ["--raw-dir", str(files.folder), "--out-dir", str(tmp_path), "--update-numbers"]
            )
    assert _only_progress(printed.getvalue()) and not numbers.exists()


def test_each_draw_uses_its_own_games_and_model(done: Any, drawn: list[dict[str, int]]) -> None:
    ids = done.sample.game_ids.tolist()
    (boot,) = done.named("bootstrap_calibration")
    estimates, tunings = done.named("estimate_rates"), done.named("tune_looks")
    moves = [done.named("log_odds_move")[i : i + 3] for i in range(0, 3 * (N_DRAWS + 1), 3)]
    assert len(estimates) == len(tunings) == N_DRAWS + 1
    assert len(done.named("log_odds_move")) == 3 * (N_DRAWS + 1)
    assert estimates[0].given["weight"] is None and tunings[0].given["game_weight"] is None
    assert all(call.given["weight"] is None for call in moves[0])
    fit, players = done.point.fit, done.point.fitted.player_ids.tolist()
    for b, draw in enumerate(drawn):
        weight = [draw[g] for g in ids]
        np.testing.assert_array_equal(estimates[b + 1].given["weight"], weight)
        np.testing.assert_array_equal(tunings[b + 1].given["game_weight"], weight)
        assert tunings[b + 1].given["foul"] == "trailing"
        assert tunings[b + 1].given["rates"] == estimates[b + 1].result
        own = replace(
            fit, beta=boot.result.beta[b], player_intercept=boot.result.player_intercept[b]
        )
        for call, threes in zip(moves[b + 1], done.sample.threes.values(), strict=True):
            player = [players.index(p) if p in players else -1 for p in threes.shooter_id.tolist()]
            modeled = own.predict(threes.distance_ft, threes.corner, np.array(player))
            np.testing.assert_allclose(call.given["modeled"], modeled, rtol=1e-12)
            np.testing.assert_array_equal(call.given["weight"], np.array(weight)[threes.game])


def test_intervals_come_from_the_draws(done: Any) -> None:
    n, boot = done.numbers, done.numbers["bootstrap"]
    (draws,) = [c.result for c in done.named("bootstrap_calibration")]
    estimates, tunings = done.named("estimate_rates")[1:], done.named("tune_looks")[1:]
    moves = [c.result for c in done.named("log_odds_move")[3:]]
    at_33 = int(np.flatnonzero(draws.radii_ft == 33.0)[0])
    assert draws.quantiles[0] == 0.5

    values: dict[str, list[float]] = defaultdict(list)
    for b in range(N_DRAWS):
        rates = vars(estimates[b].result)
        move = dict(zip(("p3", "p3_must", "p3_end"), moves[3 * b : 3 * b + 3], strict=True))
        of_draw = {
            "rates": rates,
            "moves": move,
            "a2": tunings[b].result.a2,
            "a3": tunings[b].result.a3,
            "four": float(draws.rate[b, 0, at_33]),
        }
        for name, value in rates.items():
            values[f"/rates/{name}"].append(value)
        for name, value in move.items():
            values[f"/moves/{name}"].append(value)
        for foul in ("trailing", "any"):
            a, b_ = (_win(n, s, foul, **of_draw) for s in "AB")
            values[f"/main_result/{foul}/A_pct_points"].append(a)
            values[f"/main_result/{foul}/B_pct_points"].append(b_)
            values[f"/main_result/{foul}/change_pct_points"].append(b_ - a)
            for seconds, deficit in ((24, 4), (24, 9), (60, 2), (120, 12)):
                at = {"seconds": seconds, "deficit": deficit, **of_draw}
                gain = _win(n, "B", foul, **at) - _win(n, "A", foul, **at)
                values[f"/table/{seconds}/{deficit}/{foul}/change_pct_points"].append(gain)
        gain = _win(n, "B", "trailing", four_points=3, **of_draw) - _win(
            n, "A", "trailing", **of_draw
        )
        values["/main_result/worth_three/change_pct_points"].append(gain)

    ends: dict[str, dict[str, float]] = defaultdict(dict)
    of_values = ("rates", "moves", "main_result", "table")
    for path, value in _leaves({k: boot[k] for k in of_values}):
        ends[path.rpartition("/")[0]][path.rpartition("/")[2]] = value
    assert len(ends) == 12 + 3 + 6 + 1 + 3 * 12 * 2
    assert set(values) <= set(ends)
    for path, of_draws in values.items():
        assert ends[path]["low"] == pytest.approx(order_percentile(of_draws, 0.025), abs=2e-6), path
        assert ends[path]["high"] == pytest.approx(order_percentile(of_draws, 0.975), abs=2e-6), (
            path
        )

    # Each estimate is the value of the section that the interval belongs to.
    point = dict(_leaves({**n, "moves": n["moves"]["log_odds"]}))
    for path, row in ends.items():
        assert set(row) == {"estimate", "low", "high"} and row["estimate"] == point[path], path
    assert ends["/rates/p2"]["low"] < ends["/rates/p2"]["high"]

    chosen = Counter((c.result.a2, c.result.a3) for c in tunings)
    assert {(r["a2"], r["a3"]): r["draws"] for r in boot["chosen_pairs"]} == chosen
    assert boot["n_draws"] == N_DRAWS == sum(r["draws"] for r in boot["chosen_pairs"])


def _outside(numbers: Any) -> dict[str, int]:
    """Rows of the table whose change from A to B lies outside its interval, by foul rule."""
    count = dict.fromkeys(("trailing", "any"), 0)
    for seconds, rows in numbers["table"].items():
        for deficit, row in rows.items():
            for foul in count:
                ends = numbers["bootstrap"]["table"][seconds][deficit][foul]["change_pct_points"]
                change = row[foul]["change_pct_points"]
                count[foul] += change < ends["low"] or change > ends["high"]
    return count


def test_changes_outside_their_intervals_are_counted_and_named(
    solver: ModuleType, done: Any
) -> None:
    numbers = json.loads(done.text)
    boot = numbers["bootstrap"]
    assert boot["table_rows_outside_interval"] == {"rows": 36, **_outside(numbers)}

    for rows in boot["table"].values():  # every change inside its interval
        for row in rows.values():
            for ends in row.values():
                value = ends["change_pct_points"]["estimate"]
                ends["change_pct_points"] |= {"low": value - 1, "high": value + 1}
    none = {"rows": 36, "trailing": 0, "any": 0}
    assert solver.rows_outside_interval(boot["table"]) == none
    for seconds, deficit, foul, end, side in (
        ("24", "3", "trailing", "low", +1),  # the interval starts above the change
        ("60", "4", "trailing", "high", -1),  # the interval ends below the change
        ("120", "12", "any", "high", -1),
        ("24", "1", "any", "low", 0),  # an end equal to the change still holds it
        ("24", "2", "any", "high", 0),
    ):
        ends = boot["table"][seconds][deficit][foul]["change_pct_points"]
        ends[end] = ends["estimate"] + side * 0.01
    some = {"rows": 36, "trailing": 2, "any": 1}
    assert solver.rows_outside_interval(boot["table"]) == some == {"rows": 36, **_outside(numbers)}
    ends = boot["table"]["60"]["7"]["trailing"]["change_pct_points"]
    ends["low"] = ends["estimate"] + 1e-10  # equal in the file, which has eight decimals
    assert solver.rows_outside_interval(boot["table"]) == some

    for passed in (False, True):
        numbers["real_game_test"]["passed"] = passed
        for count, named in ((none, []), (some, ["2 of 36", "1 of 36"])):
            boot["table_rows_outside_interval"] = count
            found = re.findall(r"^.*outside its interval.*$", solver.describe(numbers), re.M)
            assert [part for line in found for part in re.findall(r"\d+ of \d+", line)] == named
        for count in ({**none, "any": 4}, {**none, "trailing": 4}):  # one rule is enough
            boot["table_rows_outside_interval"] = count
            text = solver.describe(numbers)
            assert f"{count['trailing']} of 36 rows when a trailing defense fouls" in text
            assert f"{count['any']} of 36 when any defense may" in text


# --- stops ----------------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false")
    command = ["git", "-C", str(repo), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def _repo_with_rules(folder: Path) -> list[str]:
    """A repository with three commits; returns their hashes, oldest first."""
    _git(folder, "init", "--quiet")
    hashes = []
    for message in ("amendment", "settled", "readings"):
        _git(folder, "commit", "--quiet", "--allow-empty", "-m", message)
        hashes.append(_git(folder, "rev-parse", "HEAD"))
    return hashes


def test_unpublished_rules_stop_the_run(
    solver: ModuleType, files: MadeUpFiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes = _repo_with_rules(tmp_path)
    monkeypatch.setattr(solver, "REPO", tmp_path)
    names = dict(zip(hashes, ("the amendment", "the settled points", "the readings"), strict=True))
    monkeypatch.setattr(solver, "RULE_COMMITS", names)
    monkeypatch.setattr(solver, "verify_file", lambda *args: pytest.fail("a file was read"))
    monkeypatch.setattr(solver, "read_events", lambda path: pytest.fail("a file was read"))
    for published, missing in ((0, ["settled", "readings"]), (1, ["readings"])):
        _git(tmp_path, "update-ref", "refs/remotes/origin/main", hashes[published])
        with pytest.raises(SystemExit, match="not on origin/main") as stopped:
            _run(solver, files, tmp_path / "out", "--update-numbers")
        assert [
            n for n in ("amendment", "settled", "readings") if n in str(stopped.value)
        ] == missing
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", hashes[2])
    solver.check_rules_are_public()


@pytest.mark.parametrize("kind", ["no repository", "no remote", "inside another repository"])
def test_an_archive_gets_a_note_and_runs(
    kind: str,
    solver: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = tmp_path / "hoopopt"
    folder.mkdir()
    if kind == "no remote":
        _repo_with_rules(folder)
    if kind == "inside another repository":
        _git(tmp_path, "update-ref", "refs/remotes/origin/main", _repo_with_rules(tmp_path)[0])
    monkeypatch.setattr(solver, "REPO", folder)
    solver.check_rules_are_public()
    assert "note:" in capsys.readouterr().out


def test_the_rule_commits_are_in_the_history_and_touch_the_rules(solver: ModuleType) -> None:
    claimed = {
        "7fe42ac6f1d085e6e7888788a11d8b73b47631ca": PREREGISTRATION,
        "19e3addac5a20b2e8b6710345e7a3638b53ca110": PREREGISTRATION,
        "c994e11bfa61145a72d2196806bd7a605d824b75": PLAN,
        "3ebd4d96e005c772b83b163a5818e2df9ae89d9e": PREREGISTRATION,
        "bd12037784211241cf6c618c8014790f8e52ab17": PREREGISTRATION,
    }
    assert solver.RULE_COMMITS == {
        "7fe42ac6f1d085e6e7888788a11d8b73b47631ca": "Amendment 2",
        "19e3addac5a20b2e8b6710345e7a3638b53ca110": "settled after the layout check",
        "c994e11bfa61145a72d2196806bd7a605d824b75": "the plan's readings",
        "3ebd4d96e005c772b83b163a5818e2df9ae89d9e": "what made-up games showed",
        "bd12037784211241cf6c618c8014790f8e52ab17": "foul codes and the effect of k",
    }
    assert set(solver.RULE_COMMITS) == set(claimed)
    try:
        shallow = _git(REPO_ROOT, "rev-parse", "--is-shallow-repository")
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    if shallow == "true":
        pytest.skip("a shallow clone has no history")
    for commit, path in claimed.items():
        _git(REPO_ROOT, "merge-base", "--is-ancestor", commit, "HEAD")
        changed = _git(REPO_ROOT, "show", "--name-only", "--format=", commit).splitlines()
        assert path in changed, commit


@pytest.mark.parametrize("source", ["shotdetail", "pbpstats", "nbastats"])
def test_missing_and_changed_files_stop_the_run_before_any_is_read(
    source: str, solver: ModuleType, files: MadeUpFiles, setup: Callable[..., Any], tmp_path: Path
) -> None:
    assert len(solver.PINS) == 15
    name = f"{source}_2022.tar.xz"
    partial = tmp_path / "partial"
    shutil.copytree(files.folder, partial)
    (partial / "shufinskiy" / name).unlink()
    changed = replace(files, sha256={**files.sha256, name: "0" * 64})
    for made_up, error in (
        (replace(files, folder=partial), SystemExit),
        (changed, ProvenanceError),
    ):
        with setup(made_up, tmp_path / "numbers.json") as patch:
            for reader in ("read_possessions", "read_events", "read_shots", "load_fit_shots"):
                patch.setattr(solver, reader, lambda *args: pytest.fail("a file was read"))
            with pytest.raises(error, match=name):
                _run(solver, made_up, tmp_path / "out", "--update-numbers")


@pytest.mark.parametrize(
    ("key", "value"), [("teams_unknown", 1), ("clock_backward", 2), ("margin_agreement", 0.98)]
)
@pytest.mark.parametrize("season", [0, 4])
def test_a_layout_that_fails_stops_the_run(
    key: str,
    value: float,
    season: int,
    solver: ModuleType,
    files: MadeUpFiles,
    setup: Callable[..., Any],
    tmp_path: Path,
) -> None:
    layouts = []
    layout = solver.first_quarter_layout

    def broken(possessions: Any, events: Any) -> Any:
        layouts.append(layout(possessions, events))
        return layouts[-1] | ({key: value} if len(layouts) == season + 1 else {})

    with setup(files, tmp_path / "numbers.json") as patch:
        patch.setattr(solver, "first_quarter_layout", broken)
        patch.setattr(solver, "load_fit_shots", lambda raw_dir: pytest.fail("shots were read"))
        with pytest.raises(SystemExit, match=f"layout.*{START_YEARS[season]}.*{key}"):
            _run(solver, files, tmp_path / "out", "--update-numbers")


def _with_win(solution: Any, change: float) -> Any:
    return replace(solution, win=solution.win + change)


def test_a_wrong_last_shot_stops_the_run(
    solver: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = solver.check_last_shot()
    assert {p: (r["make_rate"], r["win_chance_pct_points"]) for p, r in rows.items()} == {
        4: (0.24, pytest.approx(12)),
        5: (0.18, pytest.approx(18)),
        6: (0.12, pytest.approx(12)),
    }
    for points in (4, 5, 6):
        with monkeypatch.context() as patch:
            patch.setattr(
                solver,
                "solve",
                lambda rates, zones, foul, points=points: _with_win(
                    solve(rates, zones, foul=foul), 1e-9 * (zones[-1].points == points)
                ),
            )
            with pytest.raises(SystemExit, match=f"last shot.*{points} points"):
                solver.check_last_shot()


def test_a_line_that_is_never_used_must_change_nothing(
    solver: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    rates = solver.MADE_UP_RATES
    assert solver.check_no_line(rates, a2=0.06, a3=0.04, where="made-up rates") == 0.0
    for foul in ("trailing", "any"):
        seen = []

        def off(rates: Any, zones: Any, *, foul: str, at: str = foul, seen: Any = seen) -> Any:
            seen.append(len(zones))
            solution = solve(rates, zones, foul=foul)
            return _with_win(solution, 1e-12 * (len(zones) == 3 and foul == at))

        with monkeypatch.context() as patch:
            patch.setattr(solver, "solve", off)
            with pytest.raises(SystemExit, match="no line.*made-up rates"):
                solver.check_no_line(rates, a2=0.06, a3=0.04, where="made-up rates")
        assert 3 in seen


def test_the_no_line_check_runs_on_made_up_and_measured_rates(
    solver: ModuleType, done: Any
) -> None:
    idle = [
        c.given["rates"]
        for c in done.named("solve")
        if len(c.given["zones"]) == 3 and c.given["zones"][2].look == 0
    ]
    measured = done.named("estimate_rates")[0].result
    assert idle == [solver.MADE_UP_RATES] * 2 + [measured] * 2
    assert done.numbers["checks"]["no_line_change_pct_points"] == {
        "made_up_rates": 0.0,
        "measured_rates": 0.0,
    }


def test_a_changed_calibration_stops_the_run(
    solver: ModuleType,
    files: MadeUpFiles,
    setup: Callable[..., Any],
    pinned_calibration: Path,
    tmp_path: Path,
) -> None:
    pinned = json.loads(pinned_calibration.read_text())
    rate = pinned["point_estimates"]["shooters"]["median"]["by_radius"]["33"]["rate"]
    pinned["point_estimates"]["shooters"]["median"]["by_radius"]["33"]["rate"] += 1e-5
    wrong = tmp_path / "part2_numbers.json"
    wrong.write_text(json.dumps(pinned))
    with setup(files, tmp_path / "numbers.json") as patch:
        patch.setattr(solver, "CALIBRATION_NUMBERS", wrong)
        patch.setattr(solver, "late_sample", lambda *args: pytest.fail("late shots were read"))
        with pytest.raises(SystemExit, match=r"CHECK FAILED.*median/by_radius/33/rate") as stopped:
            _run(solver, files, tmp_path / "out", "--update-numbers")
    assert "1e-05" in str(stopped.value) and f"{rate:.4f}"[1:] not in str(stopped.value)


def test_the_calibration_and_the_events_must_hold_the_same_games(
    solver: ModuleType, done: Any
) -> None:
    places = solver.game_places(done.point, done.sample)
    shots = done.point.fitted.shots
    ids = np.unique(shots.game_id)
    np.testing.assert_array_equal(ids[places], done.sample.game_ids)
    fewer = replace(done.sample, game_ids=done.sample.game_ids[:-1])
    more = replace(done.sample, game_ids=np.append(done.sample.game_ids, "nba:0022399999"))
    for sample in (fewer, more):
        with pytest.raises(SystemExit, match="1 game"):
            solver.game_places(done.point, sample)

    # The places follow the IDs when the sample lists its games in another order.
    order = np.random.default_rng(1).permutation(len(ids))
    shuffled = replace(done.sample, game_ids=done.sample.game_ids[order])
    np.testing.assert_array_equal(solver.game_places(done.point, shuffled), places[order])


def test_a_failed_check_stops_before_any_result(
    solver: ModuleType, files: MadeUpFiles, setup: Callable[..., Any], tmp_path: Path
) -> None:
    for rule_set, zones in (("A", 2), ("B", 3)):

        def off(solution: Any, *, zones: int = zones, **kwargs: Any) -> Any:
            games = simulate_games(solution, **kwargs)
            wrong = 0.02 * (len(solution.zones) == zones)
            return replace(games, win_chance=games.win_chance + wrong)

        numbers, printed = tmp_path / "numbers.json", io.StringIO()
        with setup(files, numbers) as patch:
            patch.setattr(solver, "simulate_games", off)
            patch.setattr(
                solver, "real_game_test", lambda *args: pytest.fail("the season was scored")
            )
            with (
                contextlib.redirect_stdout(printed),
                pytest.raises(SystemExit, match=f"simulated games.*rule set {rule_set}") as stopped,
            ):
                solver.main(
                    ["--raw-dir", str(files.folder), "--out-dir", str(tmp_path), "--update-numbers"]
                )
        assert _only_progress(printed.getvalue()) and printed.getvalue()
        assert not numbers.exists() and not list(tmp_path.glob("*.webp"))
        # The message gives the size of the gap and the limit, and nothing else.
        found = [float(v) for v in re.findall(r"\d+\.\d+", str(stopped.value))]
        assert len(found) == 2 and 1.0 < found[0] < 3.0 and found[1] == 0.5


def test_the_steps_run_in_order(done: Any) -> None:
    names = [c.name for c in done.calls]
    in_order = (
        "verify_file",
        "first_quarter_layout",
        "load_fit_shots",
        "point_estimates",
        "late_sample",
        "tune_looks",
        "simulate_games",
        "bootstrap_calibration",
        "close_possessions",
        "write_numbers",
        "describe",
        "solver_check_figure",
    )
    first = [names.index(name) for name in in_order]
    assert first == sorted(first)
    checks = (
        "check_rules_are_public",
        "check_last_shot",
        "check_no_line",
        "check_assumptions",
        "check_calibration",
        "check_training_only",
        "game_places",
        "check_simulation",
        "check_draws",
        "close_possessions",
    )
    ran = [names.index(name) for name in checks]
    assert ran == sorted(ran)
    assert names.count("verify_file") == 15
    last_layout = len(names) - 1 - names[::-1].index("first_quarter_layout")
    assert names.index("solve") > last_layout  # step 3, on made-up rates
    assert names.index("solve") < names.index("load_fit_shots")

    # 2024-25 is read once for its first quarters and once after every check.
    for reader in ("read_possessions", "read_events"):
        of_test = [
            i
            for i, c in enumerate(done.calls)
            if c.name == reader and "2024" in str(c.given["path"])
        ]
        assert len(of_test) == 2
        assert of_test[0] < last_layout and names.index("check_draws") < of_test[1]
    assert [str(p)[-11:-7] for c in done.named("read_shots") for p in c.given["paths"]] == [
        "2020",
        "2021",
        "2022",
        "2023",
    ]
    for c in done.named("first_quarter_layout"):
        assert c.result["possessions"] > 0


# --- the numbers file and the output --------------------------------------------------------


def test_numbers_file_round_trip(
    solver: ModuleType, files: MadeUpFiles, setup: Callable[..., Any], done: Any, tmp_path: Path
) -> None:
    pinned = tmp_path / "numbers.json"
    pinned.write_text(done.text)
    with setup(files, pinned) as patch:
        # Two other tests make a second whole run and compare its numbers with this one's.
        patch.setattr(solver, "run_all", lambda *args: done.results)
        assert "match" in _run(solver, files, tmp_path / "out")
        assert pinned.read_text() == done.text
        shutil.rmtree(tmp_path / "out")
        paths = [p for p, v in _leaves(done.numbers) if isinstance(v, float)]
        for path in (
            "/bootstrap/table/60/3/any/change_pct_points/high",
            "/real_game_test/cells/7/predicted_pct_points",
            "/main_result/trailing/change_pct_points",
        ):
            assert path in paths
            wrong = json.loads(done.text)
            *parents, last = path.strip("/").split("/")
            at = wrong
            for key in parents:
                at = at[int(key)] if isinstance(at, list) else at[key]
            value = at[last]
            at[last] += 0.001
            pinned.write_text(json.dumps(wrong))
            with pytest.raises(SystemExit, match=f"CHECK FAILED.*{path[1:]}") as stopped:
                _run(solver, files, tmp_path / "out")
            assert "0.001" in str(stopped.value) and f"{value:.3f}" not in str(stopped.value)
            assert not (tmp_path / "out").exists()  # no figure from numbers that do not match
        rates, test = done.numbers["rates"], done.numbers["real_game_test"]
        for change, message in (
            ({"extra": 1}, "keys differ"),
            ({"table": {}}, "keys differ"),
            ({"rates": {**rates, "k": rates["k"] + 1}}, "rates/k: the difference is 1"),
            ({"rates": {**rates, "k": float(rates["k"])}}, "rates/k: the values differ in type"),
            (
                {"real_game_test": {**test, "passed": not test["passed"]}},
                "passed: the values differ",
            ),
            ({"rates": 3}, "rates: the values differ in type"),
        ):
            pinned.write_text(json.dumps(json.loads(done.text) | change))
            with pytest.raises(SystemExit, match=f"CHECK FAILED.*{message}") as stopped:
                _run(solver, files, tmp_path / "out")
            assert "expected" not in str(stopped.value)


def test_fewer_draws_skip_the_intervals_and_say_so(
    solver: ModuleType, files: MadeUpFiles, setup: Callable[..., Any], done: Any, tmp_path: Path
) -> None:
    pinned, fewer = tmp_path / "numbers.json", ("--n-draws", "2")
    pinned.write_text(done.text)
    measure = solver.measure

    def better_fours(*args: Any) -> Any:
        own, tuned = measure(*args)
        if len(args) < 6:  # the full data, which no weight goes with
            return own, tuned
        return replace(own, deep=replace(own.deep, four=0.95)), tuned

    with setup(files, pinned) as patch:
        # Every draw makes nearly all its fours, so the change lies below its interval in every row
        # in which the leading team may not foul to stop them.
        patch.setattr(solver, "measure", better_fours)
        calls = _spy(solver, patch)
        printed = _run(solver, files, tmp_path / "out", *fewer)
        (results,) = [c.result for c in calls if c.name == "run_all"]
        patch.setattr(solver, "run_all", lambda *args: results)
        assert "skipped the pinned intervals" in printed and "2 draws" in printed
        # The text says so, and the figure shows the curves outside their bands.
        assert _outside(results.numbers)["trailing"] == 36
        assert "outside its interval in 36 of 36 rows when a trailing defense fouls" in printed
        assert "comeback-gain.webp" in printed
        wrong = json.loads(done.text)
        wrong["tuning"]["log_loss"][3]["log_loss"] += 0.001
        pinned.write_text(json.dumps(wrong))
        with pytest.raises(SystemExit, match="CHECK FAILED.*tuning/log_loss/3"):
            _run(solver, files, tmp_path / "out", *fewer)
    assert "skipped" not in done.printed


def test_results_print_only_after_they_are_saved_or_checked(
    solver: ModuleType, files: MadeUpFiles, setup: Callable[..., Any], done: Any, tmp_path: Path
) -> None:
    before, _, after = done.printed.partition("\nwrote numbers.json\n")
    assert _only_progress(before.strip("\n")) and len(before.splitlines()) >= 6
    assert "Main result" in after and after.index("Main result") < after.index(".webp")

    pinned, printed = tmp_path / "numbers.json", io.StringIO()
    wrong = json.loads(done.text)
    wrong["bootstrap"]["rates"]["ft"]["low"] += 0.1
    with setup(files, pinned) as patch:
        patch.setattr(solver, "run_all", lambda *args: done.results)
        pinned.write_text(done.text)
        text = _run(solver, files, tmp_path / "out")
        assert text.index("values match") < text.index("Main result") < text.index(".webp")
        pinned.write_text(json.dumps(wrong))
        with contextlib.redirect_stdout(printed), pytest.raises(SystemExit, match="CHECK FAILED"):
            solver.main(["--raw-dir", str(files.folder), "--out-dir", str(tmp_path / "none")])
        assert _only_progress(printed.getvalue()) and not (tmp_path / "none").exists()

        def fail(*args: Any) -> None:
            raise ValueError("a figure failed")

        patch.setattr(solver, "render", fail)
        pinned.unlink()
        with pytest.raises(ValueError, match="a figure failed"):
            _run(solver, files, tmp_path / "out", "--update-numbers")
        assert pinned.read_text() == done.text  # saved before the figures


def test_the_run_refuses_to_start_without_a_numbers_file_or_all_draws(
    solver: ModuleType, files: MadeUpFiles, setup: Callable[..., Any], tmp_path: Path
) -> None:
    assert (solver.N_DRAWS, solver.N_GAMES, solver.SEED) == (200, 100_000, SEED)
    with setup(files, tmp_path / "numbers.json") as patch:
        patch.setattr(solver, "find_files", lambda raw_dir: pytest.fail("work began"))
        with pytest.raises(SystemExit, match="--update-numbers"):
            _run(solver, files, tmp_path)
        with pytest.raises(SystemExit, match=f"needs {N_DRAWS} draws"):
            _run(solver, files, tmp_path, "--update-numbers", "--n-draws", "3")
        patch.setattr(solver, "read_assumptions", lambda path: pytest.fail("work began"))
        (tmp_path / "numbers.json").write_text("{}")
        for draws in ("0", "-1"):
            for flags in ((), ("--update-numbers",)):
                with pytest.raises(SystemExit, match="--n-draws must be at least 1"):
                    _run(solver, files, tmp_path, "--n-draws", draws, *flags)


def test_every_number_is_finite_and_percentages_are_marked(done: Any) -> None:
    empty = {p for p, v in _leaves(done.numbers) if v is None}
    without_games = r"/real_game_test/(cells|short_deficits)/\d+/\w+_pct_points"
    assert all(re.fullmatch(without_games, p) for p in empty)
    for path, value in _leaves(done.numbers):
        if isinstance(value, float):
            assert math.isfinite(value), path
            if value > 1 and not path.startswith("/settings"):
                assert "_pct_points" in path or path.startswith("/bootstrap/rates/k"), path


def test_the_settings_are_those_of_the_amendment(done: Any) -> None:
    settings = done.numbers["settings"]
    assert settings["train_seasons"] == TRAIN_SEASONS and settings["test_season"] == "2024-25"
    assert settings["seed"] == SEED and settings["simulated_games"] == N_GAMES
    assert settings["lines_ft"] == {"4": 33.0, "5": 36.0, "6": 40.0}
    assert settings["look_grid"] == [0.02, 0.04, 0.06, 0.08, 0.12]
    assert settings["main_state"] == {"seconds_left": 24, "deficit": 4, "shot_clock": 24}
    assert settings["assumptions"] == {
        "deep_look_multiple_of_a3": {"value": 1, "low": 0.5, "high": 2},
        "last_shot_clock_second_rates": {"value": "end_of_game"},
        "tie_at_zero_win_chance": {"value": 0.5},
        "what_if_exponents": SCENARIOS,
    }


def test_the_printed_results_are_those_of_the_file(passing: Any) -> None:
    numbers, text = passing.numbers, passing.printed
    main, boot = numbers["main_result"], numbers["bootstrap"]["main_result"]

    def line(start: str) -> str:
        return _line(text, start)

    def change(row: Any, ends: Any = None) -> str:
        text = f"{row['change_pct_points']:+.2f}"
        if ends is None:
            return text
        low, high = (ends["change_pct_points"][end] for end in ("low", "high"))
        return f"{text} [{low:+.2f}, {high:+.2f}]"

    for label, name in (("only a trailing defense", "trailing"), ("any defense", "any")):
        assert change(main[name], boot[name]) in line(label)
        for key in ("A_pct_points", "B_pct_points"):
            assert f"{main[name][key]:.2f}" in line(label)
    assert change(main["worth_three"], boot["worth_three"]) in line("new look worth three")
    assert change(main["no_move"]) in line("no late-game move, an optimistic case:")
    for end, multiple in (("low", "0.5"), ("high", "2")):
        assert change(main["deep_looks"][end]) in line(f"deep looks at {multiple} times")
    for name in ("trailing", "any"):
        for end in ("lowest", "highest"):
            assert change(main["range_over_pairs"][name][end]) in line("over all 25 pairs, " + name)
    for name, value in numbers["rates"].items():
        shown = f"{value:g}" if name == "k" else f"{value:.4f}"
        assert shown in line(f"{name}:")

    def table_row(heading: str) -> str:
        rows = _section(text, heading).splitlines()
        (found,) = [row for row in rows if re.match(r" +60 +3 ", row)]
        return found

    row, ends = numbers["table"]["60"]["3"], numbers["bootstrap"]["table"]["60"]["3"]
    shown = table_row("Change from A to B").split("]")
    assert change(row["trailing"], ends["trailing"])[:-1] in shown[0]
    assert change(row["any"], ends["any"])[:-1] in shown[1]
    r = row["trailing"]
    cells = re.findall(r"[+-]\d+\.\d\d", table_row("Change from A to C and D"))
    want = [
        r[f"{s}_{scenario}_pct_points"] - r["A_pct_points"] for s in "CD" for scenario in SCENARIOS
    ]
    assert cells == [f"{value:+.2f}" for value in want]
    assert f"{r['A_pct_points']:.2f} {r['B_pct_points']:.2f}" in table_row(
        "Win chances under A and B"
    )
    test = numbers["real_game_test"]
    assert f"{test['average_gap_pct_points']:.2f}" in text
    assert f"{test['trailing_bias_pct_points']:+.2f}" in text


def _section(text: str, start: str) -> str:
    """The one part of ``text`` between blank lines that starts with ``start``."""
    (found,) = [part for part in text.split("\n\n") if part.startswith(start)]
    return found


DROPPED = {
    "events_without_shot": "field goals within 8 points without a row in the shot file",
    "shots_without_event": "shots without a field goal in the event file",
    "misses_without_rebound": "misses within 8 points without a rebound by a known team",
    "rebounds_at_zero": "misses within 8 points rebounded at a recorded 0 s",
    "free_throws_without_foul": 'free throws "1 of 2" within 8 points without a foul behind them',
    "attempts_without_team": "shots and free throws without a known team",
    "makes_with_wrong_score": "makes after which the recorded score is wrong",
    "possessions_with_two_records": "possessions with two records",
    "games_without_possessions": "games without possessions",
    "games_without_winner": "games without a recorded winner",
}


@pytest.mark.parametrize("run", ["passing", "replaced"])
def test_the_text_gives_every_count_of_the_training_files(
    run: str, request: pytest.FixtureRequest
) -> None:
    of_run = request.getfixturevalue(run)
    sample, text = of_run.numbers["sample"], of_run.printed
    heading, *lines = _section(text, "What the training files").splitlines()
    assert "120 s or less left in the fourth quarter" in heading
    dropped, out_of = sample["dropped"], sample["dropped_out_of"]
    assert list(dropped) == list(DROPPED)
    assert lines[: len(DROPPED)] == [
        f"  {label}: {dropped[name]} of {out_of[name]}" for name, label in DROPPED.items()
    ]
    trips = sample["trips_by_foul_code"]
    total, codes, what = lines[len(DROPPED) : len(DROPPED) + 3]
    assert "by the code of the foul behind them" in total
    assert total.endswith(f": {sum(trips.values())} in all")
    assert codes.strip() == ", ".join(
        f"{'no foul' if code == 'none' else f'code {code}'}: {n}" for code, n in trips.items()
    )
    assert "2 is a shooting foul" in what and "1 and 28 are personal fouls" in what
    late = sample["calibration_threes"]
    (calibration,) = lines[len(DROPPED) + 3 :]
    for part, whole in (
        ("fitted_late", "fitted"),
        ("fitted_32_to_34_ft_late", "fitted_32_to_34_ft"),
    ):
        share = 100 * late[part] / late[whole]
        assert f"{late[part]} of {late[whole]} ({share:.1f}%)" in calibration
    # The one count of 2024-25 stands with the test on real games.
    held = of_run.numbers["real_game_test"]["games_without_winner"]
    test = _section(text, "Test on real games, 2024-25")
    assert f"  games without a recorded winner: {held}" in test.splitlines()


def test_the_text_says_which_pairs_the_draws_chose(solver: ModuleType, done: Any) -> None:
    numbers = json.loads(done.text)
    numbers["bootstrap"]["chosen_pairs"] = [
        {"a2": 0.02, "a3": 0.12, "draws": 2},
        {"a2": 0.06, "a3": 0.04, "draws": 5},
        {"a2": 0.08, "a3": 0.04, "draws": 1},
    ]
    losses = [row["log_loss"] for row in numbers["tuning"]["log_loss"]]
    for a2, a3, ends in (
        (0.06, 0.04, []),
        (0.02, 0.06, ["a2 is the smallest"]),
        (0.04, 0.12, ["a3 is the largest"]),
        (0.12, 0.02, ["a2 is the largest", "a3 is the smallest"]),
    ):
        numbers["tuning"] |= {"a2": a2, "a3": a3}
        text = solver.describe(numbers)
        assert f"{min(losses):.5f} nats" in _line(
            text, f"Looks per second: {a2:g} at a two, {a3:g}"
        )
        assert f"{max(losses):.5f} nats" in _line(text, "The highest log loss")
        pairs = _line(text, "Pairs that the draws chose")
        assert pairs.endswith("0.06 and 0.04 in 5 draws, 0.02 and 0.12 in 2, 0.08 and 0.04 in 1")
        assert re.findall(r"The tuned (a\d is the \w+)", text) == ends


@pytest.mark.parametrize("run", ["passing", "replaced"])
def test_the_text_and_the_file_say_signs_and_units(
    run: str, solver: ModuleType, request: pytest.FixtureRequest
) -> None:
    of_run = request.getfixturevalue(run)
    text, checks = of_run.printed, of_run.numbers["checks"]["simulation"]
    for where in (" ".join(solver.__doc__.split()), of_run.numbers["_about"], text):
        for words in ("predicted minus", "simulated minus exact", "nats"):
            assert words in where.lower(), words
    simulated = _line(text, "Simulated minus exact win chance")
    for rule_set, row in checks.items():
        gap, error = row["gap_pct_points"], row["standard_error_pct_points"]
        assert f"{rule_set} {gap:+.2f} (standard error {error:.2f})" in simulated
    heading = _section(text, "Test on real games").splitlines()[0]
    assert "predicted minus the actual win share" in heading and "points" in heading
    # C and D: the rates behind them are assumed, and nothing gives them an interval.
    table = _section(text, "Change from A to C and D").splitlines()
    assert "assumed" in table[1] and "no intervals" in table[1] and "[" not in "".join(table)


# --- the assumptions file -------------------------------------------------------------------


def _assumptions(tmp_path: Path, edit: Callable[[str], str]) -> Path:
    text = (REPO_ROOT / "configs" / "endgame" / "assumptions.yaml").read_text()
    changed = edit(text)
    assert changed != text
    path = tmp_path / f"assumptions-{len(list(tmp_path.iterdir()))}.yaml"
    path.write_text(changed)
    return path


def test_assumptions_file_rejects_unknown_keys(solver: ModuleType, tmp_path: Path) -> None:
    read = solver.read_assumptions(solver.ASSUMPTIONS)
    assert read["what_if_exponents"] == SCENARIOS

    def edited(old: str, new: str) -> Path:
        return _assumptions(tmp_path, lambda text: text.replace(old, new, 1))

    for path, message in (
        (edited("tie_at_zero", "extra: 1\ntie_at_zero"), "extra"),
        (edited("  low: 0.5\n", "  low: 0.5\n  lower: 0.1\n"), "lower"),
        (edited("  low: 0.5\n", ""), "low"),
        (edited("tie_at_zero_win_chance", "tie"), "tie"),
        (edited("  high: 2\n", "  high: two\n"), "high"),
        (edited("  high: 2\n", "  high: true\n"), "high"),
        (edited("  high: 2\n", "  high: .inf\n"), "high"),
        (edited("  high: 2\n", "  high: 0\n"), "high"),
        (edited("value: end_of_game", "value: 3"), "last_shot_clock_second_rates"),
        (edited("assumption: true", "assumption: false"), "assumption"),
        (edited("  assumption: true\n", ""), "assumption"),
        (edited("note: A tie at 0 s left", "note: # A tie at 0 s left"), "note"),
        (edited("  low: 0.5\n", "  low: 0.5\n  low: 0.7\n"), "twice"),
        (_assumptions(tmp_path, lambda text: "- 1\n"), "mapping"),
    ):
        with pytest.raises(SystemExit, match=message):
            solver.read_assumptions(path)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("value: end_of_game", "value: regular", "last_shot_clock_second_rates"),
        ("value: 0.5", "value: 0.6", "tie_at_zero_win_chance"),
        ("central: 2", "central: 3", "what_if_exponents"),
    ],
)
def test_assumptions_that_the_package_does_not_make_stop_the_run(
    old: str, new: str, message: str, solver: ModuleType, tmp_path: Path
) -> None:
    solver.check_assumptions(solver.read_assumptions(solver.ASSUMPTIONS))
    changed = solver.read_assumptions(_assumptions(tmp_path, lambda t: t.replace(old, new, 1)))
    with pytest.raises(SystemExit, match=message):
        solver.check_assumptions(changed)


def test_a_solver_with_other_assumptions_stops_the_run(
    solver: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    assumptions = solver.read_assumptions(solver.ASSUMPTIONS)

    def regular_rates(rates: Any, zones: Any, *, foul: str) -> Any:
        return solve(rates, [replace(z, rate_end=z.rate) for z in zones], foul=foul)

    monkeypatch.setattr(solver, "solve", regular_rates)
    with pytest.raises(SystemExit, match="last_shot_clock_second_rates"):
        solver.check_assumptions(assumptions)


def test_a_run_stops_on_an_assumption_the_package_does_not_make(
    solver: ModuleType, files: MadeUpFiles, setup: Callable[..., Any], tmp_path: Path
) -> None:
    changed = _assumptions(tmp_path, lambda text: text.replace("value: 0.5", "value: 0.6", 1))
    with setup(files, tmp_path / "numbers.json") as patch:
        patch.setattr(solver, "ASSUMPTIONS", changed)
        patch.setattr(solver, "load_fit_shots", lambda raw_dir: pytest.fail("shots were read"))
        with pytest.raises(SystemExit, match="tie_at_zero_win_chance"):
            _run(solver, files, tmp_path / "out", "--update-numbers")


def test_the_main_multiple_of_the_file_reaches_the_run_and_its_draws(
    solver: ModuleType, files: MadeUpFiles, setup: Callable[..., Any], tmp_path: Path
) -> None:
    path = _assumptions(tmp_path, lambda text: text.replace("value: 1\n", "value: 1.5\n", 1))
    with setup(files, tmp_path / "numbers.json") as patch:
        patch.setattr(solver, "check_simulation", lambda x: {})
        patch.setattr(solver, "real_game_test", lambda *args: ({}, None))
        patch.setattr(solver, "main_result", lambda *args: {})
        patch.setattr(solver, "possession_endings", lambda x: {})
        calls = _spy(solver, patch)
        paths = solver.find_files(files.folder)
        results = solver.run_all(paths, files.folder, solver.read_assumptions(path), 2)
    inputs = [c.result[0] for c in calls if c.name == "measure"]
    assert len(inputs) == 3  # the full data and two draws
    assert [x.deep_look for x in inputs] == [1.5 * x.a3 for x in inputs]
    used = results.numbers["settings"]["assumptions"]["deep_look_multiple_of_a3"]
    assert used == {"value": 1.5, "low": 0.5, "high": 2}


def test_the_multiples_of_the_file_set_the_deep_looks(
    solver: ModuleType, done: Any, tmp_path: Path
) -> None:
    (call,) = done.named("main_result")
    main = call.given["x"]
    assumptions = solver.read_assumptions(
        _assumptions(
            tmp_path, lambda t: t.replace("value: 1\n  low: 0.5", "value: 1.5\n  low: 0.25", 1)
        )
    )
    changed = solver.main_result(replace(main, deep_look=1.5 * main.a3), assumptions)
    n = done.numbers
    for name, multiple in (("low", 0.25), ("high", 2.0)):
        want = _win(n, "B", "trailing", multiple=multiple)
        assert changed["deep_looks"][name]["B_pct_points"] == _close(want)
    want = _win(n, "B", "trailing", multiple=1.5)
    assert changed["trailing"]["B_pct_points"] == _close(want)
    pair = changed["range_over_pairs"]["trailing"]["highest"]
    of_pair = {"a2": pair["a2"], "a3": pair["a3"]}
    want = _win(n, "B", "trailing", multiple=1.5, **of_pair) - _win(n, "A", "trailing", **of_pair)
    assert pair["change_pct_points"] == _close(want)


# --- figures --------------------------------------------------------------------------------


@pytest.mark.parametrize("run", ["done", "passing"])
def test_figures_show_the_numbers(run: str, request: pytest.FixtureRequest) -> None:
    import matplotlib.image

    done = request.getfixturevalue(run)
    (check,) = done.named("solver_check_figure")
    (gain,) = done.named("comeback_gain_figure")
    for name, call in (("solver-check", check), ("comeback-gain", gain)):
        path = done.folder / "out" / f"{name}.webp"
        height, width = matplotlib.image.imread(path).shape[:2]
        assert width >= 6 * 224, name
        assert width / height == pytest.approx(
            call.result.get_figwidth() / call.result.get_figheight(), abs=0.01
        )

    cells = done.numbers["real_game_test"]["cells"]
    assert check.given["test"].n.tolist() == [row["possessions"] for row in cells]
    has = check.given["test"].n > 0
    for name in ("predicted", "actual"):
        want = [row[f"{name}_pct_points"] for row in cells if row["possessions"]]
        np.testing.assert_allclose(100 * getattr(check.given["test"], name)[has], want, atol=1e-6)

    table, boot = done.numbers["table"], done.numbers["bootstrap"]["table"]
    assert list(gain.given["deficit"]) == list(range(1, 13))
    assert list(gain.given["gains"]) == list(gain.given["also"]) == [24, 60, 120]
    for seconds, curve in gain.given["gains"].items():
        rows, ends = table[str(seconds)].values(), boot[str(seconds)].values()
        np.testing.assert_array_equal(
            curve.center, [row["trailing"]["change_pct_points"] for row in rows]
        )
        for end, values in (("low", curve.low), ("high", curve.high)):
            want = [row["trailing"]["change_pct_points"][end] for row in ends]
            np.testing.assert_array_equal(values, want)
        np.testing.assert_array_equal(
            gain.given["also"][seconds],
            [row["any"]["change_pct_points"] for row in table[str(seconds)].values()],
        )


# --- real data ------------------------------------------------------------------------------


@pytest.mark.data
def test_pinned_numbers_match_the_late_game_data(
    solver: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The whole run on the real files, intervals included. It takes about a minute."""
    if not all((RAW_DIR / "shufinskiy" / f.filename).is_file() for f in solver.PINS):
        pytest.skip("missing raw files")
    solver.main(["--raw-dir", str(RAW_DIR), "--out-dir", str(tmp_path)])
    printed = capsys.readouterr().out
    assert "compared values match part2_solver_numbers.json" in printed
    assert "skipped the pinned intervals" not in printed
