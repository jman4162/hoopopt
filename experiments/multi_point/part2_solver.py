"""Solve the last two minutes with and without deep lines, and check every number of the result.

The rules are "Amendment 2" of preregistration.md, with its "Settled after the layout check" and
"What made-up games showed". The script runs these steps in order, and a step that fails stops it:

1. It refuses to run if this is a git checkout with an origin/main branch and one of the rule
   commits is missing from it. Without that branch, as in a downloaded archive, it prints a note
   and goes on. The shot, possession and event files of 2020-21 to 2024-25 must all be there and
   match their pinned checksums.
2. The layout of each season's possession and event files is checked on first-quarter rows.
3. The solver is checked on made-up rates: a last shot worked out by hand, no change from a line
   that nobody uses, and the fixed values of configs/endgame/assumptions.yaml.
4. The calibration's point estimates are computed again and compared with part2_numbers.json.
5. The training seasons, 2020-21 to 2023-24, give the late-game rates, the log-odds moves of the
   three-point rates and the two tuned look rates.
6. The exact win chances are compared with simulated games from the main state, under A and B, and
   the line that nobody uses is tried again on the measured rates. The calibration's bootstrap
   draws are then made again. The first and the last are refitted with the game weights that the
   intervals use, and a coefficient that differs stops the run before 2024-25 is scored.
7. The solver is scored once on the possessions of 2024-25. Failing that test is a result and does
   not stop the run. The printed text then gives changes between rule sets only.
8. The results are computed, with intervals from the draws of step 6.

Every value is then compared with part2_solver_numbers.json, and the first one that differs stops
the script. Only then does it print the results and draw the two figures. With --update-numbers it
writes the file instead of comparing.

Rule sets: A is today's rules, B adds a four at 33 ft, C adds a five at 36 ft to B, and D adds a six
at 40 ft to C. The main state is a team that has just gained the ball, trailing by 4 with 24 s left.
"trailing" lets only a defense that is behind foul on purpose, as in the main run, and "any" lets
every defense do so.

Units: win chances are probabilities in the code. In the numbers file a key that ends in _pct_points
holds percentage points, and make rates, shares and looks per second are probabilities. h is in
turnovers per second, k in seconds and log loss in nats. Deficits are points behind.

Signs: a change is the win chance under the new rules minus the one under A. In the test on real
games a gap is the predicted minus the actual win share. "average_gap" is the mean size of the
cells' gaps, and "trailing_bias" keeps the sign. The gap of the simulation check is simulated minus
exact.

"sample" has the counts behind the rates. "dropped" counts what the training files lack or
contradict, and "dropped_out_of" what each of these counts is out of. "trips_by_foul_code" counts
the late free throws "1 of 2" within 8 points by the code of the foul behind them.
"calibration_threes" counts the threes that the calibration was fit to, and how many of them came in
the last 120 s of the fourth quarter.

"short_deficits" of the real-game test has teams trailing by 3 to 6 with 1 to 24 s left, as the
amendment asks, and also tied teams and those trailing by 1. Teams that hold the ball for the last
shot would make the solver too high in these two.

"bootstrap" holds everything that depends on the draws: each interval is a 95% percentile interval,
and its "estimate" repeats the full-data value from the section of the same name. An interval need
not hold its estimate, because many draws can tune to another pair of look rates.
"table_rows_outside_interval" counts the rows of the table where the change from A to B lies
outside, and the printed text repeats any such count.

Figures: solver-check.webp shows predicted and actual win shares of 2024-25 by margin and time.
comeback-gain.webp shows the change from A to B by deficit, with its interval as the band and the
"any" run as dashes. A band can miss its curve. Neither figure says whether the solver passed.

Run from the repo root, after fetch_data.py has filled data/raw:

    uv run python experiments/multi_point/part2_solver.py [--raw-dir DIR] [--out-dir DIR]
        [--n-draws N] [--update-numbers]

N is at least 1. With --n-draws other than 200, the intervals are computed and printed but not
compared. --update-numbers needs 200 draws. Figures go to --out-dir, by default runs/part2
(gitignored).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray
from part2_calibration import (
    FLOAT_TOL,
    HOLDOUT_SEASON,
    MEDIAN,
    PERIOD_END_S,
    SEED,
    SUPPORT_LIMIT_FT,
    TRAIN_SEASONS,
    WHAT_IF_LINES,
    Checker,
    PointEstimates,
    interval,
    load_fit_shots,
    plain,
    point_estimates,
    radius_index,
    stage,
)

from hoopopt.data.adapters import read_shots
from hoopopt.data.late_game import close_possessions, games_without_winner, late_sample
from hoopopt.data.normalize import add_strata, filter_valid, to_shot_arrays
from hoopopt.data.possessions import first_quarter_layout, read_events, read_possessions
from hoopopt.data.provenance import PINNED_FILES, verify_file
from hoopopt.geometry import NBA_COURT
from hoopopt.reporting.plots import CurveBand, comeback_gain_figure, solver_check_figure
from hoopopt.shots.adjusted import AdjustedFit
from hoopopt.shots.calibration import CalibrationDraws, bootstrap_calibration
from hoopopt.shots.scenarios import WHAT_IF_EXPONENTS, what_if_line
from hoopopt.simulation.compare import (
    LOOK_GRID,
    MAX_GAP,
    TIME_BINS_S,
    CellTest,
    Tuning,
    cell_share_prediction,
    cell_test,
    tune_looks,
)
from hoopopt.simulation.endgame import (
    MARGIN_CAP,
    NO_MOVE,
    REBOUND_CLOCK,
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
from hoopopt.simulation.rates import (
    ClosePossessions,
    LateRates,
    LateSample,
    estimate_rates,
    log_odds_move,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NUMBERS = HERE / "part2_solver_numbers.json"
CALIBRATION_NUMBERS = HERE / "part2_numbers.json"
ASSUMPTIONS = REPO / "configs" / "endgame" / "assumptions.yaml"

# The commits that fixed the rules. All must be public before a late result is read. The
# calibration's own rule commits came before these, and load_fit_shots checks them too.
RULE_COMMITS = {
    "7fe42ac6f1d085e6e7888788a11d8b73b47631ca": "Amendment 2",
    "19e3addac5a20b2e8b6710345e7a3638b53ca110": "settled after the layout check",
    "c994e11bfa61145a72d2196806bd7a605d824b75": "the plan's readings",
    "3ebd4d96e005c772b83b163a5818e2df9ae89d9e": "what made-up games showed",
    "bd12037784211241cf6c618c8014790f8e52ab17": "foul codes and the effect of k",
}

TEST_SEASON = HOLDOUT_SEASON
SHOTS, POSSESSIONS, EVENTS = "nba_data", "nba_data_pbpstats", "nba_data_nbastats"
PINS = tuple(
    f
    for f in PINNED_FILES
    if f.source in (SHOTS, POSSESSIONS, EVENTS) and f.season in (*TRAIN_SEASONS, TEST_SEASON)
)

N_DRAWS = 200
N_GAMES = 100_000
MAX_SIMULATION_GAP = 0.005
MIN_MARGIN_AGREEMENT = 0.99
MAIN_S, MAIN_DEFICIT = 24, 4
LATE_S = 120
DEEP_FROM_FT = 32.0  # up to the support limit, 34 ft, in the count of the calibration's late threes
TABLE_S = (24, 60, 120)
DEFICITS = range(1, 13)
# Reported for the first time bin of the real-game test: 3 to 6 by the amendment, and the two starts
# at which "What made-up games showed" expects a gap because real teams hold the ball.
SHORT_DEFICITS = (0, 1, 3, 4, 5, 6)
FOUR_FT = 33.0
SCENARIOS = tuple(WHAT_IF_EXPONENTS)
FOUL_RULES: tuple[FoulRule, ...] = ("trailing", "any")
MAIN_RULE: FoulRule = "trailing"
DPI = 224

# Step 3: rates in no file, all different, so that a check cannot pass by mixing two up.
MADE_UP_RATES = LateRates(
    p2=0.52,
    p3=0.35,
    p3_must=0.29,
    p2_end=0.41,
    p3_end=0.23,
    s2=0.15,
    ft=0.78,
    r2=0.28,
    r3=0.25,
    r_ft=0.12,
    h=0.013,
    k=3,
)
MADE_UP_LOOKS = {"a2": 0.06, "a3": 0.04}
# Points, make rate and the win chance by hand with 1 s left, trailing by 4 and no other way to
# score: a four ties, which is worth half, and a five or a six wins.
LAST_SHOTS = ((4, 0.24, 0.12), (5, 0.18, 0.18), (6, 0.12, 0.12))
HAND_TOLERANCE = 1e-12

Numbers = dict[Any, Any]  # nested results; integer keys become text in the file
Files = Mapping[tuple[str, str], Path]  # by source and season


class QuietChecker(Checker):
    """A ``Checker`` whose message gives the size of a difference and neither of the two values."""

    def compare(self, label: str, got: Any, want: Any) -> None:
        if type(got) is not type(want):
            self._fail(label, "the values differ in type")
        if type(got) in (int, float):
            gap = abs(got - want)
            if not gap <= (FLOAT_TOL if isinstance(got, float) else 0):
                self._fail(label, f"the difference is {gap:.4g}")
        elif not isinstance(got, dict | list) and got != want:
            self._fail(label, "the values differ")
        super().compare(label, got, want)


# --- step 1: rules and files ----------------------------------------------------------------


def check_rules_are_public() -> None:
    """Exit unless every commit in ``RULE_COMMITS`` is an ancestor of origin/main.

    A copy that is not a git checkout with that remote branch, such as a downloaded archive, gets a
    note instead. The calibration script has the same check for its own commits.
    """

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)

    try:
        top = git("rev-parse", "--show-toplevel")
        public = git("rev-parse", "--verify", "--quiet", "origin/main^{commit}")
    except FileNotFoundError:
        checkout = False
    else:
        # An archive unpacked inside some other repository is not a checkout of this one.
        checkout = (
            top.returncode == 0
            and public.returncode == 0
            and os.path.samefile(top.stdout.strip(), REPO)
        )
    if not checkout:
        print(
            "note: this folder is not a git checkout with an origin/main branch, so the script "
            "cannot check that the late-game rules were public before this run"
        )
        return
    missing = [
        f"{commit[:7]} ({name})"
        for commit, name in RULE_COMMITS.items()
        if git("merge-base", "--is-ancestor", commit, "origin/main").returncode != 0
    ]
    if missing:
        raise SystemExit(
            f"refusing to read late-game results: not on origin/main: {', '.join(missing)}. "
            "A shallow clone needs `git fetch --unshallow` first."
        )


def find_files(raw_dir: Path) -> Files:
    """Path of every pinned file, by source and season. Exits if one is missing."""
    files = {(f.source, f.season): raw_dir / "shufinskiy" / f.filename for f in PINS}
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise SystemExit(f"missing raw files: {missing}")
    return files


def read_tables(files: Files, season: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """One season's possessions and events."""
    return read_possessions(files[POSSESSIONS, season]), read_events(files[EVENTS, season])


# --- step 2: layout -------------------------------------------------------------------------


def check_layouts(files: Files) -> Numbers:
    """First-quarter layout counts of every season. Exits if a season's layout is not as read.

    This reads the 2024-25 files too and keeps nothing of them but these counts.
    """
    layouts = {}
    for season in (*TRAIN_SEASONS, TEST_SEASON):
        layout = first_quarter_layout(*read_tables(files, season))
        for key in ("teams_unknown", "clock_backward"):
            if layout[key] != 0:
                raise SystemExit(f"the layout check failed for {season}: {key} is {layout[key]}")
        short = MIN_MARGIN_AGREEMENT - layout["margin_agreement"]
        if not short <= 0:
            raise SystemExit(
                f"the layout check failed for {season}: margin_agreement is {short:.4f} short of "
                f"{MIN_MARGIN_AGREEMENT}"
            )
        layouts[season] = layout
    return layouts


# --- step 3: checks on made-up rates, and the assumptions -----------------------------------


def check_last_shot() -> Numbers:
    """Solve a last shot with 1 s left, trailing by 4, and exit unless it matches the hand result.

    There are no fouls, turnovers or other shots.
    """
    quiet = replace(MADE_UP_RATES, h=0.0, s2=0.0)
    rows = {}
    for points, rate, by_hand in LAST_SHOTS:
        zone = deep_zone(points, rate, moves=NO_MOVE, look=0.0, rates=quiet)
        got = float(solve(quiet, (zone,), foul="none").win_chance(1, -MAIN_DEFICIT))
        if not abs(got - by_hand) <= HAND_TOLERANCE:
            raise SystemExit(
                f"the last shot check failed for {points} points: off by {abs(got - by_hand):.3g}"
            )
        rows[points] = {"make_rate": rate, "win_chance_pct_points": 100 * got}
    return rows


def check_no_line(rates: LateRates, *, a2: float, a3: float, where: str) -> float:
    """Exit unless a third zone with no looks, makes or rebounds leaves every win chance the same.

    Runs under both foul rules. ``where`` names the rates in the message. Returns the largest
    change, in percentage points.
    """
    largest = 0.0
    zones = base_zones(rates, a2=a2, a3=a3)
    idle = Zone(4, look=0.0, rate=0.0, rate_must=0.0, rate_end=0.0, rebound=0.0, foul_share=0.0)
    for foul in FOUL_RULES:
        before = solve(rates, zones, foul=foul).win
        after = solve(rates, (*zones, idle), foul=foul).win
        change = 100 * float(np.nanmax(np.abs(after - before)))
        if not np.array_equal(before, after, equal_nan=True):
            raise SystemExit(
                f"the check that no line changes nothing failed on {where}, with fouls by "
                f"{foul!r}: a win chance moved by {change:.3g} points"
            )
        largest = max(largest, change)
    return largest


class _NoRepeats(yaml.SafeLoader):
    """A safe loader that rejects a key listed twice, where YAML would keep the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        keys = [self.construct_object(key) for key, _ in node.value]
        repeated = [key for key in keys if keys.count(key) > 1]
        if repeated:
            raise SystemExit(f"assumptions: the key {repeated[0]!r} appears twice")
        return super().construct_mapping(node, deep)


# Every key of the assumptions file, besides "assumption" and "note", with the type it must have.
ASSUMED: Mapping[str, Mapping[str, type]] = {
    "deep_look_multiple_of_a3": {"value": float, "low": float, "high": float},
    "last_shot_clock_second_rates": {"value": str},
    "tie_at_zero_win_chance": {"value": float},
    "what_if_exponents": dict.fromkeys(WHAT_IF_EXPONENTS, float),
}


def read_assumptions(path: Path) -> dict[str, dict[str, Any]]:
    """Values of the assumptions file by entry, without their tags and notes.

    Exits, naming the key, for an unknown, missing or repeated key, a value of the wrong type, a
    number that is not positive and finite, an entry without ``assumption: true`` and an entry
    without a note.
    """

    def check_keys(where: str, got: Any, want: set[str]) -> None:
        if not isinstance(got, dict):
            raise SystemExit(f"{where} must be a mapping")
        for problem, keys in (("unknown", set(got) - want), ("missing", want - set(got))):
            if keys:
                raise SystemExit(f"{where}: {problem} keys {sorted(map(str, keys))}")

    raw = yaml.load(path.read_text(), Loader=_NoRepeats)
    check_keys("assumptions", raw, set(ASSUMED))
    values: dict[str, dict[str, Any]] = {}
    for entry, kinds in ASSUMED.items():
        row, where = raw[entry], f"assumptions/{entry}"
        check_keys(where, row, {"assumption", "note", *kinds})
        if row["assumption"] is not True:
            raise SystemExit(f"{where}/assumption must be true")
        if not (isinstance(row["note"], str) and row["note"].strip()):
            raise SystemExit(f"{where}/note must be text")
        for key, kind in kinds.items():
            value = row[key]
            if kind is str:
                good = isinstance(value, str)
            else:
                good = type(value) in (int, float) and math.isfinite(value) and value > 0
            if not good:
                raise SystemExit(f"{where}/{key} must be {'text' if kind is str else 'above 0'}")
        values[entry] = {key: row[key] for key in kinds}
    return values


def check_assumptions(assumptions: Mapping[str, Mapping[str, Any]]) -> None:
    """Exit unless the package makes the three assumptions that this script cannot set."""

    def refuse(entry: str) -> None:
        raise SystemExit(f"assumptions/{entry} is not what the package does")

    if assumptions["what_if_exponents"] != WHAT_IF_EXPONENTS:
        refuse("what_if_exponents")
    rates = MADE_UP_RATES
    solution = solve(rates, base_zones(rates, **MADE_UP_LOOKS), foul=MAIN_RULE)
    if float(solution.win_chance(0, 0)) != assumptions["tie_at_zero_win_chance"]["value"]:
        refuse("tie_at_zero_win_chance")

    # A three in a tied game with 60 s left, in the last second of the shot clock.
    groups = {"end_of_game": rates.p3_end}
    rate = groups.get(assumptions["last_shot_clock_second_rates"]["value"], math.nan)
    later, tied = solution.win[59], MARGIN_CAP
    other_ball = 1 - later[SHOT_CLOCK, tied]
    missed = rates.r3 * later[REBOUND_CLOCK, tied] + (1 - rates.r3) * other_ball
    by_hand = rate * (1 - later[SHOT_CLOCK, tied - 3]) + (1 - rate) * missed
    if not abs(solution.shot_value[60, 1, 1, tied] - by_hand) <= HAND_TOLERANCE:
        refuse("last_shot_clock_second_rates")


# --- step 4: the calibration ----------------------------------------------------------------


def check_calibration(raw_dir: Path) -> tuple[PointEstimates, int]:
    """The calibration's full-data fit and the number of its values that match their pins.

    Exits on the first value that differs from part2_numbers.json.
    """
    pinned = json.loads(CALIBRATION_NUMBERS.read_text())["point_estimates"]
    point = point_estimates(load_fit_shots(raw_dir))
    check = QuietChecker()
    check.compare(f"{CALIBRATION_NUMBERS.name}/point_estimates", plain(point.numbers), pinned)
    return point, check.passed


# --- step 5: what the training seasons give -------------------------------------------------


@dataclass(frozen=True)
class DeepRates:
    """The median shooter's make probabilities behind the deep lines, before the late-game move.

    ``four`` is the mean over the 1 ft beyond 33 ft. ``what_if`` has the five's and the six's by
    scenario and points.
    """

    four: float
    what_if: Mapping[str, Mapping[int, float]]


def deep_rates(rate_beyond_four: float, rate_at_base: float) -> DeepRates:
    """``rate_at_base`` is the shooter's make probability at 33.5 ft."""
    what_if = {
        scenario: {
            points: what_if_line(
                scenario, points=points, radius_ft=radius_ft, rate_at_base=rate_at_base
            ).make_rate
            for points, radius_ft in WHAT_IF_LINES
        }
        for scenario in WHAT_IF_EXPONENTS
    }
    return DeepRates(float(rate_beyond_four), what_if)


@dataclass(frozen=True)
class Inputs:
    """All that the solver is given, from one set of games: the training seasons or one draw.

    ``a2``, ``a3`` and ``deep_look`` are looks per second at a two, a three and each deep zone.
    """

    rates: LateRates
    moves: Moves
    deep: DeepRates
    a2: float
    a3: float
    deep_look: float


def check_training_only(
    *, possessions: pl.DataFrame, events: pl.DataFrame, shots: pl.DataFrame
) -> None:
    """Exit if a row of any table is not from a training season, by its game ID or its season."""
    first_years = [season[2:4] for season in TRAIN_SEASONS]
    season = pl.col("season")
    from_id = pl.col("game_id").str.extract(r"^nba:002(\d\d)\d{5}$")
    good = from_id.is_in(first_years) & season.is_in(TRAIN_SEASONS)
    agrees = from_id == season.str.slice(2, 2)
    for name, table in {"possessions": possessions, "events": events, "shots": shots}.items():
        wrong = table.filter(~(good & agrees).fill_null(False)).height
        if wrong:
            raise SystemExit(f"{wrong} rows of {name} are not from a training season")


def training_sample(files: Files) -> tuple[LateSample, pl.DataFrame]:
    """Every late-game trial of the training seasons, and their shot table.

    The 2024-25 files are not opened.
    """
    tables = [read_tables(files, season) for season in TRAIN_SEASONS]
    possessions, events = (pl.concat(parts) for parts in zip(*tables, strict=True))
    shots = read_shots([files[SHOTS, season] for season in TRAIN_SEASONS])
    check_training_only(possessions=possessions, events=events, shots=shots)
    return late_sample(possessions, events, shots), shots


def calibration_threes(point: PointEstimates, shots: pl.DataFrame) -> Numbers:
    """How many of the calibration's fitted threes came in the last 120 s of the fourth quarter.

    ``shots`` is the shot table of the training seasons. Attempts are counted, not makes. Exits
    unless the table gives the shots that the calibration was fit to.
    """
    kept, _ = filter_valid(shots, NBA_COURT)
    arrays = to_shot_arrays(add_strata(kept, period_end_s=PERIOD_END_S))
    fitted = ~arrays.period_end & arrays.is_three & (arrays.distance_ft < SUPPORT_LIMIT_FT)
    if not np.array_equal(arrays.game_id[fitted], point.fitted.shots.game_id):
        raise SystemExit("the shot files do not give the threes that the calibration was fit to")
    late = ((kept["period"] == 4) & (kept["period_seconds_left"] <= LATE_S)).to_numpy()
    deep = arrays.distance_ft >= DEEP_FROM_FT
    return {
        "fitted": int(np.sum(fitted)),
        "fitted_late": int(np.sum(fitted & late)),
        "fitted_32_to_34_ft": int(np.sum(fitted & deep)),
        "fitted_32_to_34_ft_late": int(np.sum(fitted & deep & late)),
    }


def late_moves(
    sample: LateSample,
    fit: AdjustedFit,
    player_ids: NDArray[np.str_],
    weight: NDArray[np.int64] | None,
) -> Moves:
    """Log-odds move of each group of late threes against the calibration model ``fit``.

    ``player_ids`` are the players in the order of the fit's codes. ``weight`` counts each game of
    the sample that many times (default 1).
    """
    code = {player: i for i, player in enumerate(player_ids.tolist())}
    moves = {}
    for group, threes in sample.threes.items():
        player = np.array([code.get(p, -1) for p in threes.shooter_id.tolist()], dtype=np.int64)
        modeled = fit.predict(threes.distance_ft, threes.corner, player)
        moves[group] = log_odds_move(
            modeled, threes.made, None if weight is None else weight[threes.game]
        )
    return Moves(**moves)


def measure(
    sample: LateSample,
    fit: AdjustedFit,
    player_ids: NDArray[np.str_],
    deep: DeepRates,
    deep_look_multiple: float,
    weight: NDArray[np.int64] | None = None,
) -> tuple[Inputs, Tuning]:
    """Rates, moves and tuned looks of the sample, each game counted ``weight`` times."""
    rates = estimate_rates(sample, weight)
    tuned = tune_looks(rates, sample.possessions, game_weight=weight, foul=MAIN_RULE)
    moves = late_moves(sample, fit, player_ids, weight)
    return Inputs(rates, moves, deep, tuned.a2, tuned.a3, deep_look_multiple * tuned.a3), tuned


def sample_numbers(sample: LateSample) -> Numbers:
    """How many trials each rate rests on, what was dropped, and possessions by season.

    ``run_all`` adds what ``calibration_threes`` gives.
    """
    counts: Numbers = {
        name: {"trials": len(t.value), "successes": int(t.value.sum())}
        for name, t in sample.trials.items()
    }
    for name, threes in sample.threes.items():
        counts[name] = {"trials": len(threes.made), "successes": int(threes.made.sum())}
    counts["h"] = {
        "turnovers": int(sample.turnovers.value.sum()),
        "seconds": int(sample.seconds.value.sum()),
    }
    counts["k"] = {"fouls": len(sample.foul_wait.value)}
    seasons, n = np.unique(sample.possessions.season, return_counts=True)
    return {
        "games": len(sample.game_ids),
        "counts": counts,
        "dropped": sample.dropped,
        "dropped_out_of": sample.dropped_out_of,
        "trips_by_foul_code": sample.trips_by_foul_code,
        "close_possessions": dict(zip(seasons.tolist(), n.tolist(), strict=True)),
    }


# --- rule sets ------------------------------------------------------------------------------


def zones(x: Inputs, rule_set: str, scenario: str = "central") -> tuple[Zone, ...]:
    """The shots on offer under rule set A, B, C or D. ``scenario`` sets the five and the six."""
    lines = [(4, x.deep.four), *x.deep.what_if[scenario].items()]
    return (
        *base_zones(x.rates, a2=x.a2, a3=x.a3),
        *(
            deep_zone(points, rate, moves=x.moves, look=x.deep_look, rates=x.rates)
            for points, rate in lines[: "ABCD".index(rule_set)]
        ),
    )


def runs(x: Inputs) -> dict[str, tuple[Zone, ...]]:
    """Zones of A, B, and C and D at each of the three accuracy levels, by name."""
    what_ifs = {f"{s}_{scenario}": zones(x, s, scenario) for s in "CD" for scenario in SCENARIOS}
    return {"A": zones(x, "A"), "B": zones(x, "B"), **what_ifs}


def points_at(solution: Solution, seconds: int, deficit: int) -> float:
    """Win chance in percentage points of a team that has just gained the ball."""
    return 100 * float(solution.win_chance(seconds, -deficit, SHOT_CLOCK))


def solve_both(x: Inputs, foul: FoulRule) -> tuple[Solution, Solution]:
    """The solved game under A and under B."""
    a, b = (solve(x.rates, zones(x, rule_set), foul=foul) for rule_set in "AB")
    return a, b


def with_and_without(
    both: tuple[Solution, Solution], seconds: int = MAIN_S, deficit: int = MAIN_DEFICIT
) -> Numbers:
    """Win chances under A and B and the change between them, in percentage points."""
    a, b = (points_at(solution, seconds, deficit) for solution in both)
    return {"A_pct_points": a, "B_pct_points": b, "change_pct_points": b - a}


# --- step 6: simulation ---------------------------------------------------------------------


def simulate(x: Inputs, shots_on_offer: tuple[Zone, ...]) -> tuple[SimulatedGames, float]:
    """Simulated games from the main state, and the exact win chance as a probability."""
    solution = solve(x.rates, shots_on_offer, foul=MAIN_RULE)
    games = simulate_games(
        solution, seconds=MAIN_S, margin=-MAIN_DEFICIT, n_games=N_GAMES, seed=SEED
    )
    return games, float(solution.win_chance(MAIN_S, -MAIN_DEFICIT))


def check_simulation(x: Inputs) -> Numbers:
    """Exit unless simulated and exact win chances under A and B agree within 0.5 points."""
    rows = {}
    for rule_set in ("A", "B"):
        games, exact = simulate(x, zones(x, rule_set))
        gap = games.win_chance - exact
        if not abs(gap) <= MAX_SIMULATION_GAP:
            raise SystemExit(
                f"the check against simulated games failed for rule set {rule_set}: the gap is "
                f"{100 * abs(gap):.3f} points, and the limit is {100 * MAX_SIMULATION_GAP:.1f}"
            )
        rows[rule_set] = {
            "simulated_pct_points": 100 * games.win_chance,
            "standard_error_pct_points": 100 * games.standard_error,
            "gap_pct_points": 100 * gap,
        }
    return rows


# --- step 6: the interval draws -------------------------------------------------------------


@dataclass(frozen=True)
class WeightedDraws:
    """Draws of the calibration's bootstrap and the games behind them.

    ``weights`` is how often each draw picked each game of the late sample: (draws, games).
    ``refitted`` lists the draws whose fit was made again from these weights.
    """

    draws: CalibrationDraws
    weights: NDArray[np.int64]
    refitted: list[int]


def draw_weights(n_games: int, n_draws: int) -> NDArray[np.int64]:
    """How often each draw of ``bootstrap_calibration`` picks each game: (n_draws, n_games).

    The games are in the order of the calibration's sorted game codes.
    """
    rng = np.random.default_rng(SEED)
    share = np.full(n_games, 1.0 / n_games)
    return np.stack([rng.multinomial(n_games, share) for _ in range(n_draws)]).astype(np.int64)


def check_draws(
    point: PointEstimates, draws: CalibrationDraws, weights: NDArray[np.int64]
) -> list[int]:
    """Refit the first and the last draw with ``weights``, and exit if a coefficient differs.

    Returns the draws refitted. The last one catches a generator that drifts after the first.
    """
    shots, design = point.fitted.shots, point.fitted.design
    _, place = np.unique(shots.game, return_inverse=True)
    checked = [0, len(weights) - 1]
    for draw in checked:
        weight = weights[draw][place].astype(np.float64)
        fit = design.fit(shots.made, sd=point.cv.best, weight=weight, start=point.fit)
        for got, want in (
            (fit.beta, draws.beta[draw]),
            (fit.player_intercept, draws.player_intercept[draw]),
        ):
            gap = float(np.max(np.abs(got - want)))
            if not gap <= FLOAT_TOL:
                raise SystemExit(
                    f"the game weights of bootstrap draw {draw} are not the calibration's: a "
                    f"refitted coefficient is off by {gap:.3g}"
                )
    return checked


def game_places(point: PointEstimates, sample: LateSample) -> NDArray[np.int64]:
    """Place of each of the sample's games among the calibration's, matched on game ID.

    Exits if either side has a game that the other lacks.
    """
    shots = point.fitted.shots
    _, first = np.unique(shots.game, return_index=True)
    place = {game: i for i, game in enumerate(shots.game_id[first].tolist())}
    games = sample.game_ids.tolist()
    unmatched = sorted(place.keys() ^ set(games))
    if unmatched:
        raise SystemExit(
            f"the calibration and the event files differ in {len(unmatched)} game(s), the first "
            f"being {unmatched[0]}"
        )
    return np.array([place[game] for game in games], dtype=np.int64)


def calibration_draws(point: PointEstimates, sample: LateSample, n_draws: int) -> WeightedDraws:
    """The calibration's first ``n_draws`` bootstrap draws. Exits if a game weight is wrong."""
    curves, fitted = point.curves, point.fitted
    draws = bootstrap_calibration(
        fitted.design,
        fitted.shots.made,
        fitted.shots.game,
        sd=point.cv.best,
        radii_ft=fitted.radii_ft,
        quantiles=curves.quantiles,
        n_boot=n_draws,
        seed=SEED,
    )
    weights = draw_weights(len(np.unique(fitted.shots.game)), n_draws)
    refitted = check_draws(point, draws, weights)
    return WeightedDraws(draws, weights[:, game_places(point, sample)], refitted)


# --- step 7: the test on 2024-25 ------------------------------------------------------------


def of_season(possessions: ClosePossessions, season: str) -> ClosePossessions:
    """The possessions of one season."""
    keep = possessions.season == season
    return ClosePossessions(
        **{f.name: getattr(possessions, f.name)[keep] for f in fields(ClosePossessions)}
    )


def real_game_test(files: Files, x: Inputs, training: ClosePossessions) -> tuple[Numbers, CellTest]:
    """Score today's rules on the close possessions of 2024-25, with the rows reported next to it.

    ``training`` holds the close possessions of the training seasons.
    """
    possessions, events = read_tables(files, TEST_SEASON)
    held = close_possessions(possessions, events)
    if set(held.season.tolist()) != {TEST_SEASON}:
        raise SystemExit(f"the possessions of the real-game test are not all from {TEST_SEASON}")
    solver = {foul: solve(x.rates, zones(x, "A"), foul=foul) for foul in FOUL_RULES}

    def predicted(foul: FoulRule, p: ClosePossessions) -> NDArray[np.float64]:
        return solver[foul].win_chance(p.start_s, p.margin, SHOT_CLOCK)

    def summary(cells: CellTest) -> Numbers:
        return {
            "possessions": int(cells.n.sum()),
            "average_gap_pct_points": 100 * cells.average_gap,
            "trailing_bias_pct_points": 100 * cells.trailing_bias,
        }

    main = cell_test(predicted(MAIN_RULE, held), held)
    cells = [
        {
            "seconds_left": TIME_BINS_S[time_bin],
            "margin": margin,
            "possessions": n,
            "predicted_pct_points": 100 * p if n else None,
            "actual_pct_points": 100 * a if n else None,
        }
        for time_bin, margin, n, p, a in zip(
            *(getattr(main, name).tolist() for name in ("time_bin", "margin", "n")),
            *(getattr(main, name).tolist() for name in ("predicted", "actual")),
            strict=True,
        )
    ]
    short = {row["margin"]: row for row in cells if row["seconds_left"] == TIME_BINS_S[0]}
    by_season = {season: of_season(training, season) for season in TRAIN_SEASONS}
    numbers = {
        "season": TEST_SEASON,
        "passed": main.passed,
        "max_gap_pct_points": 100 * MAX_GAP,
        **summary(main),
        "games_without_winner": games_without_winner(events),
        "training_seasons": {
            season: summary(cell_test(predicted(MAIN_RULE, p), p))
            for season, p in by_season.items()
        },
        "any_defense": summary(cell_test(predicted("any", held), held)),
        "training_win_share": summary(cell_test(cell_share_prediction(training, held), held)),
        "short_deficits": {
            deficit: {
                key: short[-deficit][key]
                for key in ("possessions", "predicted_pct_points", "actual_pct_points")
            }
            for deficit in SHORT_DEFICITS
        },
        "cells": cells,
    }
    return numbers, main


# --- step 8: results ------------------------------------------------------------------------


def worth_three(x: Inputs) -> Numbers:
    """B with the four scored as a three, which is one more look at a three from farther out."""
    two, three, four = zones(x, "B")
    a, b = (
        points_at(solve(x.rates, z, foul=MAIN_RULE), MAIN_S, MAIN_DEFICIT)
        for z in ((two, three), (two, three, replace(four, points=3)))
    )
    return {"B_pct_points": b, "change_pct_points": b - a}


def main_result(x: Inputs, assumptions: Mapping[str, Mapping[str, Any]]) -> Numbers:
    """The change from A to B at the main state, and the runs that the amendment puts next to it."""
    multiples = assumptions["deep_look_multiple_of_a3"]

    def b_only(changed: Inputs) -> Numbers:
        row = with_and_without(solve_both(changed, MAIN_RULE))
        return {key: row[key] for key in ("B_pct_points", "change_pct_points")}

    looks = {end: multiples[end] * x.a3 for end in ("low", "high")}
    over_pairs = {}
    for foul in FOUL_RULES:
        rows = []
        for a3 in LOOK_GRID:
            for a2 in LOOK_GRID:
                pair = replace(x, a2=a2, a3=a3, deep_look=multiples["value"] * a3)
                row = with_and_without(solve_both(pair, foul))
                rows.append({"a2": a2, "a3": a3, "change_pct_points": row["change_pct_points"]})
        over_pairs[foul] = {
            "lowest": min(rows, key=lambda row: row["change_pct_points"]),
            "highest": max(rows, key=lambda row: row["change_pct_points"]),
        }
    return {
        **{foul: with_and_without(solve_both(x, foul)) for foul in FOUL_RULES},
        "worth_three": worth_three(x),
        "no_move": b_only(replace(x, moves=NO_MOVE)),
        "deep_looks": {
            end: {
                "multiple_of_a3": multiples[end],
                "looks_per_second": look,
                **b_only(replace(x, deep_look=look)),
            }
            for end, look in looks.items()
        },
        "range_over_pairs": over_pairs,
    }


def result_table(x: Inputs) -> Numbers:
    """Win chances by seconds left and deficit: A to D under "trailing", A and B under "any"."""
    solved = {
        "trailing": {name: solve(x.rates, z, foul="trailing") for name, z in runs(x).items()},
        "any": {name: solve(x.rates, zones(x, name), foul="any") for name in ("A", "B")},
    }

    def row(foul: str, seconds: int, deficit: int) -> Numbers:
        points = {name: points_at(s, seconds, deficit) for name, s in solved[foul].items()}
        return {
            **{f"{name}_pct_points": value for name, value in points.items()},
            "change_pct_points": points["B"] - points["A"],
        }

    return {
        seconds: {
            deficit: {foul: row(foul, seconds, deficit) for foul in FOUL_RULES}
            for deficit in DEFICITS
        }
        for seconds in TABLE_S
    }


def possession_endings(x: Inputs) -> Numbers:
    """Share of first possessions from the main state by their last event, in each rule set."""
    return {
        "simulated_games": N_GAMES,
        "seconds_left": MAIN_S,
        "deficit": MAIN_DEFICIT,
        "shares": {name: simulate(x, z)[0].first_possession for name, z in runs(x).items()},
    }


def with_intervals(x: Inputs) -> Numbers:
    """Every value that gets an interval, nested as in the numbers file's other sections.

    The same function gives the full-data values and each draw's.
    """
    solved = {foul: solve_both(x, foul) for foul in FOUL_RULES}

    def change(row: Numbers) -> Numbers:
        return {"change_pct_points": row["change_pct_points"]}

    return {
        "rates": {name: float(value) for name, value in asdict(x.rates).items()},
        "moves": asdict(x.moves),
        "main_result": {
            **{foul: with_and_without(both) for foul, both in solved.items()},
            "worth_three": change(worth_three(x)),
        },
        "table": {
            seconds: {
                deficit: {
                    foul: change(with_and_without(both, seconds, deficit))
                    for foul, both in solved.items()
                }
                for deficit in DEFICITS
            }
            for seconds in TABLE_S
        },
    }


def nested_intervals(full: Numbers, draws: Sequence[Numbers]) -> Numbers:
    """The interval of each value of ``full`` over the same value of every draw."""
    return {
        key: nested_intervals(value, [draw[key] for draw in draws])
        if isinstance(value, dict)
        else interval(value, np.array([draw[key] for draw in draws], dtype=np.float64))
        for key, value in full.items()
    }


def rows_outside_interval(table: Numbers) -> Numbers:
    """How many rows of the bootstrap's table have an estimate outside its interval, by foul rule.

    Values are rounded as in the numbers file first, so the file gives the same counts.
    """
    rows = [row for of_deficit in plain(table).values() for row in of_deficit.values()]

    def outside(foul: str) -> int:
        ends = [row[foul]["change_pct_points"] for row in rows]
        return sum(not e["low"] <= e["estimate"] <= e["high"] for e in ends)

    return {"rows": len(rows), **{foul: outside(foul) for foul in FOUL_RULES}}


def bootstrap(
    point: PointEstimates,
    sample: LateSample,
    x: Inputs,
    deep_look_multiple: float,
    weighted: WeightedDraws,
) -> Numbers:
    """Intervals over the draws of the calibration's bootstrap.

    A draw's games set its rates, moves and tuning, and its model sets its deep rates.
    """
    curves, fitted = point.curves, point.fitted
    draws, weights = weighted.draws, weighted.weights
    q, four = curves.quantiles.index(MEDIAN), radius_index(fitted.radii_ft, FOUR_FT)
    values, pairs = [], []
    for draw in range(len(weights)):
        fit = replace(
            point.fit, beta=draws.beta[draw], player_intercept=draws.player_intercept[draw]
        )
        deep = deep_rates(draws.rate[draw, q, four], draws.rate_at_base[draw, q])
        own, _ = measure(sample, fit, fitted.player_ids, deep, deep_look_multiple, weights[draw])
        values.append(with_intervals(own))
        pairs.append((own.a2, own.a3))
    intervals = nested_intervals(with_intervals(x), values)
    return {
        "n_draws": len(weights),
        "refitted_draws": weighted.refitted,
        "chosen_pairs": [
            {"a2": a2, "a3": a3, "draws": n} for (a2, a3), n in sorted(Counter(pairs).items())
        ],
        "table_rows_outside_interval": rows_outside_interval(intervals["table"]),
        **intervals,
    }


# --- putting it together --------------------------------------------------------------------


@dataclass(frozen=True)
class Results:
    """Every result as JSON types, and the cells of the real-game test for its figure."""

    cells: CellTest
    numbers: Numbers


def move_numbers(x: Inputs) -> Numbers:
    """The moves, and every deep make rate before and after the move of each group of threes."""
    names = {4: "four", 5: "five", 6: "six"}
    rows = {}
    for name, shots_on_offer in runs(x).items():
        _, _, scenario = name.partition("_")
        before = {4: x.deep.four, **x.deep.what_if.get(scenario, {})}
        for zone in shots_on_offer[2:]:
            label = names[zone.points] + (f"_{scenario}" if zone.points > 4 else "")
            rows[label] = {
                "before": before[zone.points],
                "p3": zone.rate,
                "p3_must": zone.rate_must,
                "p3_end": zone.rate_end,
            }
    return {"log_odds": asdict(x.moves), "deep_make_rates": rows}


def run_all(
    files: Files, raw_dir: Path, assumptions: Mapping[str, Mapping[str, Any]], n_draws: int
) -> Results:
    """Steps 2 to 8 of the module docstring, in that order. Prints no result."""
    multiple = assumptions["deep_look_multiple_of_a3"]["value"]
    with stage("layout of every season's first quarters"):
        layouts = check_layouts(files)
    with stage("checks on made-up rates"):
        last_shot = check_last_shot()
        no_line = {
            "made_up_rates": check_no_line(MADE_UP_RATES, **MADE_UP_LOOKS, where="made-up rates")
        }
        check_assumptions(assumptions)
    with stage("calibration compared with its pinned numbers"):
        point, matched = check_calibration(raw_dir)
    with stage("late-game rates, moves and tuning"):
        curves, fitted = point.curves, point.fitted
        q, four = curves.quantiles.index(MEDIAN), radius_index(fitted.radii_ft, FOUR_FT)
        sample, shots = training_sample(files)
        game_places(point, sample)
        late_threes = calibration_threes(point, shots)
        deep = deep_rates(curves.rate[q, four], curves.rate_at_base[q])
        x, tuned = measure(sample, point.fit, fitted.player_ids, deep, multiple)
    with stage("checks on the measured rates"):
        simulation = check_simulation(x)
        no_line["measured_rates"] = check_no_line(
            x.rates, a2=x.a2, a3=x.a3, where="the measured rates"
        )
    with stage("bootstrap draws and their game weights"):
        draws = calibration_draws(point, sample, n_draws)
    with stage("test on real games"):
        tested, cells = real_game_test(files, x, sample.possessions)
    with stage("results"):
        main, table = main_result(x, assumptions), result_table(x)
        endings = possession_endings(x)
    with stage("intervals"):
        intervals = bootstrap(point, sample, x, multiple, draws)
    numbers = {
        "settings": {
            "train_seasons": TRAIN_SEASONS,
            "test_season": TEST_SEASON,
            "seed": SEED,
            "main_state": {
                "seconds_left": MAIN_S,
                "deficit": MAIN_DEFICIT,
                "shot_clock": SHOT_CLOCK,
            },
            "main_foul_rule": MAIN_RULE,
            "lines_ft": {4: FOUR_FT, **dict(WHAT_IF_LINES)},
            "look_grid": LOOK_GRID,
            "simulated_games": N_GAMES,
            "assumptions": assumptions,
        },
        "sample": {**sample_numbers(sample), "calibration_threes": late_threes},
        "rates": asdict(x.rates),
        "moves": move_numbers(x),
        "tuning": {
            "a2": tuned.a2,
            "a3": tuned.a3,
            "log_loss": [
                {"a2": a2, "a3": a3, "log_loss": loss} for (a2, a3), loss in tuned.log_loss.items()
            ],
        },
        "checks": {
            "layout": layouts,
            "last_shot": last_shot,
            "no_line_change_pct_points": no_line,
            "calibration_values_matched": matched,
            "simulation": simulation,
        },
        "real_game_test": tested,
        "main_result": main,
        "table": table,
        "possession_endings": endings,
        "bootstrap": intervals,
    }
    return Results(cells, plain(numbers))


def check_numbers(numbers: Numbers, pinned: Numbers) -> None:
    """Compare the results with the pinned file; exit on the first one that differs."""
    skipped = {"_about"}
    if numbers["bootstrap"]["n_draws"] != N_DRAWS:
        skipped.add("bootstrap")
        print(
            f"\nskipped the pinned intervals: they need {N_DRAWS} draws, and this run used "
            f"{numbers['bootstrap']['n_draws']} draws"
        )
    check = QuietChecker()
    check.compare(
        NUMBERS.name,
        *({k: v for k, v in side.items() if k not in skipped} for side in (numbers, pinned)),
    )
    print(f"\nall {check.passed} compared values match {NUMBERS.name}")


def write_numbers(numbers: Numbers) -> None:
    """Write the pinned file."""
    about = (
        "Every number of part 2's late-game solver. part2_solver.py recomputes each one from "
        "nba_data (shufinskiy) and exits if any differs. Keys that end in _pct_points are in "
        "percentage points, and a change is in percentage points of win chance. Make rates, shares "
        "and looks per second are probabilities, h is turnovers per second, k is in seconds and "
        "log loss is in nats. In real_game_test the gaps and the trailing bias are predicted minus "
        "actual, and average_gap is the mean size of the cells' gaps. In checks/simulation a gap "
        "is simulated minus exact. "
        "The bootstrap section needs the full number of draws; the rest does not."
    )
    NUMBERS.write_text(json.dumps({"_about": about, **numbers}, indent=2) + "\n")
    print(f"\nwrote {NUMBERS.name}")


# --- the printed results --------------------------------------------------------------------


def _change(row: Numbers, ends: Numbers | None = None) -> str:
    text = f"{row['change_pct_points']:+.2f}"
    if ends is None:
        return text
    return text + " [{low:+.2f}, {high:+.2f}]".format(**ends["change_pct_points"])


def _describe_tuning(numbers: Numbers) -> list[str]:
    """The tuned pair of look rates, how sure it is, and whether it sits at an edge of the grid."""
    tuning, boot = numbers["tuning"], numbers["bootstrap"]
    losses = [row["log_loss"] for row in tuning["log_loss"]]
    first, *others = sorted(boot["chosen_pairs"], key=lambda row: -row["draws"])
    out = [
        f"Looks per second: {tuning['a2']:g} at a two, {tuning['a3']:g} at a three, the pair with "
        f"the lowest log loss, {min(losses):.5f} nats",
        f"  The highest log loss of the {len(losses)} pairs is {max(losses):.5f} nats.",
        "  Pairs that the draws chose, a2 and a3: "
        + ", ".join(
            [
                f"{first['a2']:g} and {first['a3']:g} in {first['draws']} draws",
                *(f"{row['a2']:g} and {row['a3']:g} in {row['draws']}" for row in others),
            ]
        ),
    ]
    grid = numbers["settings"]["look_grid"]
    for name in ("a2", "a3"):
        for end, value in (("smallest", grid[0]), ("largest", grid[-1])):
            if tuning[name] == value:
                out.append(
                    f"  The tuned {name} is the {end} value tried, so a better one may lie past it."
                )
    return out


# What each count of sample/dropped is, in words, in the order of the file.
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


def _describe_sample(sample: Numbers) -> list[str]:
    """What the training files lack, the trips by foul code and the calibration's late threes."""
    trips, late = sample["trips_by_foul_code"], sample["calibration_threes"]
    codes = (f"{'no foul' if c == 'none' else f'code {c}'}: {n}" for c, n in trips.items())

    def share(where: str) -> str:
        part, whole = late[f"fitted{where}_late"], late[f"fitted{where}"]
        return f"{part} of {whole} ({100 * part / whole:.1f}%)"

    return [
        "\nWhat the training files lack or contradict (plays and possessions: 120 s or less left "
        "in the fourth quarter)",
        *(
            f"  {DROPPED[name]}: {count} of {sample['dropped_out_of'][name]}"
            for name, count in sample["dropped"].items()
        ),
        '  Free throws "1 of 2" within 8 points by the code of the foul behind them: '
        f"{sum(trips.values())} in all",
        f"    {', '.join(codes)}",
        "    Code 2 is a shooting foul. Codes 1 and 28 are personal fouls, the only ones behind k.",
        "  Threes of the calibration's fit that came in the last 120 s of the fourth quarter: "
        f"{share('')}, and from 32 to 34 ft {share('_32_to_34_ft')}",
    ]


def _describe_test(test: Numbers) -> list[str]:
    """The real-game test. After a failure it gives gaps only, and no win chance."""

    def row(label: str, r: Numbers) -> str:
        return (
            f"  {label}: average size {r['average_gap_pct_points']:.2f}, trailing by 1 to 6 "
            f"{r['trailing_bias_pct_points']:+.2f} ({r['possessions']} possessions)"
        )

    out = [
        f"\nTest on real games, {test['season']}: the solver "
        f"{'passed' if test['passed'] else 'failed'}. A gap is the predicted minus the actual win "
        "share. The average size of the gaps and the mean gap when trailing by 1 to 6 may each be "
        f"at most {test['max_gap_pct_points']:g} points in size.",
        row("solver", test),
        row("solver in which any defense may foul", test["any_defense"]),
        row("training win share as the prediction", test["training_win_share"]),
        *(row(f"solver on {s}", r) for s, r in test["training_seasons"].items()),
        f"  games without a recorded winner: {test['games_without_winner']}",
        "  With 1 to 24 s left:",
    ]
    for deficit, r in test["short_deficits"].items():
        start = "tied" if deficit == "0" else f"trailing by {deficit}"
        line = f"    {start}, {r['possessions']} possessions: "
        if r["possessions"] == 0:
            line += "none to compare"
        elif test["passed"]:
            line += (
                f"predicted {r['predicted_pct_points']:.2f}, actual {r['actual_pct_points']:.2f}"
            )
        else:
            gap = r["predicted_pct_points"] - r["actual_pct_points"]
            line += f"predicted minus actual {gap:+.2f}"
        out.append(line)
    return out


def describe(numbers: Numbers) -> str:
    """The results in words and tables, for reading in a terminal.

    If the solver failed the test on real games, only changes between rule sets are given. Those of
    the possession endings are from A, so a shot that A lacks changes by its whole share.
    """
    passed = numbers["real_game_test"]["passed"]
    boot, main, state = numbers["bootstrap"], numbers["main_result"], numbers["settings"]
    ends = boot["main_result"]
    out = [
        "",
        f"Win chances, their changes and the gaps are in percentage points. Brackets are 95% "
        f"intervals over {boot['n_draws']} draws.",
        "\nRates, 120 s or less left and within 8 points",
    ]
    for name, value in numbers["rates"].items():
        n = numbers["sample"]["counts"][name]
        form = "g" if name == "k" else ".4f"
        low, high = (f"{boot['rates'][name][end]:{form}}" for end in ("low", "high"))
        of = ", ".join(f"{count} {what}" for what, count in n.items())
        out.append(f"  {name}: {value:{form}} [{low}, {high}] ({of})")
    out.append("Log-odds moves of late threes")
    for name, value in numbers["moves"]["log_odds"].items():
        low, high = (boot["moves"][name][end] for end in ("low", "high"))
        out.append(f"  move of {name}: {value:+.3f} [{low:+.3f}, {high:+.3f}]")
    out += _describe_tuning(numbers)
    out += _describe_sample(numbers["sample"])
    simulated = (
        f"{name} {row['gap_pct_points']:+.2f} (standard error "
        f"{row['standard_error_pct_points']:.2f})"
        for name, row in numbers["checks"]["simulation"].items()
    )
    out.append(
        f"\nSimulated minus exact win chance, over {state['simulated_games']} games from the main "
        f"state: {', '.join(simulated)}"
    )
    out += _describe_test(numbers["real_game_test"])

    at = state["main_state"]
    out.append(
        f"\nMain result: the change from a four at {state['lines_ft']['4']:g} ft, trailing by "
        f"{at['deficit']} with {at['seconds_left']} s left and the ball just gained"
    )
    if not passed:
        out.append(
            "  The solver failed the test above, so these are changes between rule sets only."
        )

    def levels(row: Numbers) -> str:
        return f", from {row['A_pct_points']:.2f} to {row['B_pct_points']:.2f}" if passed else ""

    for label, foul in (
        ("only a trailing defense fouls", "trailing"),
        ("any defense may foul", "any"),
    ):
        out.append(f"  {label}: {_change(main[foul], ends[foul])}{levels(main[foul])}")
    out += [
        f"  new look worth three: {_change(main['worth_three'], ends['worth_three'])}",
        f"  no late-game move, an optimistic case: {_change(main['no_move'])}",
    ]
    for row in main["deep_looks"].values():
        out.append(f"  deep looks at {row['multiple_of_a3']:g} times a3: {_change(row)}")
    for foul, row in main["range_over_pairs"].items():
        lowest, highest = (
            f"{_change(row[end])} (a2 {row[end]['a2']:g}, a3 {row[end]['a3']:g})"
            for end in ("lowest", "highest")
        )
        out.append(f"  over all 25 pairs, {foul} defense fouls: {lowest} to {highest}")

    out.append("\nChange from A to B by seconds left and deficit: trailing defense fouls, any may")
    missed = boot["table_rows_outside_interval"]
    if missed["trailing"] or missed["any"]:
        out.append(
            f"  The change lies outside its interval in {missed['trailing']} of {missed['rows']} "
            f"rows when a trailing defense fouls and {missed['any']} of {missed['rows']} when any "
            "defense may."
        )
    for seconds, rows in numbers["table"].items():
        for deficit, row in rows.items():
            both = (
                f"{_change(row[foul], boot['table'][seconds][deficit][foul]):<24}"
                for foul in FOUL_RULES
            )
            out.append(f"  {seconds:>3} {deficit:>2}  {' '.join(both)}".rstrip())
    out += [
        "\nChange from A to C and D, trailing defense fouls: " + ", ".join(SCENARIOS),
        "  The make rates of the five and the six are assumed, so these changes have no intervals.",
    ]
    for seconds, rows in numbers["table"].items():
        for deficit, row in rows.items():
            r = row["trailing"]
            cells = (
                f"{s} "
                + " ".join(
                    f"{r[f'{s}_{scenario}_pct_points'] - r['A_pct_points']:+.2f}"
                    for scenario in SCENARIOS
                )
                for s in "CD"
            )
            out.append(f"  {seconds:>3} {deficit:>2}  {'  '.join(cells)}")
    endings = numbers["possession_endings"]
    shares, games = endings["shares"], f"{endings['simulated_games']} simulated games"
    if passed:
        out.append(f"\nHow the first possession ends from the main state, % of {games}")
        for name, of_set in shares.items():
            cells = (f"{kind} {100 * share:.1f}%" for kind, share in of_set.items())
            out.append(f"  {name.replace('_', ' ')}: {', '.join(cells)}")
    else:
        out.append(
            "\nChange from A in how the first possession ends from the main state, in percentage "
            f"points ({games})"
        )
        for name, of_set in shares.items():
            if name != "A":
                cells = (
                    f"{kind} {100 * (share - shares['A'].get(kind, 0)):+.1f}"
                    for kind, share in of_set.items()
                )
                out.append(f"  {name.replace('_', ' ')}: {', '.join(cells)}")
    if passed:
        out.append("\nWin chances under A and B, trailing defense fouls")
        for seconds, rows in numbers["table"].items():
            for deficit, row in rows.items():
                r = row["trailing"]
                out.append(
                    f"  {seconds:>3} {deficit:>2}  {r['A_pct_points']:.2f} {r['B_pct_points']:.2f}"
                )
    return "\n".join(out)


def render(out_dir: Path, results: Results) -> None:
    """Draw both figures from the numbers as they are in the file."""
    table, boot = results.numbers["table"], results.numbers["bootstrap"]["table"]

    def column(seconds: int, foul: str, end: str | None = None) -> NDArray[np.float64]:
        """Change from A to B by deficit, or one end of its interval."""
        of = (table if end is None else boot)[str(seconds)]
        cells = (of[str(deficit)][foul]["change_pct_points"] for deficit in DEFICITS)
        return np.array([cell if end is None else cell[end] for cell in cells])

    figures = {
        "solver-check": solver_check_figure(results.cells),
        "comeback-gain": comeback_gain_figure(
            list(DEFICITS),
            {
                s: CurveBand(
                    label=f"{s} s left",
                    center=column(s, MAIN_RULE),
                    low=column(s, MAIN_RULE, "low"),
                    high=column(s, MAIN_RULE, "high"),
                )
                for s in TABLE_S
            },
            also={s: column(s, "any") for s in TABLE_S},
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        path = out_dir / f"{name}.webp"
        figure.savefig(path, dpi=DPI, format="webp")
        print(f"wrote {path} ({path.stat().st_size} bytes)")


def main(argv: Sequence[str] | None = None) -> None:
    """Run everything, check or write the numbers, then print them and draw the figures."""
    ap = argparse.ArgumentParser(description="Run part 2's late-game solver and check its numbers.")
    ap.add_argument("--raw-dir", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--out-dir", type=Path, default=REPO / "runs" / "part2")
    ap.add_argument("--n-draws", type=int, default=N_DRAWS, help="bootstrap draws")
    ap.add_argument("--update-numbers", action="store_true", help=f"write {NUMBERS.name}")
    args = ap.parse_args(argv)
    if args.n_draws < 1:
        raise SystemExit("--n-draws must be at least 1")
    if args.update_numbers and args.n_draws != N_DRAWS:
        raise SystemExit(f"--update-numbers needs {N_DRAWS} draws")
    if not args.update_numbers and not NUMBERS.is_file():
        raise SystemExit(f"{NUMBERS.name} does not exist; --update-numbers writes it")
    assumptions = read_assumptions(ASSUMPTIONS)

    with stage("rules and checksums"):
        files = find_files(args.raw_dir)
        check_rules_are_public()
        for pin in PINS:
            verify_file(files[pin.source, pin.season], pin.sha256)
    results = run_all(files, args.raw_dir, assumptions, args.n_draws)
    if args.update_numbers:
        write_numbers(results.numbers)
    else:
        check_numbers(results.numbers, json.loads(NUMBERS.read_text()))
    print(describe(results.numbers))
    render(args.out_dir, results)


if __name__ == "__main__":
    main()
