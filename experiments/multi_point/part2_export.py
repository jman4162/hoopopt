"""Turn the late-game solver's numbers into a compact table for a browser tool and a blog post.

Reads part2_solver_numbers.json and, for the reference value of a three, part2_numbers.json. It
opens no raw data. From the rates, moves and looks in the first file it solves every rule set of
part2_solver.py again, with the functions of that script. It needs the same installed packages.

Writes part2_explorer.json, which has two parts:

- "rule_sets" has win chances by seconds left and deficit for the team with the ball, with a full
  shot clock (24 s) and fouls on purpose by a trailing defense only: before it acts, if it waits and
  if it takes each shot.
- "after_the_run" has results that were computed after the solver's results were known. They are not
  in the preregistered rules. Three cover 24, 60 and 120 s left: a four worth 100% and 90% of a
  three, the points of deficit that the four is worth, and win chances of a team that has the ball
  and is tied or ahead. "seconds_four_is_best" counts the seconds in which taking the four beats the
  other shots and waiting. "shot_breakdown" has the win chance of a three and of a four at the main
  state, split by make and rebound. There the shot clock is 14 s after an offensive rebound.

Units: "rule_sets" has whole thousandths of a percentage point. Rounded to tenths, halves up, each
value gives what the solver's exact value gives. The few that would not, because rounding to
thousandths had lifted them onto a tie, are stored one thousandth lower. Values in "after_the_run"
have 4 decimals: win chances in percentage points, make_rate_pct in percent and points of deficit in
points on the scoreboard. Only the factors of "shot_breakdown" are probabilities, with 6 decimals,
and the counts of seconds are whole. There a value is rounded once, as the file's contents are put
together, so a total or a change is worked out before rounding. "_about" in the file says how each
part is indexed.

Checks: all the files that it reads must exist. The win chances under A, B, C and D must match every
row of the solver's table within 1e-5 percentage points, and so must those under A when any defense
may foul. The first that does not stops the script, which names the row. Every value of "rule_sets"
must round to the right tenth. Each total of "shot_breakdown" must be the solver's value of that
shot within 1e-9 as a probability. The result is then compared with part2_explorer.json, and the
first value that differs stops the script. With --update it writes the file instead of comparing.

Run from the repo root:

    uv run python experiments/multi_point/part2_export.py [--update]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from part2_calibration import Checker
from part2_solver import (
    CALIBRATION_NUMBERS,
    DEFICITS,
    MAIN_DEFICIT,
    MAIN_RULE,
    MAIN_S,
    NUMBERS,
    SCENARIOS,
    TABLE_S,
    DeepRates,
    Inputs,
    Numbers,
    points_at,
    runs,
    solve_both,
    with_and_without,
    zones,
)

from hoopopt.simulation.endgame import (
    MARGIN_CAP,
    REBOUND_CLOCK,
    SHOT_CLOCK,
    Moves,
    Solution,
    solve,
)
from hoopopt.simulation.rates import LateRates

EXPLORER = Path(__file__).resolve().parent / "part2_explorer.json"

SECONDS = (*range(1, 25), *range(25, 121, 5))  # every second, then every fifth
TABLE_TOL = 1e-5  # percentage points; the numbers file holds its rates to 8 decimals

# After the run
FOUR_WORTH_PCT = (100, 90)  # value of the four, as a percentage of the calibration's three
GAINED_AT = range(1, 10)  # deficits for points_of_deficit
TODAY_AT = range(14)  # whole deficits between which today's win chances are interpolated
LEADS = range(9)
BEST_AT_S = np.arange(4, 121)  # every second before the end rates apply
BEST_MARGINS = range(-8, 9)  # of the team with the ball
BREAKDOWN_TOL = 1e-9  # probability

ABOUT = (
    "Win chances from part 2's late-game solver, for the team with the ball and 24 s on the shot "
    "clock. part2_export.py solves the rule sets again from part2_solver_numbers.json and "
    "part2_numbers.json, and exits if a value differs. Only a trailing defense fouls on purpose, "
    "except in main_state_any. A is today's rules, B adds a four at 33 ft, C adds a five at 36 ft "
    "to B, and D adds a six at 40 ft to C. The make rates of the five and the six are assumed, at "
    "an optimistic, a central and a pessimistic level. "
    "rule_sets: the team with the ball trails. Values are whole numbers in thousandths of a "
    "percentage point. Rounded to one decimal of a percentage point, halves up, each gives what "
    "the solver's exact value gives. For that, values that rounding to thousandths had lifted onto "
    "a tie, such as 8.3499 to 8.350, are stored one thousandth lower. Round the whole numbers, "
    "because a tie can turn into slightly less when it is divided. "
    "win and wait are indexed [seconds][deficit] and shot is indexed [shot][seconds][deficit], "
    "in the order of seconds (left in the game), deficits "
    "(points behind) and shots (what a make is worth). win is the chance at the start of the "
    "second, before it is known whether the team loses the ball or gets a look. wait is the "
    "chance if it keeps the ball for this second without shooting, and shot the chance if it "
    "takes that shot now. With 1 s left every shot is open and waiting loses, so wait is 0 there. "
    "after_the_run: these results were computed after the solver's results were known and are "
    "not in the preregistered rules. Keys that end in _pct_points are in percentage points with 4 "
    "decimals, and a change is B minus A before rounding. The tables by seconds left cover 24, 60 "
    "and 120 s left. four_worth_pct_of_three has runs in which the four of B is worth 100% or 90% "
    "of the median shooter's average three. There make_rate_pct, with 4 decimals, is the make "
    "rate of the four in percent before the late-game moves, table is by seconds left and "
    "deficit, and main_state_any is 24 s left and trailing by 4 when any defense may foul. "
    "points_of_deficit, by seconds left and deficit, is in points on the scoreboard with 4 "
    "decimals: the deficit minus the one at which A gives the win chance that B gives here, "
    "interpolated between whole deficits. offense_ahead is by seconds left and the lead of the "
    "team with the ball, from 0 for a tie. "
    "seconds_four_is_best is by the margin of the team with the ball under B, from -8 (behind) to "
    "8 (ahead). It counts the seconds from 4 to 120 s left, 117 in all, in which taking the four "
    "now gives a higher win chance than the two, the three and waiting: the four is the best "
    "choice if every shot is open. It leaves out that a trailing defense may foul first. "
    "shot_breakdown splits the win chance of taking a shot now, 24 s left and trailing by 4, for "
    "the three under A and the four under B. make_rate, after the late-game move, rebound_rate, "
    "the share of misses that the offense rebounds, and the after_ values, the team's win chances "
    "with 23 s left, are probabilities with 6 decimals. The team has 14 s on the shot clock after "
    "an offensive rebound. The from_ values are the products, in percentage points with 4 "
    "decimals, and total is their sum before rounding."
)


# --- solving again --------------------------------------------------------------------------


def inputs(numbers: Numbers) -> Inputs:
    """What the solver was given in its run, from its numbers file."""
    moves, tuning = numbers["moves"], numbers["tuning"]
    before = {name: row["before"] for name, row in moves["deep_make_rates"].items()}
    what_if = {
        level: {5: before[f"five_{level}"], 6: before[f"six_{level}"]} for level in SCENARIOS
    }
    multiple = numbers["settings"]["assumptions"]["deep_look_multiple_of_a3"]["value"]
    return Inputs(
        rates=LateRates(**numbers["rates"]),
        moves=Moves(**moves["log_odds"]),
        deep=DeepRates(before["four"], what_if),
        a2=tuning["a2"],
        a3=tuning["a3"],
        deep_look=multiple * tuning["a3"],
    )


def grids(solution: Solution) -> dict[str, NDArray[np.float64]]:
    """Win chances, as probabilities, of a trailing offense with a full shot clock.

    ``win`` and ``wait`` are by second and deficit, and ``shot`` by zone, second and deficit. The
    rates of the shot clock's last second do not apply, so ``shot`` uses index 0 of that axis.
    """
    t, margin = np.ix_(SECONDS, MARGIN_CAP - np.array(DEFICITS))
    return {
        "win": solution.win[t, SHOT_CLOCK, margin],
        "wait": solution.wait_value[t, SHOT_CLOCK, margin],
        "shot": np.stack(
            [solution.shot_value[t, 0, zone, margin] for zone in range(len(solution.zones))]
        ),
    }


def check_table(win: NDArray[np.float64], table: Numbers, foul: str, name: str) -> None:
    """Exit unless ``win``, from ``grids``, has the values of ``name`` in the solver's table."""
    for seconds in TABLE_S:
        for deficit in DEFICITS:
            got = 100 * float(win[SECONDS.index(seconds), DEFICITS.index(deficit)])
            gap = abs(got - table[str(seconds)][str(deficit)][foul][f"{name}_pct_points"])
            if not gap <= TABLE_TOL:
                raise SystemExit(
                    f"CHECK FAILED  {NUMBERS.name}/table/{seconds}/{deficit}/{foul}/"
                    f"{name}_pct_points: off by {gap:.3g} percentage points"
                )


def thousandths(chance: NDArray[np.float64]) -> NDArray[np.int64]:
    """Probabilities as whole thousandths of a percentage point, to be rounded again to tenths.

    Rounding can lift a value onto a tie, such as 8.3499 to 8.350, which then rounds up to 8.4. Such
    a value is stored one thousandth lower.
    """
    stored = np.rint(100_000 * chance).astype(np.int64)
    return stored + np.sign(_exact_tenths(chance) - _stored_tenths(stored))


def _exact_tenths(chance: NDArray[np.float64]) -> NDArray[np.int64]:
    """Probabilities in tenths of a percentage point, halves up."""
    return np.floor(1000 * chance + 0.5).astype(np.int64)


def _stored_tenths(stored: NDArray[np.int64]) -> NDArray[np.int64]:
    """The same from whole thousandths."""
    return (stored + 50) // 100


def check_tenths(stored: NDArray[np.int64], chance: NDArray[np.float64], label: str) -> None:
    """Exit unless each stored value rounds to the same tenth of a point as the exact one."""
    wrong = int(np.sum(_stored_tenths(stored) != _exact_tenths(chance)))
    if wrong:
        raise SystemExit(
            f"CHECK FAILED  {label}: {wrong} values do not round to the tenth of a percentage "
            "point that the exact ones do"
        )


def rule_sets(x: Inputs, table: Numbers) -> list[Numbers]:
    """Every rule set's win chances in whole thousandths of a percentage point.

    Exits if one differs from the solver's ``table`` or rounds to another tenth than the exact one.
    """
    rows = []
    for name, shots_on_offer in runs(x).items():
        values = grids(solve(x.rates, shots_on_offer, foul=MAIN_RULE))
        check_table(values["win"], table, MAIN_RULE, name)
        row: Numbers = {"id": name, "shots": [zone.points for zone in shots_on_offer]}
        for key, chance in values.items():
            stored = thousandths(chance)
            check_tenths(stored, chance, f"rule_sets/{name}/{key}")
            row[key] = stored.tolist()
        rows.append(row)
    return rows


# --- after the run --------------------------------------------------------------------------


def four_worth(x: Inputs, pct: int, three: float) -> Numbers:
    """A and B when a four is worth ``pct`` percent of ``three``, the points of an average three."""
    make_rate = pct / 100 * three / 4
    changed = replace(x, deep=replace(x.deep, four=make_rate))
    both = solve_both(changed, MAIN_RULE)
    return {
        "make_rate_pct": 100 * make_rate,
        "table": {t: {d: with_and_without(both, t, d) for d in DEFICITS} for t in TABLE_S},
        "main_state_any": with_and_without(solve_both(changed, "any")),
    }


def points_of_deficit(both: tuple[Solution, Solution], seconds: int) -> Numbers:
    """By deficit, how many points closer today's rules give the win chance that B gives there.

    NaN, which the file cannot hold, if that chance lies outside today's range of deficits.
    """
    a, b = both
    today = [-points_at(a, seconds, deficit) for deficit in TODAY_AT]  # rises with the deficit

    def same_as(chance: float) -> float:
        return float(np.interp(-chance, today, TODAY_AT, left=math.nan, right=math.nan))

    return {deficit: deficit - same_as(points_at(b, seconds, deficit)) for deficit in GAINED_AT}


def seconds_four_is_best(b: Solution) -> Numbers:
    """By margin under B, the seconds of ``BEST_AT_S`` in which the four beats all other choices.

    The others are the two, the three and waiting with a full shot clock. Every shot counts as open.
    """

    def count(margin: int) -> int:
        at = margin + MARGIN_CAP
        two, three, four = b.shot_value[BEST_AT_S, 0, :, at].T
        wait = b.wait_value[BEST_AT_S, SHOT_CLOCK, at]
        return int(np.sum((four > two) & (four > three) & (four > wait)))

    return {margin: count(margin) for margin in BEST_MARGINS}


def shot_breakdown(solution: Solution, points: int) -> Numbers:
    """The win chance of a shot worth ``points`` at the main state, by what becomes of it.

    For a three or a deep shot, which draw no shooting fouls. Rounded, with its factors as
    probabilities and its products in percentage points. Exits if the total is not the solver's.
    """
    place = [zone.points for zone in solution.zones].index(points)
    zone, after = solution.zones[place], MAIN_S - 1
    make, rebound = zone.rate_must, zone.rebound  # trailing by 3 or more with 4 to 24 s left
    made = 1 - float(solution.win_chance(after, MAIN_DEFICIT - points))
    own_ball = float(solution.win_chance(after, -MAIN_DEFICIT, REBOUND_CLOCK))
    other_ball = 1 - float(solution.win_chance(after, MAIN_DEFICIT))
    products = {
        "from_make": make * made,
        "from_offensive_rebound": (1 - make) * rebound * own_ball,
        "from_defensive_rebound": (1 - make) * (1 - rebound) * other_ball,
    }
    total = sum(products.values())
    gap = abs(total - solution.shot_value[MAIN_S, 0, place, MARGIN_CAP - MAIN_DEFICIT])
    if not gap <= BREAKDOWN_TOL:
        raise SystemExit(
            f"CHECK FAILED  shot_breakdown of the shot worth {points}: the total is off by "
            f"{gap:.3g} as a probability"
        )
    factors = {
        "make_rate": make,
        "after_make": made,
        "after_offensive_rebound": own_ball,
        "after_defensive_rebound": other_ball,
        "rebound_rate": rebound,
    }
    return {
        **{key: round(value, 6) for key, value in factors.items()},
        **{key: round(100 * value, 4) for key, value in products.items()},
        "total": round(100 * total, 4),
    }


def after_the_run(x: Inputs, three: float) -> Numbers:
    """Results that the preregistered rules do not have, rounded as in the file."""
    both = solve_both(x, MAIN_RULE)
    a, b = both
    results = {
        "four_worth_pct_of_three": {pct: four_worth(x, pct, three) for pct in FOUR_WORTH_PCT},
        "points_of_deficit": {t: points_of_deficit(both, t) for t in TABLE_S},
        "offense_ahead": {
            t: {lead: with_and_without(both, t, -lead) for lead in LEADS} for t in TABLE_S
        },
        "seconds_four_is_best": seconds_four_is_best(b),
    }
    return {
        **four_decimals(results),
        "shot_breakdown": {
            "three_under_A": shot_breakdown(a, 3),
            "four_under_B": shot_breakdown(b, 4),
        },
    }


def four_decimals(value: Any) -> Any:
    """Nested results as JSON types, with floats rounded to 4 decimals."""
    if isinstance(value, Mapping):
        return {str(key): four_decimals(v) for key, v in value.items()}
    return round(value, 4)


# --- putting it together --------------------------------------------------------------------


def export(numbers: Numbers, calibration: Numbers) -> Numbers:
    """The file's contents, from the two numbers files. Exits if a solved value has changed."""
    x, table = inputs(numbers), numbers["table"]
    rows = rule_sets(x, table)
    any_defense = solve(x.rates, zones(x, "A"), foul="any")
    check_table(grids(any_defense)["win"], table, "any", "A")
    three = calibration["point_estimates"]["shooters"]["median"]["e_ref"]
    return {
        "_about": ABOUT,
        "seconds": list(SECONDS),
        "deficits": list(DEFICITS),
        "rule_sets": rows,
        "after_the_run": after_the_run(x, three),
    }


def to_text(result: Numbers) -> str:
    """Compact JSON with a line for each rule set and each entry of ``after_the_run``."""

    def compact(value: Any) -> str:
        return json.dumps(value, separators=(",", ":"), allow_nan=False)

    def pairs(values: Numbers) -> str:
        return ",\n".join(f"{compact(key)}:{compact(value)}" for key, value in values.items())

    head = {k: v for k, v in result.items() if k not in ("rule_sets", "after_the_run")}
    rows = ",\n".join(map(compact, result["rule_sets"]))
    after = pairs(result["after_the_run"])
    return f'{{\n{pairs(head)},\n"rule_sets":[\n{rows}\n],\n"after_the_run":{{\n{after}\n}}\n}}\n'


def main(argv: Sequence[str] | None = None) -> None:
    """Solve again, check against the solver's table, then check or write the explorer's file."""
    ap = argparse.ArgumentParser(description="Export the late-game solver's win chances.")
    ap.add_argument("--update", action="store_true", help=f"write {EXPLORER.name}")
    args = ap.parse_args(argv)
    for path in (NUMBERS, CALIBRATION_NUMBERS):
        if not path.is_file():
            raise SystemExit(f"{path.name} does not exist; it is kept in the repo with this script")
    if not args.update and not EXPLORER.is_file():
        raise SystemExit(f"{EXPLORER.name} does not exist; --update writes it")

    result = export(json.loads(NUMBERS.read_text()), json.loads(CALIBRATION_NUMBERS.read_text()))
    print(f"the table of {NUMBERS.name} matches within {TABLE_TOL:g} percentage points")
    if args.update:
        EXPLORER.write_text(to_text(result))
        print(f"wrote {EXPLORER.name} ({EXPLORER.stat().st_size} bytes)")
    else:
        check = Checker()
        check.compare(EXPLORER.name, result, json.loads(EXPLORER.read_text()))
        print(f"all {check.passed} compared values match {EXPLORER.name}")


if __name__ == "__main__":
    main()
