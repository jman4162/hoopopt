"""Place the four-point line with the player-adjusted model, and check every number of part 2.

The rules are "Amendment 1" of preregistration.md, with its "Recovery check". The script

1. refuses to run if this is a git checkout with an origin/main branch and either of those
   commits is missing from it. Without that branch, as in a downloaded archive, it prints a
   note and goes on. It also stops if a raw nba_data file for 2020-21 to 2024-25 is missing or
   does not match its pinned checksum;
2. checks every set of shots it will fit (support limits, knots, hold-out bands) before the
   first fit;
3. fits the model to the training seasons, 2020-21 to 2023-24, and applies the line rule with
   a bootstrap of 1,000 draws that resample whole games;
4. runs the recovery check, the sensitivity runs and the one scoring of the 2024-25 hold-out;
5. compares every result with part2_numbers.json and exits with an error on the first one that
   differs. Only then does it print the results and draw the two figures.

With --update-numbers, step 5 writes the file instead of comparing.

If a fit raises, the script stops. No draw and no run is dropped or repeated.

Units: distances and radii are in feet, rates are probabilities, values are points per attempt
and margins are percentage points. "beyond" stands for a line farther out than every radius
searched. In the numbers file, "bootstrap" holds everything that depends on the draws and
"point_estimates" holds the rest. Each interval is a 95% percentile interval over the draws,
and its "estimate" is the full-data value.

The two reference shooters are the median and the 90th percentile ("p90") of the player
intercepts, weighted by attempts. Resampling spreads the intercepts and so raises the 90th
percentile's rates and e_ref in the draws. For that shooter, intervals are given for the line
and the margin only, where the two shifts nearly cancel.

Choices that the amendment leaves open:

- Support counts all normal-play training attempts, as in part 1, including the few from
  beyond the arc that the source labels as twos. The fits use threes only.
- Sensitivity run 3 changes the period-end cut and keeps the 34 ft support limit, because the
  amendment moves the limit in run 4 only. The limit that run 3's own counts would give is in
  its row.
- The alpha rows of run 7 report the margin at their own alpha. Every other row uses 0.9.
- A bin with no training threes has the prior mean as its binned rate in the hold-out check,
  which is the posterior mean with no attempts.

Figures, drawn for the median shooter, with the full-data fit as the curve and the 95%
bootstrap interval as the band: line-value.webp shows the expected points of a four-point
attempt from just beyond the line. accuracy-margin.webp shows the make rate there against the
rates needed to match 90% and 100% of a three. Its light blue area is the margin at 90%, and
its hollow markers are the raw make rates of the fitted shots in 1 ft bins.

Run from the repo root, after fetch_data.py has filled data/raw:

    uv run python experiments/multi_point/part2_calibration.py [--raw-dir DIR] [--out-dir DIR]
        [--n-boot N] [--update-numbers]

With --n-boot other than 1000, the bootstrap values are computed and printed but not compared.
--update-numbers needs 1,000 draws. Figures go to --out-dir, which defaults to runs/part2
(gitignored).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hoopopt.data.adapters import read_shots
from hoopopt.data.normalize import add_strata, filter_valid, to_shot_arrays
from hoopopt.data.provenance import PINNED_FILES, verify_file
from hoopopt.geometry import NBA_COURT
from hoopopt.reporting.plots import CurveBand, accuracy_margin_figure, line_value_figure
from hoopopt.shots.adjusted import (
    DEFAULT_KNOTS_FT,
    SD_GRID,
    SD_SLOPE_GRID,
    AdjustedDesign,
    AdjustedFit,
    CvResult,
    choose_sd,
    choose_sd_slope,
    corner_three,
)
from hoopopt.shots.binned import (
    EDGE_EPS,
    BinTable,
    bootstrap_bin_rates,
    fit_bins,
    support_limit_ft,
)
from hoopopt.shots.calibration import (
    CalibrationDraws,
    LineEstimate,
    ShooterCurves,
    accuracy_margin,
    bootstrap_calibration,
    line_radius,
    order_percentile,
    radius_grid,
    rate_just_beyond,
    required_rate,
    shooter_curves,
    summarize_line,
)
from hoopopt.shots.evaluation import (
    band_reliability,
    brier,
    log_loss,
    paired_difference,
    recovery_bias,
)
from hoopopt.shots.scenarios import WHAT_IF_EXPONENTS, what_if_line
from hoopopt.types import ShotArrays

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NUMBERS = HERE / "part2_numbers.json"

# The commits that fixed the rules. Both must be public before a real shot is fit.
RULE_COMMITS = {
    "461f69948a2da9e2485e93b88efa0ceef2635a01": "Amendment 1",
    "83b9eb37ee8f5ae2018ece95aac7a464f88b5cc8": "recovery check",
}

TRAIN_SEASONS = ("2020-21", "2021-22", "2022-23", "2023-24")
HOLDOUT_SEASON = "2024-25"
PINS = tuple(
    f
    for f in PINNED_FILES
    if f.source == "nba_data" and f.season in (*TRAIN_SEASONS, HOLDOUT_SEASON)
)

SEED = 20261218
N_BOOT = 1000
N_SIM = 200
N_FOLDS = 5
PERIOD_END_S = 3
OTHER_PERIOD_ENDS_S = (2, 5)
MIN_SUPPORT = 200
OTHER_MIN_SUPPORTS = (100, 400)
SUPPORT_START_FT = 24.0
SUPPORT_LIMIT_FT = 34.0
BIN_FT = 1.0  # bin width, and the width of the band just beyond the line
FIRST_LINE_FT = 25.0
ALPHA = 0.9
ALPHAS = (0.7, 0.8, 0.9, 1.0)
MARGIN_ALPHAS = (0.9, 1.0)
MEDIAN, P90 = 0.5, 0.9
SHOOTERS = {"median": MEDIAN, "p90": P90}
TABLE_FT = (25.0, 27.0, 29.0, 31.0, 33.0)
WHAT_IF_LINES = ((5, 36.0), (6, 40.0))  # points, feet
BANDS_FT = ((0.0, 28.0), (28.0, 32.0), (32.0, 34.0))
LOW, HIGH = 0.025, 0.975
FLOAT_TOL = 1e-7  # results are stored to 8 decimals
DPI = 200

Numbers = dict[str, Any]


class Checker:
    """Compare results with their pinned values and exit on the first mismatch."""

    def __init__(self) -> None:
        self.passed = 0

    def compare(self, label: str, got: Any, want: Any) -> None:
        """Compare nested dicts and lists leaf by leaf.

        Floats may differ by ``FLOAT_TOL``. Everything else, types included, must be equal.
        """
        if isinstance(got, dict) and isinstance(want, dict):
            if got.keys() != want.keys():
                self._fail(label, f"keys differ: {sorted(got.keys() ^ want.keys())}")
            for key in want:
                self.compare(f"{label}/{key}", got[key], want[key])
        elif isinstance(got, list) and isinstance(want, list):
            if len(got) != len(want):
                self._fail(label, f"got {len(got)} entries, expected {len(want)}")
            for i, (g, w) in enumerate(zip(got, want, strict=True)):
                self.compare(f"{label}/{i}", g, w)
        else:
            if isinstance(got, float) and isinstance(want, float):
                same = abs(got - want) <= FLOAT_TOL
            else:
                same = type(got) is type(want) and got == want
            if not same:
                self._fail(label, f"got {got!r}, expected {want!r}")
            self.passed += 1

    def _fail(self, label: str, reason: str) -> None:
        raise SystemExit(f"CHECK FAILED  {label}: {reason}")


# --- the shots ------------------------------------------------------------------------------


def check_rules_are_public() -> None:
    """Exit unless every commit in ``RULE_COMMITS`` is an ancestor of origin/main.

    A copy that is not a git checkout with that remote branch, such as a downloaded archive,
    gets a note instead.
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
            "cannot check that the rules were public before this run"
        )
        return
    missing = [
        f"{commit[:7]} ({name})"
        for commit, name in RULE_COMMITS.items()
        if git("merge-base", "--is-ancestor", commit, "origin/main").returncode != 0
    ]
    if missing:
        raise SystemExit(
            f"refusing to run on real shots: not on origin/main: {', '.join(missing)}. "
            "A shallow clone needs `git fetch --unshallow` first."
        )


@dataclass(frozen=True)
class Shots:
    """All valid shots of the five seasons, with the period-end flag at each cut.

    ``period_end`` maps a cut in whole recorded seconds to one flag per shot. ``rows`` and
    ``excluded`` count the rows read and the rows dropped, by reason.
    """

    arrays: ShotArrays
    period_end: Mapping[int, NDArray[np.bool_]]
    rows: int
    excluded: Mapping[str, int]


def check_game_labels(arrays: ShotArrays) -> None:
    """Exit if one game label appears in two seasons; a bootstrap would merge those games."""
    games = np.unique(arrays.game_id)
    pairs = np.unique(np.stack([arrays.game_id, arrays.season]), axis=1)
    if pairs.shape[1] != len(games):
        raise SystemExit("a game label appears in more than one season")


def load_fit_shots(raw_dir: Path) -> Shots:
    """Read the five pinned nba_data files, once the rules are public and the checksums match."""
    paths = [raw_dir / "shufinskiy" / f.filename for f in PINS]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"missing raw files: {missing}")
    check_rules_are_public()
    for pin, path in zip(PINS, paths, strict=True):
        verify_file(path, pin.sha256)
    raw = read_shots(paths)
    kept, excluded = filter_valid(raw, NBA_COURT)
    arrays = to_shot_arrays(add_strata(kept, period_end_s=PERIOD_END_S))
    check_game_labels(arrays)
    period_end = {
        cut: add_strata(kept, period_end_s=cut)["period_end"].to_numpy().astype(np.bool_)
        for cut in (PERIOD_END_S, *OTHER_PERIOD_ENDS_S)
    }
    return Shots(arrays=arrays, period_end=period_end, rows=raw.height, excluded=excluded)


def support_limit(data: Shots, *, cut_s: int, min_support: int) -> float:
    """Support limit in feet, from the normal-play training attempts under this cut."""
    normal = np.isin(data.arrays.season, TRAIN_SEASONS) & ~data.period_end[cut_s]
    shots = data.arrays.select(normal)
    table = fit_bins(shots.distance_ft, shots.made, bin_width_ft=BIN_FT, min_support=min_support)
    limit = support_limit_ft(table, start_ft=SUPPORT_START_FT)
    if limit is None:
        raise ValueError(f"the {SUPPORT_START_FT:g} ft bin has fewer than {min_support} attempts")
    return limit


def knots_for(limit_ft: float) -> tuple[float, ...]:
    """The preregistered knots with the last one moved to the support limit, in feet.

    Raises ``ValueError`` if that leaves the last two knots closer together than any two
    preregistered ones.
    """
    inner = DEFAULT_KNOTS_FT[:-1]
    smallest_gap = float(np.min(np.diff(DEFAULT_KNOTS_FT)))
    if limit_ft - inner[-1] < smallest_gap:
        raise ValueError(
            f"a support limit of {limit_ft:g} ft puts the last knot less than {smallest_gap:g} ft "
            f"past the knot at {inner[-1]:g} ft"
        )
    return (*inner, float(limit_ft))


def line_radii(limit_ft: float) -> NDArray[np.float64]:
    """Radii searched for a line, in feet: from 25 ft to one bin short of the support limit."""
    last = limit_ft - BIN_FT
    try:
        return radius_grid(FIRST_LINE_FT, last)
    except ValueError as err:
        raise ValueError(
            f"the farthest line, {last:g} ft, is not on the 0.05 ft grid from {FIRST_LINE_FT:g} ft"
        ) from err


@dataclass(frozen=True)
class FittedThrees:
    """The shots of one fit, its design and the radii (feet) searched for a line.

    ``player_ids`` lists the players in the order of the design's player codes.
    """

    shots: ShotArrays
    design: AdjustedDesign
    player_ids: NDArray[np.str_]
    radii_ft: NDArray[np.float64]


def fitted_threes(
    data: Shots, *, cut_s: int = PERIOD_END_S, limit_ft: float = SUPPORT_LIMIT_FT
) -> FittedThrees:
    """Normal-play training threes closer than ``limit_ft`` feet, ready to fit."""
    a = data.arrays
    shots = a.select(
        np.isin(a.season, TRAIN_SEASONS)
        & ~data.period_end[cut_s]
        & a.is_three
        & (a.distance_ft < limit_ft)
    )
    player_ids, code = np.unique(shots.shooter_id, return_inverse=True)
    design = AdjustedDesign(
        shots.distance_ft,
        corner_three(shots.y_ft),
        code,
        n_players=len(player_ids),
        knots_ft=knots_for(limit_ft),
    )
    return FittedThrees(shots, design, player_ids, line_radii(limit_ft))


def holdout_threes(data: Shots) -> ShotArrays:
    """Normal-play threes of the hold-out season closer than 34 ft."""
    a = data.arrays
    return a.select(
        (a.season == HOLDOUT_SEASON)
        & ~data.period_end[PERIOD_END_S]
        & a.is_three
        & (a.distance_ft < SUPPORT_LIMIT_FT)
    )


def check_designs(data: Shots) -> None:
    """Build every set of shots that will be fit or scored, so that a problem stops the run now.

    Uses locations, clocks and counts. No fit is run and no make rate is printed.
    """
    limit = support_limit(data, cut_s=PERIOD_END_S, min_support=MIN_SUPPORT)
    if limit != SUPPORT_LIMIT_FT:
        raise SystemExit(
            f"the rules are written for a support limit of {SUPPORT_LIMIT_FT:g} ft, and these "
            f"shots give {limit:g} ft"
        )
    main = fitted_threes(data)
    print(f"main run: {main.design.n} threes, support limit {limit:g} ft")
    for cut in OTHER_PERIOD_ENDS_S:
        print(f"period-end cut at {cut} s: {fitted_threes(data, cut_s=cut).design.n} threes")
    for min_support in OTHER_MIN_SUPPORTS:
        limit = support_limit(data, cut_s=PERIOD_END_S, min_support=min_support)
        n = fitted_threes(data, limit_ft=limit).design.n
        print(f"minimum support {min_support}: {n} threes, support limit {limit:g} ft")
    held = holdout_threes(data)
    binned_prediction(fit_bins(main.shots.distance_ft, main.shots.made), held.distance_ft)
    for low, high in BANDS_FT:
        n = int(np.sum((held.distance_ft >= low) & (held.distance_ft < high)))
        if n == 0:
            raise SystemExit(f"no hold-out threes from {low:g} to {high:g} ft")
    print(f"hold-out: {len(held)} threes")


# --- how results are written ----------------------------------------------------------------


def feet(radius_ft: float) -> float | str:
    """A line's radius for the numbers file: feet, or the word "beyond"."""
    return "beyond" if math.isinf(radius_ft) else float(radius_ft)


def line_text(radius_ft: float | str, last_ft: float) -> str:
    """The result of ``feet`` in words, for a search from 25 ft to ``last_ft`` feet."""
    if isinstance(radius_ft, str):
        return f"beyond {last_ft:g} ft"
    if radius_ft == FIRST_LINE_FT:
        return f"{radius_ft:g} ft or closer"
    return f"{radius_ft:g} ft"


def placed_text(line: LineEstimate, last_ft: float) -> str:
    """Where the rule puts the line, in words."""
    if line.at_least:
        return f"at least {line.placed_ft:g} ft"
    return line_text(line.placed_ft, last_ft)


def plain(value: Any, label: str = "result") -> Any:
    """``value`` as JSON types, with floats rounded to 8 decimals.

    Raises ``ValueError`` for NaN and infinity. A line beyond the range is already the word
    "beyond" by then, so any other infinity is a mistake.
    """
    if isinstance(value, Mapping):
        return {str(k): plain(v, f"{label}/{k}") for k, v in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [plain(v, f"{label}/{i}") for i, v in enumerate(value)]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} is {value}")
        return round(value, 8)
    return value


def interval(estimate: float, draws: NDArray[np.float64]) -> Numbers:
    """A full-data value with its 95% percentile interval over the draws."""
    return {
        "estimate": float(estimate),
        "low": order_percentile(draws, LOW),
        "high": order_percentile(draws, HIGH),
    }


def radius_index(radii_ft: NDArray[np.float64], radius_ft: float) -> int:
    """Position of a radius (feet) that is on the grid."""
    (index,) = np.flatnonzero(radii_ft == radius_ft)
    return int(index)


def margin_interval(
    curves: ShooterCurves,
    draws: CalibrationDraws,
    *,
    radius_ft: float,
    alpha: float,
    quantile: float,
) -> Numbers:
    """Accuracy margin at one radius, in percentage points, with its interval."""
    i, q = radius_index(curves.radii_ft, radius_ft), curves.quantiles.index(quantile)
    full = accuracy_margin(curves.rate[q, i], curves.e_ref[q], alpha=alpha)
    return interval(
        float(full), accuracy_margin(draws.rate[:, q, i], draws.e_ref[:, q], alpha=alpha)
    )


def full_data_line(curves: ShooterCurves, *, alpha: float, quantile: float) -> float:
    """Line radius of the full-data curve, in feet or infinity."""
    q = curves.quantiles.index(quantile)
    return line_radius(curves.radii_ft, 4 * curves.rate[q], float(alpha * curves.e_ref[q]))


def line_estimate(draws: CalibrationDraws, *, alpha: float, quantile: float) -> LineEstimate:
    """Line over the draws, searched up to the last radius of ``draws``."""
    return summarize_line(
        draws.line_draws(alpha=alpha, quantile=quantile), max_line_ft=float(draws.radii_ft[-1])
    )


def line_numbers(
    curves: ShooterCurves, draws: CalibrationDraws, *, alpha: float, quantile: float
) -> Numbers:
    """The line rule's result: where the line goes, its interval and the share beyond."""
    line = line_estimate(draws, alpha=alpha, quantile=quantile)
    return {
        "placed_ft": line.placed_ft,
        "at_least": line.at_least,
        "text": placed_text(line, float(draws.radii_ft[-1])),
        "median_ft": feet(line.median_ft),
        "low_ft": feet(line.low_ft),
        "high_ft": feet(line.high_ft),
        "share_beyond": line.share_beyond,
        "full_data_ft": feet(full_data_line(curves, alpha=alpha, quantile=quantile)),
    }


# --- the main run ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PointEstimates:
    """The full-data fit of the main run, with its results for the numbers file."""

    fitted: FittedThrees
    cv: CvResult
    fit: AdjustedFit
    curves: ShooterCurves
    numbers: Numbers


def what_if_numbers(curves: ShooterCurves, quantile: float) -> Numbers:
    """What-if rates and values of the five- and six-point lines for one shooter."""
    q = curves.quantiles.index(quantile)
    rows = {}
    for points, radius_ft in WHAT_IF_LINES:
        for scenario in WHAT_IF_EXPONENTS:
            case = what_if_line(
                scenario,
                points=points,
                radius_ft=radius_ft,
                rate_at_base=float(curves.rate_at_base[q]),
            )
            rows[case.label] = {
                "points": case.points,
                "radius_ft": case.radius_ft,
                "what_if_exponent": case.exponent,
                "what_if_make_rate": case.make_rate,
                "what_if_value": case.value,
                "required_rate": {
                    a: required_rate(curves.e_ref[q], alpha=a, points=points).item()
                    for a in MARGIN_ALPHAS
                },
            }
    return rows


def shooter_numbers(
    curves: ShooterCurves, quantile: float, line_alphas: Sequence[float]
) -> Numbers:
    """Full-data results of one reference shooter."""
    q = curves.quantiles.index(quantile)
    e_ref = curves.e_ref[q]
    by_radius = {}
    for radius_ft in TABLE_FT:
        rate = curves.rate[q, radius_index(curves.radii_ft, radius_ft)]
        by_radius[f"{radius_ft:g}"] = {
            "rate": rate,
            "value": 4 * rate,
            "margin_pct_points": {
                a: accuracy_margin(rate, e_ref, alpha=a).item() for a in MARGIN_ALPHAS
            },
        }
    return {
        "quantile": quantile,
        "intercept": curves.intercept[q],
        "e_ref": e_ref,
        "rate_at_33_5_ft": curves.rate_at_base[q],
        "required_rate": {a: required_rate(e_ref, alpha=a, points=4).item() for a in MARGIN_ALPHAS},
        "by_radius": by_radius,
        "full_data_line_ft": {
            a: feet(full_data_line(curves, alpha=a, quantile=quantile)) for a in line_alphas
        },
    }


def point_estimates(data: Shots) -> PointEstimates:
    """Choose sd, fit the training shots and describe both reference shooters. No bootstrap."""
    fitted = fitted_threes(data)
    shots, design = fitted.shots, fitted.design
    cv = choose_sd(
        design.distance_ft,
        design.corner,
        shots.made,
        design.player,
        shots.game,
        n_players=design.n_players,
        knots_ft=design.knots_ft,
        grid=SD_GRID,
        n_folds=N_FOLDS,
        seed=SEED,
    )
    fit = design.fit(shots.made, sd=cv.best)
    curves = shooter_curves(
        fit, design, radii_ft=fitted.radii_ft, quantiles=tuple(SHOOTERS.values())
    )
    numbers = {
        "counts": {
            "rows": data.rows,
            "excluded": data.excluded,
            "fitted_threes": design.n,
            "fitted_games": len(np.unique(shots.game)),
            "fitted_players": design.n_players,
        },
        "support_limit_ft": SUPPORT_LIMIT_FT,
        "farthest_line_ft": fitted.radii_ft[-1],
        "cross_validation": {"sd_grid": cv.grid, "log_loss": cv.log_loss, "chosen_sd": cv.best},
        "beta": fit.beta,
        "shooters": {
            "median": shooter_numbers(curves, MEDIAN, ALPHAS),
            "p90": shooter_numbers(curves, P90, (ALPHA,)),
        },
        "what_if": {name: what_if_numbers(curves, q) for name, q in SHOOTERS.items()},
    }
    return PointEstimates(fitted, cv, fit, curves, numbers)


@dataclass(frozen=True)
class MainRun:
    """The main run with its bootstrap draws and R1, with its results for the numbers file."""

    point: PointEstimates
    draws: CalibrationDraws
    r1: LineEstimate
    numbers: Numbers

    @property
    def n_boot(self) -> int:
        """Number of bootstrap draws; every other bootstrap uses the same number."""
        return len(self.draws.e_ref)


def main_run(data: Shots, n_boot: int) -> MainRun:
    """Point estimates, the bootstrap that resamples games, and R1."""
    point = point_estimates(data)
    curves, shots = point.curves, point.fitted.shots
    draws = bootstrap_calibration(
        point.fitted.design,
        shots.made,
        shots.game,
        sd=point.cv.best,
        radii_ft=point.fitted.radii_ft,
        quantiles=curves.quantiles,
        n_boot=n_boot,
        seed=SEED,
    )
    r1 = line_estimate(draws, alpha=ALPHA, quantile=MEDIAN)

    def margins(radius_ft: float, quantile: float) -> Numbers:
        return {
            a: margin_interval(curves, draws, radius_ft=radius_ft, alpha=a, quantile=quantile)
            for a in MARGIN_ALPHAS
        }

    m = curves.quantiles.index(MEDIAN)
    median_by_radius = {}
    for radius_ft in TABLE_FT:
        i = radius_index(curves.radii_ft, radius_ft)
        rate, rate_draws = curves.rate[m, i], draws.rate[:, m, i]
        median_by_radius[f"{radius_ft:g}"] = {
            "rate": interval(rate, rate_draws),
            "value": interval(4 * rate, 4 * rate_draws),
            "margin_pct_points": margins(radius_ft, MEDIAN),
        }
    numbers = {
        "n_boot": n_boot,
        "r1": {
            "alpha": ALPHA,
            "shooter": "median",
            "radius_ft": r1.placed_ft,
            "at_least": r1.at_least,
            "text": placed_text(r1, float(draws.radii_ft[-1])),
            "share_beyond": r1.share_beyond,
            "margin_pct_points": margins(r1.placed_ft, MEDIAN),
        },
        "lines": {a: line_numbers(curves, draws, alpha=a, quantile=MEDIAN) for a in ALPHAS},
        "median": {
            "e_ref": interval(curves.e_ref[m], draws.e_ref[:, m]),
            "rate_at_33_5_ft": interval(curves.rate_at_base[m], draws.rate_at_base[:, m]),
            "required_rate": {
                a: interval(
                    required_rate(curves.e_ref[m], alpha=a, points=4).item(),
                    required_rate(draws.e_ref[:, m], alpha=a, points=4),
                )
                for a in MARGIN_ALPHAS
            },
            "by_radius": median_by_radius,
        },
        "p90": {
            "by_radius": {
                f"{radius_ft:g}": {"margin_pct_points": margins(radius_ft, P90)}
                for radius_ft in TABLE_FT
            },
        },
    }
    return MainRun(point, draws, r1, numbers)


# --- recovery check -------------------------------------------------------------------------


def recovery_placement(margin_bias: float) -> str:
    """Where the write-up gives the bias, from the margin bias at alpha 0.9 in percentage points."""
    if abs(margin_bias) > 1.0:
        return "over 1 point in size: goes next to the headline margin"
    return "1 point or less in size: goes with the limitations"


def recovery_check(main: MainRun) -> Numbers:
    """Refit simulated outcomes on the real design and report the bias at R1."""
    radii = sorted({*TABLE_FT, main.r1.placed_ft})
    bias = recovery_bias(
        main.point.fitted.design,
        main.point.fit,
        radii_ft=radii,
        alphas=MARGIN_ALPHAS,
        quantile=MEDIAN,
        n_sim=N_SIM,
        seed=SEED,
    )

    def at(i: int) -> Numbers:
        return {
            "rate_bias": {"bias": bias.rate[i], "se": bias.rate_se[i]},
            "margin_bias_pct_points": {
                alpha: {"bias": bias.margin[a, i], "se": bias.margin_se[a, i]}
                for a, alpha in enumerate(MARGIN_ALPHAS)
            },
        }

    at_r1 = at(radii.index(main.r1.placed_ft))
    return {
        "n_sim": N_SIM,
        "radius_ft": main.r1.placed_ft,
        "e_ref_bias": bias.e_ref,
        **at_r1,
        "placement": recovery_placement(at_r1["margin_bias_pct_points"][ALPHA]["bias"]),
        "by_radius": {f"{radius:g}": at(i) for i, radius in enumerate(radii)},
    }


# --- hold-out -------------------------------------------------------------------------------


def bin_of(distance_ft: NDArray[np.float64]) -> NDArray[np.int64]:
    """Index of the 1 ft bin that holds each distance (feet), as ``fit_bins`` assigns it."""
    return np.asarray(np.floor(distance_ft / BIN_FT + EDGE_EPS), dtype=np.int64)


def binned_prediction(table: BinTable, distance_ft: NDArray[np.float64]) -> NDArray[np.float64]:
    """The binned model's make probability at each distance (feet).

    A bin with no attempts has the prior mean, its posterior mean with no data. Raises
    ``ValueError`` if a distance falls where the whole smoothing window is empty.
    """
    index = bin_of(distance_ft)
    rate = np.where(table.attempts > 0, table.smoothed_rate, table.prior_mean)
    empty = np.unique(index[np.isnan(rate[index])])
    if len(empty):
        raise ValueError(
            "the binned model has no training threes near these bins: "
            + ", ".join(f"{table.lower_ft[k]:g} ft" for k in empty)
        )
    return np.asarray(rate[index])


def draw_rates(
    main: MainRun,
    distance_ft: NDArray[np.float64],
    corner: NDArray[np.bool_],
    player: NDArray[np.int64],
) -> Iterator[NDArray[np.float64]]:
    """Each bootstrap draw's make probability of every shot, one draw at a time."""
    for beta, intercept in zip(main.draws.beta, main.draws.player_intercept, strict=True):
        fit = replace(main.point.fit, beta=beta, player_intercept=intercept)
        yield fit.predict(distance_ft, corner, player)


def hold_out_verdict(log_loss_difference: float, *, deep_band_inside: bool) -> str:
    """The sentence for the write-up, from the amendment's two failure conditions.

    ``log_loss_difference`` is the adjusted model's log loss minus the binned model's.
    """
    failures = []
    if log_loss_difference > 0:
        failures.append("The adjusted model has the higher log loss on the hold-out.")
    if not deep_band_inside:
        failures.append("Observed makes from 32 to 34 ft fall outside the 95% predictive interval.")
    if failures:
        return " ".join(failures)
    return (
        "The hold-out meets neither failure condition: the adjusted model's log loss is at or "
        "below the binned model's, and observed makes from 32 to 34 ft are inside the 95% "
        "predictive interval."
    )


def holdout_check(data: Shots, main: MainRun) -> Numbers:
    """Score the 2024-25 threes with the model fit on all training shots."""
    fitted, held = main.point.fitted, holdout_threes(data)
    distance, corner = held.distance_ft, corner_three(held.y_ft)
    position = {player: code for code, player in enumerate(fitted.player_ids.tolist())}
    player = np.array([position.get(p, -1) for p in held.shooter_id.tolist()], dtype=np.int64)
    table = fit_bins(fitted.shots.distance_ft, fitted.shots.made)
    adjusted = main.point.fit.predict(distance, corner, player)
    binned = binned_prediction(table, distance)

    scores: Numbers = {}
    for name, score in (("log_loss", log_loss), ("brier", brier)):
        a, b = score(adjusted, held.made), score(binned, held.made)
        difference = paired_difference(a, b, held.game, n_boot=main.n_boot, seed=SEED)
        scores[name] = {
            "adjusted": a.mean(),
            "binned": b.mean(),
            "adjusted_minus_binned": asdict(difference),
        }
    bands = band_reliability(
        distance,
        held.made,
        draw_rates(main, distance, corner, player),
        bands_ft=BANDS_FT,
        seed=SEED,
    )
    return {
        "season": HOLDOUT_SEASON,
        "shots": len(held),
        "games": len(np.unique(held.game)),
        "shots_by_new_players": int(np.sum(player == -1)),
        "shots_in_bins_without_training_threes": int(np.sum(table.attempts[bin_of(distance)] == 0)),
        **scores,
        "bands": [asdict(band) for band in bands],
        "verdict": hold_out_verdict(
            scores["log_loss"]["adjusted_minus_binned"]["estimate"],
            deep_band_inside=bands[-1].inside,
        ),
    }


# --- sensitivity runs -----------------------------------------------------------------------


def sensitivity_row(
    curves: ShooterCurves,
    draws: CalibrationDraws,
    *,
    alpha: float = ALPHA,
    shooter: str = "median",
    **extra: Any,
) -> Numbers:
    """One run's line, its margin at the farthest radius searched, and its e_ref."""
    quantile = SHOOTERS[shooter]
    q = curves.quantiles.index(quantile)
    farthest = float(curves.radii_ft[-1])
    e_ref: Numbers = {"estimate": curves.e_ref[q]}
    if shooter == "median":
        e_ref = interval(curves.e_ref[q], draws.e_ref[:, q])
    return {
        "alpha": alpha,
        "shooter": shooter,
        "line": line_numbers(curves, draws, alpha=alpha, quantile=quantile),
        "farthest_radius_ft": farthest,
        "margin_pct_points": margin_interval(
            curves, draws, radius_ft=farthest, alpha=alpha, quantile=quantile
        ),
        "e_ref": e_ref,
        **extra,
    }


def refit_run(
    fitted: FittedThrees,
    *,
    sd: float,
    sd_slope: float = 0.0,
    cluster: NDArray[Any] | None = None,
    n_boot: int,
) -> tuple[ShooterCurves, CalibrationDraws]:
    """Full-data curves and bootstrap draws of the median shooter for a changed fit.

    ``cluster`` is the label resampled as a whole; the default is the game.
    """
    made, radii, quantiles = fitted.shots.made, fitted.radii_ft, (MEDIAN,)
    fit = fitted.design.fit(made, sd=sd, sd_slope=sd_slope)
    curves = shooter_curves(fit, fitted.design, radii_ft=radii, quantiles=quantiles)
    draws = bootstrap_calibration(
        fitted.design,
        made,
        fitted.shots.game if cluster is None else cluster,
        sd=sd,
        sd_slope=sd_slope,
        radii_ft=radii,
        quantiles=quantiles,
        n_boot=n_boot,
        seed=SEED,
    )
    return curves, draws


def resampled_share(flag: NDArray[np.bool_], game: NDArray[np.int64], n_boot: int) -> Any:
    """Share of shots with ``flag`` in each resample of whole games: shape (n_boot,).

    This is the raw rate of a single bin that holds every shot. The games drawn are those of
    ``bootstrap_calibration`` with the same labels and seed.
    """
    everyone = np.zeros(len(flag))
    rates = bootstrap_bin_rates(everyone, flag, game, n_boot=n_boot, seed=SEED, prior_strength=0.0)
    return rates[:, 0]


def raw_e_ref_run(main: MainRun) -> tuple[ShooterCurves, CalibrationDraws]:
    """The main run with e_ref replaced by 3 times the raw make rate of the fitted shots."""
    shots, curves = main.point.fitted.shots, main.point.curves
    raw = 3.0 * resampled_share(shots.made, shots.game, main.n_boot)
    n_shooters = len(curves.quantiles)
    return (
        replace(curves, e_ref=np.full(n_shooters, 3.0 * shots.made.mean())),
        replace(main.draws, e_ref=np.repeat(raw[:, None], n_shooters, axis=1)),
    )


def binned_run(main: MainRun) -> tuple[ShooterCurves, CalibrationDraws]:
    """The binned model fit to the same threes, in place of the median shooter.

    The rate beyond a radius averages the bins from there to 1 ft farther. e_ref is 3 times the
    attempt-weighted average bin rate, with each draw's own attempts as weights.
    """
    shots, radii = main.point.fitted.shots, main.point.fitted.radii_ft
    table = fit_bins(shots.distance_ft, shots.made)
    rates = bootstrap_bin_rates(
        shots.distance_ft, shots.made, shots.game, n_boot=main.n_boot, seed=SEED
    )
    shot_bin = bin_of(shots.distance_ft)
    e_ref_draws = np.zeros(main.n_boot)
    for k in np.unique(shot_bin):
        share = resampled_share(shot_bin == k, shots.game, main.n_boot)
        # A draw with no attempts in this bin has no rate there and gives it no weight.
        e_ref_draws += 3.0 * np.where(share > 0, share * rates[:, k], 0.0)
    used = table.attempts > 0
    e_ref = 3.0 * np.average(table.smoothed_rate[used], weights=table.attempts[used])

    rate = rate_just_beyond(lambda d: table.smoothed_rate[bin_of(d)], radii, band_ft=BIN_FT)
    rate_draws = rate_just_beyond(lambda d: rates[:, bin_of(d)], radii, band_ft=BIN_FT)
    unused = np.full((main.n_boot, 1), np.nan)
    curves = ShooterCurves(
        radii_ft=radii,
        quantiles=(MEDIAN,),
        intercept=np.array([np.nan]),
        rate=rate[None, :],
        e_ref=np.array([e_ref]),
        rate_at_base=np.array([np.nan]),
    )
    draws = CalibrationDraws(
        radii_ft=radii,
        quantiles=(MEDIAN,),
        rate=rate_draws[:, None, :],
        e_ref=e_ref_draws[:, None],
        rate_at_base=unused,
        beta=unused,
        player_intercept=unused,
    )
    return curves, draws


def sensitivity_runs(data: Shots, main: MainRun) -> Numbers:
    """The seven preregistered sensitivity runs. None of them can change R1."""
    fitted, sd, n_boot = main.point.fitted, main.point.cv.best, main.n_boot
    rows: Numbers = {}

    with stage("sensitivity 1: resample players"):
        run = refit_run(fitted, sd=sd, cluster=fitted.shots.shooter_id, n_boot=n_boot)
        rows["1_players_resampled"] = sensitivity_row(
            *run,
            note="A player drawn twice keeps one intercept, fit to their shots counted twice.",
        )
    with stage("sensitivity 2: a distance slope per player"):
        design = fitted.design
        cv = choose_sd_slope(
            design.distance_ft,
            design.corner,
            fitted.shots.made,
            design.player,
            fitted.shots.game,
            n_players=design.n_players,
            sd=sd,
            knots_ft=design.knots_ft,
            grid=SD_SLOPE_GRID,
            n_folds=N_FOLDS,
            seed=SEED,
        )
        rows["2_player_slopes"] = sensitivity_row(
            *refit_run(fitted, sd=sd, sd_slope=cv.best, n_boot=n_boot),
            sd_slope_grid=cv.grid,
            log_loss=cv.log_loss,
            chosen_sd_slope=cv.best,
        )
    for cut in OTHER_PERIOD_ENDS_S:
        with stage(f"sensitivity 3: period-end cut at {cut} s"):
            changed = fitted_threes(data, cut_s=cut)
            rows[f"3_period_end_{cut}_s"] = sensitivity_row(
                *refit_run(changed, sd=sd, n_boot=n_boot),
                fitted_threes=changed.design.n,
                support_limit_at_this_cut_ft=support_limit(
                    data, cut_s=cut, min_support=MIN_SUPPORT
                ),
            )
    for min_support in OTHER_MIN_SUPPORTS:
        with stage(f"sensitivity 4: minimum support {min_support}"):
            limit = support_limit(data, cut_s=PERIOD_END_S, min_support=min_support)
            changed = fitted_threes(data, limit_ft=limit)
            rows[f"4_min_support_{min_support}"] = sensitivity_row(
                *refit_run(changed, sd=sd, n_boot=n_boot),
                fitted_threes=changed.design.n,
                support_limit_ft=limit,
            )
    with stage("sensitivity 5 to 7: raw e_ref, binned model, alpha, 90th percentile"):
        rows["5_raw_e_ref"] = sensitivity_row(*raw_e_ref_run(main))
        rows["6_binned_model"] = sensitivity_row(*binned_run(main))
        for alpha in ALPHAS:
            if alpha != ALPHA:
                rows[f"7_alpha_{alpha}"] = sensitivity_row(
                    main.point.curves, main.draws, alpha=alpha
                )
        rows["7_p90_shooter"] = sensitivity_row(main.point.curves, main.draws, shooter="p90")
    return rows


# --- putting it together --------------------------------------------------------------------


@contextlib.contextmanager
def stage(name: str) -> Iterator[None]:
    """Print how long a part of the run took. Results print once they are saved or checked."""
    start = time.perf_counter()
    yield
    print(f"  {time.perf_counter() - start:6.1f} s  {name}", flush=True)


@dataclass(frozen=True)
class Results:
    """The main run, for the figures, and every result as JSON types."""

    main: MainRun
    numbers: Numbers


def run_all(data: Shots, n_boot: int) -> Results:
    """Every fit, bootstrap and score, in the order of the module docstring."""
    print(f"running with {n_boot} draws and seed {SEED}")
    with stage("main run"):
        main = main_run(data, n_boot)
    with stage("recovery check"):
        recovery = recovery_check(main)
    sensitivity = sensitivity_runs(data, main)
    with stage("hold-out check"):
        holdout = holdout_check(data, main)
    numbers = {
        "settings": {
            "train_seasons": TRAIN_SEASONS,
            "holdout_season": HOLDOUT_SEASON,
            "seed": SEED,
            "n_folds": N_FOLDS,
            "period_end_s": PERIOD_END_S,
            "min_support": MIN_SUPPORT,
            "knots_ft": DEFAULT_KNOTS_FT,
        },
        "point_estimates": main.point.numbers,
        "bootstrap": {
            **main.numbers,
            "recovery": recovery,
            "holdout": holdout,
            "sensitivity": sensitivity,
        },
    }
    return Results(main, plain(numbers))


def _line_summary(line: Numbers, last_ft: float) -> str:
    low, high = (line_text(line[end], last_ft) for end in ("low_ft", "high_ft"))
    return (
        f"{line['text']} (95% interval {low} to {high}; {100 * line['share_beyond']:.1f}% of draws "
        f"have no line up to {last_ft:g} ft)"
    )


def _interval_summary(row: Numbers, form: str = "+.2f") -> str:
    """An estimate with its interval, or alone where the interval is left out."""
    if "low" not in row:
        return f"{row['estimate']:{form}}"
    return f"{row['estimate']:{form}} [{row['low']:{form}}, {row['high']:{form}}]"


def describe(numbers: Numbers) -> str:
    """The results in words and tables, for reading in a terminal."""
    point, boot = numbers["point_estimates"], numbers["bootstrap"]
    last, r1, sensitivity = point["farthest_line_ft"], boot["r1"], boot["sensitivity"]
    counts, cv = point["counts"], point["cross_validation"]
    out = [
        "",
        f"Fitted: {counts['fitted_threes']} threes, {counts['fitted_players']} players, "
        f"{counts['fitted_games']} games",
        "Cross-validation, sd: log loss  "
        + "  ".join(f"{s:g}: {v:.6f}" for s, v in zip(cv["sd_grid"], cv["log_loss"], strict=True)),
        f"Chosen sd: {cv['chosen_sd']:g}",
        "",
        f"Intervals cover 95% of {boot['n_boot']} bootstrap draws. Margins are percentage points.",
        f"R1: {_line_summary(boot['lines'][str(ALPHA)], last)}",
    ]
    for alpha, margin in r1["margin_pct_points"].items():
        out.append(
            f"  margin at {r1['radius_ft']:g} ft, alpha {alpha}: {_interval_summary(margin)}"
        )
    out.append("Lines for the median shooter")
    for alpha, line in boot["lines"].items():
        out.append(f"  alpha {alpha}: {_line_summary(line, last)}")
    e_refs = {"median": boot["median"]["e_ref"], "p90": sensitivity["7_p90_shooter"]["e_ref"]}
    for name, row in point["shooters"].items():
        out.append(
            f"\nFull-data fit, {name} shooter: intercept {row['intercept']:+.3f}, "
            f"e_ref {_interval_summary(e_refs[name], '.4f')}, "
            f"rate at 33.5 ft {row['rate_at_33_5_ft']:.4f}, "
            + ", ".join(f"needs {v:.4f} at alpha {a}" for a, v in row["required_rate"].items())
        )
        for radius, at in row["by_radius"].items():
            margins = ", ".join(
                f"{_interval_summary(m)} at alpha {a}"
                for a, m in boot[name]["by_radius"][radius]["margin_pct_points"].items()
            )
            out.append(
                f"  {radius} ft: rate {at['rate']:.4f}, value {at['value']:.3f}, margin {margins}"
            )
    out.append("\nWhat-if lines (assumed make rates)")
    for name, cases in point["what_if"].items():
        for label, case in cases.items():
            needs = ", ".join(f"{v:.4f} at alpha {a}" for a, v in case["required_rate"].items())
            out.append(
                f"  {label}, {name} shooter: what-if rate {case['what_if_make_rate']:.4f}, "
                f"what-if value {case['what_if_value']:.3f}, needed {needs}"
            )
    recovery = boot["recovery"]
    out.append(
        f"\nRecovery check at {recovery['radius_ft']:g} ft, {recovery['n_sim']} simulations: rate "
        f"bias {recovery['rate_bias']['bias']:+.4f}, margin bias "
        + ", ".join(
            f"{m['bias']:+.2f} (se {m['se']:.2f}) at alpha {a}"
            for a, m in recovery["margin_bias_pct_points"].items()
        )
        + f"; {recovery['placement']}"
    )
    held = boot["holdout"]
    out.append(f"\nHold-out {held['season']}: {held['shots']} threes, {held['games']} games")
    for score in ("log_loss", "brier"):
        row = held[score]
        out.append(
            f"  {score}: adjusted {row['adjusted']:.6f}, binned {row['binned']:.6f}, difference "
            + _interval_summary(row["adjusted_minus_binned"], "+.6f")
        )
    for band in held["bands"]:
        out.append(
            f"  {band['low_ft']:g} to {band['high_ft']:g} ft: {band['observed']} makes in "
            f"{band['attempts']}, predicted {band['predicted_low']} to {band['predicted_high']}"
        )
    out += [f"  {held['verdict']}", "\nSensitivity runs"]
    for name, row in sensitivity.items():
        farthest = row["farthest_radius_ft"]
        chosen = ""
        if "chosen_sd_slope" in row:
            chosen = f"; chosen slope sd {row['chosen_sd_slope']:g} per ft"
            if row["chosen_sd_slope"] == 0:
                chosen += ", same as the main run"
        out.append(
            f"  {name}: {_line_summary(row['line'], farthest)}; margin at {farthest:g} ft, "
            f"alpha {row['alpha']}: {_interval_summary(row['margin_pct_points'])}; "
            f"e_ref {_interval_summary(row['e_ref'], '.4f')}{chosen}"
        )
    return "\n".join(out)


def check_numbers(numbers: Numbers, pinned: Numbers) -> None:
    """Compare the results with the pinned file; exit on the first one that differs."""
    check = Checker()
    sections = ["settings", "point_estimates"]
    if numbers["bootstrap"]["n_boot"] == N_BOOT:
        sections.append("bootstrap")
    else:
        print(
            f"\nskipped the pinned bootstrap values: they need {N_BOOT} draws, and this run used "
            f"{numbers['bootstrap']['n_boot']}"
        )
    for section in sections:
        check.compare(section, numbers[section], pinned[section])
    print(f"\nall {check.passed} compared values match {NUMBERS.name}")


def write_numbers(numbers: Numbers) -> None:
    """Write the pinned file."""
    about = (
        "Every number of part 2's calibration. part2_calibration.py recomputes each one from "
        "nba_data (shufinskiy) and exits if any differs. Distances are in feet, rates are "
        "probabilities, values are points per attempt, margins are percentage points, and "
        "'beyond' is a line farther out than every radius searched. The bootstrap section needs "
        "the full number of draws; the rest does not."
    )
    NUMBERS.write_text(json.dumps({"_about": about, **numbers}, indent=2) + "\n")
    print(f"\nwrote {NUMBERS.name}")


def render(out_dir: Path, main: MainRun) -> None:
    """Draw both figures for the median shooter. A band that misses its curve raises."""
    curves, draws = main.point.curves, main.draws
    radii, m = curves.radii_ft, curves.quantiles.index(MEDIAN)

    def band(points: int) -> CurveBand:
        columns = (points * draws.rate[:, m]).T
        return CurveBand(
            label="median shooter",
            center=points * curves.rate[m],
            low=np.array([order_percentile(column, LOW) for column in columns]),
            high=np.array([order_percentile(column, HIGH) for column in columns]),
        )

    def needed(alpha: float) -> NDArray[np.float64]:
        return np.full(len(radii), required_rate(curves.e_ref[m], alpha=alpha, points=4).item())

    shots = main.point.fitted.shots
    figures = {
        "line-value": line_value_figure(
            radii,
            [band(4)],
            e_ref=float(curves.e_ref[m]),
            alpha=ALPHA,
            placed_ft=main.r1.placed_ft,
            at_least=main.r1.at_least,
        ),
        "accuracy-margin": accuracy_margin_figure(
            radii,
            band(1),
            required={
                "needed to match 90% of a three": needed(0.9),
                "needed to match a three": needed(1.0),
            },
            raw=fit_bins(shots.distance_ft, shots.made),
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        path = out_dir / f"{name}.webp"
        figure.savefig(path, dpi=DPI, format="webp")
        print(f"wrote {path} ({path.stat().st_size} bytes)")


def main(argv: Sequence[str] | None = None) -> None:
    """Run everything, check or write the numbers, then print them and draw the figures."""
    ap = argparse.ArgumentParser(description="Run part 2's calibration and check its numbers.")
    ap.add_argument("--raw-dir", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--out-dir", type=Path, default=REPO / "runs" / "part2")
    ap.add_argument("--n-boot", type=int, default=N_BOOT, help="bootstrap draws")
    ap.add_argument("--update-numbers", action="store_true", help=f"write {NUMBERS.name}")
    args = ap.parse_args(argv)
    if args.update_numbers and args.n_boot != N_BOOT:
        raise SystemExit(f"--update-numbers needs {N_BOOT} draws")
    if not args.update_numbers and not NUMBERS.is_file():
        raise SystemExit(f"{NUMBERS.name} does not exist; --update-numbers writes it")

    with stage("read the shots"):
        data = load_fit_shots(args.raw_dir)
    check_designs(data)
    results = run_all(data, args.n_boot)
    if args.update_numbers:
        write_numbers(results.numbers)
    else:
        check_numbers(results.numbers, json.loads(NUMBERS.read_text()))
    print(describe(results.numbers))
    render(args.out_dir, results.main)


if __name__ == "__main__":
    main()
