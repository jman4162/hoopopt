"""Figures and number checks for part 1 of the four-point-line post.

Verify-before-draw. The script reads the shufinskiy (nba_data) shot-detail files for
2020-21 to 2024-25 through the hoopopt package, prints every number it checks, and exits
with an error before it renders anything if one check fails. It checks:

- The per-season normal-play band table (28-31, 32-35, 36-39, 40+ ft), the per-season
  32-35 ft shooter count and top-10 share, the training per-bin counts and the training
  support limit, against recon_expected.json (attempts exact, make rate within 0.05
  percentage points, top-10 share rounded).
- Every number the post quotes from the shot data, against part1_numbers.json: the total
  row count and exclusions, the five-season
  band sums, the per-bin counts the post cites, the 32-35 ft makes and attempts, the
  top-10 and rest-of-league splits, the ten players and labels in Figure 3, the training
  per-bin counts, the support limit and the farthest supported line. The PBA and BIG3
  counts come from cited articles, so only the rates and points per shot derived from
  them are checked.
- The post's cross-check claim: the NBA_Shots_04_25 (DomSamangy) files give the same
  normal-play attempts and makes as nba_data in every band from 28 ft out, every season.
- The five-season normal-play table at min_support=250 must end support at the same
  distance as the training table at min_support=200, so the hollow markers in Figure 1
  agree with its shaded region.

The official-vs-geometry disagreement counts are printed for reference; the post does not
quote them, so they are not checked.

Thresholds:

- Training seasons are 2020-21 to 2023-24. The support limit comes from normal-play
  attempts in those four seasons with min_support=200, searching from 24 ft.
- Data cliff, normal play: all five seasons with min_support=250. That is the training
  rule of 200 attempts over four seasons scaled to five.
- Data cliff, period-end: the same five seasons with min_support=50, because period-end
  attempts are far fewer.
- Period-end means 3 s or less left in the period. Normal play is everything else.
- Court figure: control ruleset nba_2025_26 with candidate arcs at 30, 32, 36 and 40 ft,
  five seasons of normal-play attempts.
- Deep shooters: 32-35 ft normal-play attempts pooled over five seasons, top 10. Shots
  are grouped on the NBA player ID, and each player is labeled with the name on his rows
  in his latest season, so a player the source spells two ways is one bar. The band
  label is "32-35 ft"; the post caption names the seasons.

Run from the repo root, after fetch_data.py has filled data/raw:

    uv run python experiments/multi_point/part1_figures.py [--raw-dir DIR] [--out-dir DIR]

Writes data-cliff.webp, court-arcs.webp and deep-shooters.webp to --out-dir, which
defaults to runs/part1 (gitignored).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from hoopopt.data.adapters import read_shots
from hoopopt.data.normalize import add_strata, filter_valid, to_shot_arrays
from hoopopt.data.validate import validation_report
from hoopopt.geometry import NBA_COURT
from hoopopt.reporting.plots import court_figure, data_cliff_figure, shooter_concentration_figure
from hoopopt.rulesets import nba_2025_26
from hoopopt.shots.binned import EDGE_EPS, fit_bins, max_supported_line_ft, support_limit_ft
from hoopopt.shots.selection import latest_season_labels, shooter_concentration, top_share
from hoopopt.types import ShotArrays

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
POST_NUMBERS = HERE / "part1_numbers.json"

SEASONS = ("2020-21", "2021-22", "2022-23", "2023-24", "2024-25")
TRAIN_SEASONS = SEASONS[:4]
FILES = [f"shotdetail_{y}.tar.xz" for y in range(2020, 2025)]
CROSS_CHECK_FILES = [f"NBA_{y}_Shots.csv.zip" for y in range(2021, 2026)]
BANDS = {"28-31": (28, 32), "32-35": (32, 36), "36-39": (36, 40), "40+": (40, None)}
RATE_TOL_PCT = 0.05
PERIOD_END_S = 3
TRAIN_MIN_SUPPORT = 200
NORMAL_MIN_SUPPORT = 250
PERIOD_END_MIN_SUPPORT = 50
SUPPORT_START_FT = 24.0
EXTRA_ARCS_FT = (30, 32, 36, 40)
LINES_FT = (23.75, 30.0, 32.0, 36.0, 40.0)
BAND_LABEL = "32\u201335 ft"
DPI = 200


class Checker:
    """Print each checked number and exit on the first mismatch."""

    def __init__(self) -> None:
        self.passed = 0

    def equal(self, label: str, got: Any, want: Any) -> None:
        if got != want:
            raise SystemExit(f"CHECK FAILED  {label}: got {got!r}, expected {want!r}")
        self.passed += 1
        print(f"  ok  {label}: {got!r}")

    def close(self, label: str, got: float, want: float, tol: float) -> None:
        if abs(got - want) > tol + 1e-9:
            raise SystemExit(f"CHECK FAILED  {label}: got {got!r}, expected {want!r} +/- {tol}")
        self.passed += 1
        print(f"  ok  {label}: {got:.3f} (expected {want} +/- {tol})")


def band_mask(distance_ft: np.ndarray, lo: int, hi: int | None) -> np.ndarray:
    floors = np.floor(distance_ft + EDGE_EPS).astype(np.int64)
    return (floors >= lo) & ((floors < hi) if hi is not None else True)


def season_band_table(shots: ShotArrays) -> dict:
    """Normal-play attempts and make rate (percent) per band, plus 32-35 ft concentration."""
    normal = ~shots.period_end
    out: dict = {}
    for band, (lo, hi) in BANDS.items():
        sel = normal & band_mask(shots.distance_ft, lo, hi)
        n = int(sel.sum())
        out[band] = [n, 100.0 * int(shots.made[sel].sum()) / n if n else None]
    sel = normal & band_mask(shots.distance_ft, 32, 36)
    table = shooter_concentration(shots.shooter_id[sel], shots.made[sel])
    out["shooters_32_35"] = len(table.ids)
    out["top10_share_pct_32_35"] = 100.0 * top_share(table, 10)
    return out


def check_recon(check: Checker, shots: ShotArrays, expected: dict) -> dict:
    """Per-season bands against recon_expected.json; returns the per-season rows."""
    print("\nPer-season normal-play bands (attempts @ make %), 32-35 ft shooters and top-10 share")
    rows = {}
    for season in SEASONS:
        row = season_band_table(shots.select(shots.season == season))
        rows[season] = row
        exp = expected["seasons"][season]
        cells = "  ".join(
            f"{b}: {row[b][0]} @ " + ("n/a" if row[b][1] is None else f"{row[b][1]:.1f}%")
            for b in BANDS
        )
        print(
            f"{season}  {cells}  shooters32-35: {row['shooters_32_35']}"
            f"  top10: {row['top10_share_pct_32_35']:.1f}%"
        )
        for b in BANDS:
            n_exp, rate_exp = exp[b]
            n_got, rate_got = row[b]
            check.equal(f"{season} {b} attempts", n_got, n_exp)
            if rate_exp is not None:
                if rate_got is None:
                    raise SystemExit(f"CHECK FAILED  {season} {b} rate: no attempts")
                check.close(f"{season} {b} make %", rate_got, rate_exp, RATE_TOL_PCT)
        check.equal(f"{season} 32-35 shooters", row["shooters_32_35"], exp["shooters_32_35"])
        check.equal(
            f"{season} 32-35 top-10 share % (rounded)",
            round(row["top10_share_pct_32_35"]),
            exp["top10_share_pct_32_35"],
        )
    return rows


def load_shots(paths: list[Path]):
    """Read, stratify and validate the files; return (raw frame, exclusions, ShotArrays)."""
    raw = add_strata(read_shots(paths), period_end_s=PERIOD_END_S)
    kept, excluded = filter_valid(raw, NBA_COURT)
    return raw, excluded, to_shot_arrays(kept)


def check_cross_source(check: Checker, raw_dir: Path, rows: dict, want: bool) -> None:
    """NBA_Shots_04_25 must match nba_data in every band from 28 ft out, every season."""
    print("\nCross-check: NBA_Shots_04_25 (DomSamangy) bands against nba_data")
    _, _, other = load_shots([raw_dir / "domsamangy" / f for f in CROSS_CHECK_FILES])
    agree = True
    for season in SEASONS:
        row = season_band_table(other.select(other.season == season))
        for b in BANDS:
            same = row[b] == rows[season][b]
            agree &= same
            print(
                f"  {season} {b}: {row[b][0]} attempts @ {row[b][1]}% vs nba_data "
                f"{rows[season][b][0]} @ {rows[season][b][1]}%  {'same' if same else 'DIFFERENT'}"
            )
    check.equal("NBA_Shots_04_25 bands from 28 ft out agree with nba_data", agree, want)


def verify(raw_dir: Path):
    check = Checker()
    paths = [raw_dir / "shufinskiy" / f for f in FILES]
    paths_x = [raw_dir / "domsamangy" / f for f in CROSS_CHECK_FILES]
    missing = [str(p) for p in paths + paths_x if not p.is_file()]
    if missing:
        raise SystemExit(f"missing raw files: {missing}")
    post = json.loads(POST_NUMBERS.read_text())
    expected = json.loads((HERE / "recon_expected.json").read_text())
    ruleset = nba_2025_26()
    raw, excluded, shots = load_shots(paths)

    print("Rows and exclusions")
    check.equal("total rows before checks", raw.height, post["total_rows"])
    check.equal("excluded rows by reason", excluded, post["excluded"])
    check.equal("rows kept", len(shots), post["total_rows"] - sum(excluded.values()))

    rows = check_recon(check, shots, expected)
    check_cross_source(check, raw_dir, rows, post["cross_check_bands_agree_from_28_ft"])

    print("\nTraining table (normal play, 2020-21 to 2023-24)")
    tr = post["training"]
    check.equal("training seasons", list(TRAIN_SEASONS), tr["seasons"])
    check.equal("training min_support", TRAIN_MIN_SUPPORT, tr["min_support"])
    train = shots.select(np.isin(shots.season, TRAIN_SEASONS) & ~shots.period_end)
    t_train = fit_bins(train.distance_ft, train.made, min_support=TRAIN_MIN_SUPPORT)
    recon_counts = {str(ft): int(t_train.attempts[ft]) for ft in range(30, 37)}
    check.equal(
        "training attempts 30-36 ft vs recon_expected",
        recon_counts,
        expected["training_normal_attempts_by_ft"],
    )
    for ft, n in tr["normal_attempts_by_ft"].items():
        check.equal(f"training attempts in the {ft} ft bin", int(t_train.attempts[int(ft)]), n)
    limit = support_limit_ft(t_train, start_ft=SUPPORT_START_FT)
    check.equal("training support limit ft", limit, tr["support_limit_ft"])
    check.equal(
        "training support limit ft vs recon_expected",
        limit,
        expected["training_support_limit_ft_min200"],
    )
    check.equal(
        "training max supported line ft",
        max_supported_line_ft(t_train, start_ft=SUPPORT_START_FT),
        tr["max_supported_line_ft"],
    )

    print("\nFive-season tables (2020-21 to 2024-25)")
    normal = shots.select(~shots.period_end)
    pend = shots.select(shots.period_end)
    ms = post["five_season_min_support"]
    check.equal("five-season normal min_support", NORMAL_MIN_SUPPORT, ms["normal"])
    check.equal("five-season period-end min_support", PERIOD_END_MIN_SUPPORT, ms["period_end"])
    t_normal = fit_bins(normal.distance_ft, normal.made, min_support=NORMAL_MIN_SUPPORT)
    t_pend = fit_bins(pend.distance_ft, pend.made, min_support=PERIOD_END_MIN_SUPPORT)
    five_limit = support_limit_ft(t_normal, start_ft=SUPPORT_START_FT)
    check.equal(
        "five-season normal support limit ft", five_limit, post["five_season_support_limit_ft"]
    )
    check.equal("five-season support limit equals training limit", five_limit, limit)
    for band, n in post["normal_band_attempts_five_seasons"].items():
        lo, hi = BANDS[band]
        got = int(band_mask(normal.distance_ft, lo, hi).sum())
        check.equal(f"five-season normal attempts, {band} ft band", got, n)
        check.equal(
            f"five-season {band} ft band equals the sum of the per-season rows",
            got,
            sum(rows[s][band][0] for s in SEASONS),
        )
    per_season = [rows[s]["32-35"][0] for s in SEASONS]
    check.equal(
        "32-35 ft attempts per season, min and max",
        [min(per_season), max(per_season)],
        post["band_32_35_attempts_per_season_min_max"],
    )
    for ft, n in post["normal_attempts_by_ft_five_seasons"].items():
        check.equal(
            f"five-season normal attempts in the {ft} ft bin", int(t_normal.attempts[int(ft)]), n
        )
    for ft, n in post["period_end_attempts_by_ft_five_seasons"].items():
        check.equal(
            f"five-season period-end attempts in the {ft} ft bin", int(t_pend.attempts[int(ft)]), n
        )

    print("\n32-35 ft normal play, five seasons pooled, grouped by player ID")
    b = post["band_32_35"]
    band = normal.select(band_mask(normal.distance_ft, 32, 36))
    labels = latest_season_labels(shots.shooter_id, shots.shooter_name, shots.season)
    pooled = shooter_concentration(band.shooter_id, band.made, labels=labels)
    attempts, makes = len(band), int(band.made.sum())
    check.equal("attempts", attempts, b["attempts"])
    check.equal("makes", makes, b["makes"])
    check.equal("make rate % (1 dp)", round(100 * makes / attempts, 1), b["make_rate_pct_1dp"])
    check.equal(
        "naive points per shot, 4 x makes / attempts (2 dp)",
        round(4 * makes / attempts, 2),
        b["naive_points_per_shot_2dp"],
    )
    check.equal("players (distinct IDs)", len(pooled.ids), b["shooters"])
    if pooled.attempts[9] == pooled.attempts[10]:
        raise SystemExit("CHECK FAILED  tie at rank 10; the top-10 split is not unique")
    a10, m10 = int(pooled.attempts[:10].sum()), int(pooled.makes[:10].sum())
    top = b["top10"]
    check.equal("top-10 attempts", a10, top["attempts"])
    check.equal("top-10 makes", m10, top["makes"])
    check.equal(
        "top-10 share of attempts % (1 dp)",
        round(100 * top_share(pooled, 10), 1),
        top["share_pct_1dp"],
    )
    check.equal("top-10 make rate % (1 dp)", round(100 * m10 / a10, 1), top["make_rate_pct_1dp"])
    rest = b["rest"]
    a_rest, m_rest = attempts - a10, makes - m10
    check.equal("rest-of-league players", len(pooled.ids) - 10, rest["players"])
    check.equal("rest-of-league attempts", a_rest, rest["attempts"])
    check.equal("rest-of-league makes", m_rest, rest["makes"])
    check.equal(
        "rest-of-league make rate % (1 dp)",
        round(100 * m_rest / a_rest, 1),
        rest["make_rate_pct_1dp"],
    )
    check.equal(
        "top-10 minus rest make rate, percentage points (1 dp)",
        round(100 * (m10 / a10 - m_rest / a_rest), 1),
        b["top10_minus_rest_pct_points_1dp"],
    )
    shares = [rows[s]["top10_share_pct_32_35"] for s in SEASONS]
    check.equal(
        "per-season top-10 share %, min and max (rounded)",
        [round(min(shares)), round(max(shares))],
        b["top10_share_pct_per_season_min_max"],
    )
    figure_3 = [
        {"id": i, "label": n, "makes": int(m), "attempts": int(a)}
        for i, n, m, a in zip(
            pooled.ids[:10], pooled.names[:10], pooled.makes[:10], pooled.attempts[:10], strict=True
        )
    ]
    for got, want in zip(figure_3, b["figure_3"], strict=True):
        check.equal(f"Figure 3 bar {want['label']}", got, want)

    print("\nArithmetic on counts reported elsewhere (PBA, BIG3)")
    for name, r in post["reported_elsewhere"].items():
        rate, pps = r["makes"] / r["attempts"], 4 * r["makes"] / r["attempts"]
        check.equal(f"{name} make rate % (1 dp)", round(100 * rate, 1), r["make_rate_pct_1dp"])
        check.equal(f"{name} points per shot (2 dp)", round(pps, 2), r["points_per_shot_2dp"])

    print("\nOfficial points vs geometry (control ruleset), by season; printed, not checked")
    for season in SEASONS:
        rep = validation_report(raw.filter(raw["season"] == season), ruleset)
        print(
            f"{season}  rows: {rep.n_rows}  agree: {rep.official_agree}"
            f"  disagree: {rep.official_disagree}"
            f"  disagree within boundary tolerance: {rep.disagree_near_boundary}"
            f"  official missing: {rep.official_missing}"
        )
    print(f"\nall {check.passed} checks passed")
    return ruleset, normal, t_normal, t_pend, pooled, limit


def render(
    out_dir: Path, ruleset, normal: ShotArrays, t_normal, t_pend, pooled, limit: float
) -> None:
    far = (normal.distance_ft >= 22) & (np.abs(normal.x_ft) <= 25) & (normal.y_ft <= 50)
    print(f"court figure: {int(far.sum())} normal-play attempts at 22 ft or more within y <= 50 ft")
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = {
        "data-cliff": data_cliff_figure(
            t_normal, t_pend, lines_ft=LINES_FT, support_limit_ft=limit, period_end_s=PERIOD_END_S
        ),
        "court-arcs": court_figure(
            normal.x_ft, normal.y_ft, ruleset, extra_arcs_ft=EXTRA_ARCS_FT, support_limit_ft=limit
        ),
        "deep-shooters": shooter_concentration_figure(pooled, band_label=BAND_LABEL, top_n=10),
    }
    for name, fig in figs.items():
        path = out_dir / f"{name}.webp"
        fig.savefig(path, dpi=DPI, format="webp", bbox_inches="tight", pad_inches=0.15)
        print(f"wrote {path} ({path.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Check part 1's numbers, then draw its figures.")
    ap.add_argument("--raw-dir", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--out-dir", type=Path, default=REPO / "runs" / "part1")
    args = ap.parse_args()
    render(args.out_dir, *verify(args.raw_dir))


if __name__ == "__main__":
    main()
