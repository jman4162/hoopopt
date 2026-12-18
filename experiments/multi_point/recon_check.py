"""Reproduce the independent recon tabulation with package code.

Run from the repo root: ``uv run python experiments/multi_point/recon_check.py``.
Reads the pinned files under ``data/raw`` (no network), tabulates normal-play attempts
(more than 3 s left) by 1 ft distance band for both sources, and compares the result
with ``recon_expected.json``. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from hoopopt.data.adapters import read_shots
from hoopopt.data.normalize import add_strata, filter_valid, to_shot_arrays
from hoopopt.data.provenance import PINNED_FILES, verify_file
from hoopopt.geometry import NBA_COURT
from hoopopt.shots.binned import _EDGE_EPS, fit_bins, support_limit_ft
from hoopopt.shots.selection import shooter_concentration, top_share
from hoopopt.types import ShotArrays

HERE = Path(__file__).resolve().parent
SOURCES = {"nba_data": "shufinskiy", "NBA_Shots_04_25": "domsamangy"}
BAND_EDGES_FT = {"28-31": (28, 32), "32-35": (32, 36), "36-39": (36, 40), "40+": (40, None)}
RECON_SEASONS = ("2020-21", "2021-22", "2022-23", "2023-24", "2024-25")
TRAIN_SEASONS = RECON_SEASONS[:4]
RATE_TOL_PCT = 0.05


def _load(raw_dir: Path, source: str) -> ShotArrays:
    files = [f for f in PINNED_FILES if f.source == source and f.season in RECON_SEASONS]
    paths = [raw_dir / SOURCES[source] / f.filename for f in files]
    for f, p in zip(files, paths, strict=True):
        verify_file(p, f.sha256)
    df, _ = filter_valid(add_strata(read_shots(paths), period_end_s=3), NBA_COURT)
    return to_shot_arrays(df)


def _floor_ft(distance_ft: Any) -> Any:
    return np.floor(np.asarray(distance_ft) + _EDGE_EPS).astype(np.int64)


def _season_summary(shots: ShotArrays) -> dict[str, Any]:
    normal = ~shots.period_end
    floors = _floor_ft(shots.distance_ft)
    out: dict[str, Any] = {}
    for band, (lo, hi) in BAND_EDGES_FT.items():
        sel = normal & (floors >= lo) & ((floors < hi) if hi is not None else True)
        n = int(sel.sum())
        makes = int(shots.made[sel].sum())
        out[band] = [n, 100.0 * makes / n if n else None]
    sel = normal & (floors >= 32) & (floors < 36)
    table = shooter_concentration(shots.shooter_name[sel], shots.made[sel])
    out["shooters_32_35"] = len(table.names)
    out["top10_share_pct_32_35"] = 100.0 * top_share(table, 10)
    return out


def summarize(raw_dir: Path) -> dict[str, Any]:
    """Tabulate bands, shooter concentration and training counts for both sources."""
    summary: dict[str, Any] = {}
    for source in SOURCES:
        shots = _load(raw_dir, source)
        seasons = {s: _season_summary(shots.select(shots.season == s)) for s in RECON_SEASONS}
        train = shots.select(np.isin(shots.season, TRAIN_SEASONS) & ~shots.period_end)
        table = fit_bins(train.distance_ft, train.made, min_support=200)
        counts = {str(ft): int(table.attempts[ft]) for ft in range(24, 50)}
        summary[source] = {
            "seasons": seasons,
            "training_normal_attempts_by_ft": counts,
            "training_support_limit_ft_min200": support_limit_ft(table, start_ft=24.0),
        }
    return summary


def compare(summary: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """List every disagreement between ``summary`` and the expected values."""
    bad: list[str] = []
    for source, got_source in summary.items():
        for season, exp in expected["seasons"].items():
            got = got_source["seasons"][season]
            for band in expected["bands_ft"]:
                n_exp, rate_exp = exp[band]
                n_got, rate_got = got[band]
                if n_got != n_exp:
                    bad.append(f"{source} {season} {band}: attempts {n_got} != {n_exp}")
                if rate_exp is not None and (
                    rate_got is None or abs(rate_got - rate_exp) > RATE_TOL_PCT + 1e-9
                ):
                    bad.append(f"{source} {season} {band}: rate {rate_got} != {rate_exp}")
            for key in ("shooters_32_35",):
                if got[key] != exp[key]:
                    bad.append(f"{source} {season} {key}: {got[key]} != {exp[key]}")
            top = got["top10_share_pct_32_35"]
            if round(top) != exp["top10_share_pct_32_35"]:
                bad.append(
                    f"{source} {season} top10 share: {top:.2f} != {exp['top10_share_pct_32_35']}"
                )
        for ft, n_exp in expected["training_normal_attempts_by_ft"].items():
            n_got = got_source["training_normal_attempts_by_ft"][ft]
            if n_got != n_exp:
                bad.append(f"{source} training {ft} ft: {n_got} != {n_exp}")
        limit = got_source["training_support_limit_ft_min200"]
        if limit != expected["training_support_limit_ft_min200"]:
            bad.append(
                f"{source} support limit {limit} != {expected['training_support_limit_ft_min200']}"
            )
    return bad


def cross_source_differences(summary: dict[str, Any]) -> list[str]:
    """Seasons and bands from 28 ft out where the two sources disagree."""
    a, b = (summary[s]["seasons"] for s in SOURCES)
    return [
        f"{season} {band}: {a[season][band]} vs {b[season][band]}"
        for season in RECON_SEASONS
        for band in BAND_EDGES_FT
        if a[season][band] != b[season][band]
    ]


def _print(summary: dict[str, Any]) -> None:
    for source, s in summary.items():
        print(f"== {source}")
        for season, row in s["seasons"].items():
            bands = "  ".join(
                f"{b}: {row[b][0]} @ " + ("n/a" if row[b][1] is None else f"{row[b][1]:.1f}%")
                for b in BAND_EDGES_FT
            )
            print(
                f"{season}  {bands}  shooters32-35: {row['shooters_32_35']}"
                f"  top10: {row['top10_share_pct_32_35']:.1f}%"
            )
        counts = s["training_normal_attempts_by_ft"]
        print("training normal attempts 30-36 ft:", {k: counts[k] for k in map(str, range(30, 37))})
        print(
            "support limit (min_support=200, start 24 ft):", s["training_support_limit_ft_min200"]
        )


def main(raw_dir: Path) -> dict[str, Any]:
    """Compute the summary, print it, and exit non-zero if it differs from the expected values."""
    summary = summarize(Path(raw_dir))
    _print(summary)
    diffs = cross_source_differences(summary)
    print("cross-source differences:", diffs or "none")
    expected = json.loads((HERE / "recon_expected.json").read_text())
    mismatches = compare(summary, expected)
    if mismatches:
        print("MISMATCH:\n  " + "\n  ".join(mismatches), file=sys.stderr)
        raise SystemExit(1)
    return summary


if __name__ == "__main__":
    main(HERE.parents[1] / "data" / "raw")
