"""Reproduce the independent recon tabulation from the pinned raw files."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from hoopopt.data.provenance import PINNED_FILES

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = REPO_ROOT / "experiments" / "multi_point"
BANDS = ("28-31", "32-35", "36-39", "40+")
# The shot files recon_check.py reads; the possession and event files play no part in it.
FOLDERS = {"nba_data": "shufinskiy", "NBA_Shots_04_25": "domsamangy"}

pytestmark = pytest.mark.data


def _load_recon_check() -> ModuleType:
    path = EXPERIMENT_DIR / "recon_check.py"
    spec = importlib.util.spec_from_file_location("recon_check", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def summary() -> dict[str, Any]:
    raw = REPO_ROOT / "data" / "raw"
    needed = [raw / FOLDERS[f.source] / f.filename for f in PINNED_FILES if f.source in FOLDERS]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        pytest.skip(f"missing raw files: {missing}")
    result: dict[str, Any] = _load_recon_check().main(raw)
    return result


@pytest.fixture(scope="module")
def expected() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((EXPERIMENT_DIR / "recon_expected.json").read_text())
    return data


SOURCES = tuple(FOLDERS)


@pytest.mark.parametrize("source", SOURCES)
def test_bands_match(source: str, summary: dict[str, Any], expected: dict[str, Any]) -> None:
    for season, exp in expected["seasons"].items():
        got = summary[source]["seasons"][season]
        for band in BANDS:
            n_exp, rate_exp = exp[band]
            n_got, rate_got = got[band]
            assert n_got == n_exp, (source, season, band)
            if rate_exp is None:
                continue
            assert abs(rate_got - rate_exp) <= 0.05 + 1e-9, (source, season, band)


@pytest.mark.parametrize("source", SOURCES)
def test_shooter_concentration_matches(
    source: str, summary: dict[str, Any], expected: dict[str, Any]
) -> None:
    for season, exp in expected["seasons"].items():
        got = summary[source]["seasons"][season]
        assert got["shooters_32_35"] == exp["shooters_32_35"], (source, season)
        assert round(got["top10_share_pct_32_35"]) == exp["top10_share_pct_32_35"], (source, season)


@pytest.mark.parametrize("source", SOURCES)
def test_training_counts_and_support_limit(
    source: str, summary: dict[str, Any], expected: dict[str, Any]
) -> None:
    got = summary[source]["training_normal_attempts_by_ft"]
    assert {k: got[k] for k in expected["training_normal_attempts_by_ft"]} == expected[
        "training_normal_attempts_by_ft"
    ]
    assert summary[source]["training_support_limit_ft_min200"] == 34.0


def test_main_signature_returns_dict_per_source(summary: dict[str, Any]) -> None:
    assert set(summary) == set(SOURCES)


def test_fetch_data_script_exists() -> None:
    assert (EXPERIMENT_DIR / "fetch_data.py").is_file()
