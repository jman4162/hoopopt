"""Part 1's pinned numbers must match the shot data, and a mismatch must stop the script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = REPO_ROOT / "experiments" / "multi_point"
RAW_DIR = REPO_ROOT / "data" / "raw"


@pytest.fixture
def part1() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "part1_figures", EXPERIMENT_DIR / "part1_figures.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checker_stops_on_a_mismatch(part1: ModuleType) -> None:
    check = part1.Checker()
    check.equal("same", 1, 1)
    check.close("near", 1.0, 1.04, 0.05)
    assert check.passed == 2
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        check.equal("different", 1, 2)
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        check.close("far", 1.0, 1.2, 0.05)


def test_missing_raw_files_stop_the_script(part1: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="missing raw files"):
        part1.verify(tmp_path)


@pytest.mark.data
def test_pinned_numbers_match_the_shot_data(part1: ModuleType) -> None:
    if not (RAW_DIR / "shufinskiy" / part1.FILES[0]).is_file():
        pytest.skip("missing raw files")
    *_, limit = part1.verify(RAW_DIR)
    assert limit == 34.0


@pytest.mark.data
def test_a_wrong_pinned_number_fails(
    part1: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not (RAW_DIR / "shufinskiy" / part1.FILES[0]).is_file():
        pytest.skip("missing raw files")
    numbers = json.loads(part1.POST_NUMBERS.read_text())
    numbers["total_rows"] += 1
    wrong = tmp_path / "numbers.json"
    wrong.write_text(json.dumps(numbers))
    monkeypatch.setattr(part1, "POST_NUMBERS", wrong)
    with pytest.raises(SystemExit, match="total rows"):
        part1.verify(RAW_DIR)
