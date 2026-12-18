# HoopOpt Plan 1: Foundation and Shot Data (slices 0–1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up the `hoopopt` package with court geometry, versioned scoring rules, both NBA shot-data adapters, a binned shot model with uncertainty and support flags, and the blog's first three charts.

**Architecture:** Core (numpy/scipy/pyyaml) holds geometry, rules and the binned model, which take plain numpy arrays. The `data` extra (polars) reads raw files into one canonical table and converts it to a `ShotArrays` dataclass at the boundary. The `plot` extra returns matplotlib figures. The website repo calls the package and saves webp files; it never re-implements the math.

**Tech Stack:** Python ≥3.11, uv, Hatchling, numpy, scipy, pyyaml, polars, matplotlib, pytest, Hypothesis, ruff, mypy, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-17-hoopopt-v0.1-design.md` (design) and `docs/spec-v0.1.md` (source spec). Plans 2+ cover slices 2–6 and are written after this plan ships.

## Global Constraints

- Python `>=3.11`; src layout; Hatchling build; uv for environments; license Apache-2.0.
- Core dependencies only: `numpy`, `scipy`, `pyyaml`. Extras: `data` = polars, pyarrow; `model` = scikit-learn; `plot` = matplotlib.
- No network calls on import, in tests, or in default examples. Only `experiments/multi_point/fetch_data.py` downloads.
- No raw data is committed (`data/` is gitignored). Tests use owned, hand-written fixtures with fictional player names.
- Coordinates: feet, origin at the rim center projected to the floor, x lateral (NBA.com LOC_X sign), y toward midcourt. `angle_rad = atan2(x, y)`: 0 points at midcourt, +π/2 at the +x sideline.
- NBA court: 94 × 50 ft, rim center 5.25 ft from the baseline, so baseline y = −5.25, midcourt y = 41.75, far baseline y = 88.75, sidelines x = ±25.
- Three-point line: arc radius 23.75 ft, corner lines at |x| = 22 ft up to y = √(23.75² − 22²) ≈ 8.9477 ft.
- A shot on a line gets the lower value: "beyond" is strict (`>`). Radial zones apply full court.
- Prose (README, docs, post) follows the global writing rules: no puffery, no AI-vocabulary, ≤1 em-dash per document, no "X, not Y" constructions.
- mypy `strict` on `hoopopt.geometry`, `hoopopt.rules`, `hoopopt.rulesets.*`.
- Tests that need real files carry `@pytest.mark.data` and skip when `data/raw/` lacks them. CI never downloads data.
- Commits end with:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01BnuqRR5oMZKzwJRfFAKEAm
  ```
- Branches: Tasks 1–3 on `slice-0-foundation`; Tasks 4–10 on `slice-1-shot-data`. Push each branch, wait for green CI, then fast-forward `main`. The hoopopt repo is private; pushing it has standing approval. Tasks 11–12 run in `~/Documents/code/personal_website` on a local branch `hoopopt-post` that is never pushed in this plan.

## Review Focus

1. Shots with NaN or off-court coordinates: they are excluded and counted, never scored. `RuleSet.points_for` returns −1 for them (Task 3). `filter_valid` reports counts by reason (Task 6).
2. Overtime periods (PERIOD 5+): seconds left and the period-end stratum work the same as in regulation (Task 6).
3. Exactly-on-line shots and float noise from tenths-of-feet conversion: an on-line shot gets the lower value (Task 3). A distance of 31.999999999999996 bins as 32 ft (Task 8).
4. Backcourt heaves (y > 41.75 ft, up to 88.75): valid, scored by the radial full-court rule (Task 3), and counted in the open-ended overflow bin (Task 8).
5. Empty bins and bootstrap draws with no attempts in a bin give NaN rates, with no zeros and no RuntimeWarning (Task 8).

## Pinned data (used by Tasks 4, 5, 9)

| source | season | url | sha256 |
|---|---|---|---|
| nba_data | 2020-21 | `https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/shotdetail_2020.tar.xz` | `02916ac0a4a0c8dcb1e115ed08ddb49b360305f98f4882c8933a2998b747487d` |
| nba_data | 2021-22 | `…/datasets/shotdetail_2021.tar.xz` | `5b56b6833d179fdef9c76223064c7923717b1add83570becf494a3f1d0a785f2` |
| nba_data | 2022-23 | `…/datasets/shotdetail_2022.tar.xz` | `62533f4e444ef0fc3354cdf6bbc04e249eb14ba9f444e6cd247c3e95d235e46d` |
| nba_data | 2023-24 | `…/datasets/shotdetail_2023.tar.xz` | `303e71f967c199568b345cd73a75e595f1f99532cca3e6ce59afb286b63f840d` |
| nba_data | 2024-25 | `…/datasets/shotdetail_2024.tar.xz` | `950100f9c84fe750ae2ac8eaeb82d24cdfb9f60a9ed04ceaa66f64789d7c216e` |
| nba_data | 2025-26 | `…/datasets/shotdetail_2025.tar.xz` | `dcb6c29edda8463132ab62f63118b5cee80d751bcbee9ad98fa38ebe12e6d33c` |
| NBA_Shots_04_25 | 2020-21 | `https://raw.githubusercontent.com/DomSamangy/NBA_Shots_04_25/69e63559bc17393312ad258c11f93d78be002079/NBA_2021_Shots.csv.zip` | `81af5636e8bfce34f3361d6c0cb886cb9b342a329d036963e2b98be15dc94a26` |
| NBA_Shots_04_25 | 2021-22 | `…/NBA_2022_Shots.csv.zip` | `644a6302b568f2bbf892d482db055505d1b83b7e5c44b28212359a5533b4ddef` |
| NBA_Shots_04_25 | 2022-23 | `…/NBA_2023_Shots.csv.zip` | `df09e7053755f20a03c15b70de40635bf7314c2182449e0a8404bca0042250b2` |
| NBA_Shots_04_25 | 2023-24 | `…/NBA_2024_Shots.csv.zip` | `ab46f9488d8fe5d39e9bff9725f64ea9f4dbe2617cf8373d9e3954bb6bb5bba8` |
| NBA_Shots_04_25 | 2024-25 | `…/NBA_2025_Shots.csv.zip` | `7f04eac61284585b3fa681813841eb08f927f461602a93400df42442eee4ef40` |

Local layout: `data/raw/shufinskiy/shotdetail_<yyyy>.tar.xz` and `data/raw/domsamangy/NBA_<yyyy>_Shots.csv.zip`. All 11 files are already downloaded and verified on this machine.

Observed source facts:
- nba_data `shotdetail` CSV: LOC_X/LOC_Y are integer tenths of feet from the rim. `SHOT_DISTANCE = floor(hypot(LOC_X, LOC_Y)/10)` for every row. All GAME_IDs are regular season (type digit `2`). 2024-25 has 219,527 rows from 1,230 games.
- NBA_Shots_04_25 holds the same rows. Its LOC_X is −LOC_X/10 and its LOC_Y is LOC_Y/10 + 5.25.

---

### Task 1: Project scaffold and CI

**Files:**
- Create: `pyproject.toml`, `LICENSE` (Apache-2.0 full text), `README.md`, `CITATION.cff`, `DATA_SOURCES.md`, `.github/workflows/ci.yml`, `src/hoopopt/__init__.py`, `src/hoopopt/py.typed`, `tests/conftest.py`, `tests/unit/test_package.py`
- Modify: none (`.gitignore` exists)

**Interfaces:**
- Produces: `hoopopt.__version__: str == "0.1.0.dev0"`. Pytest marker `data`. Fixture `raw_dir() -> pathlib.Path` (repo `data/raw`), which skips the test when the directory is missing. Fixture `require_raw(*relative_paths)`: a factory that skips unless every file exists.

- [ ] **Step 1: Create the branch and the pyproject.** `git checkout -b slice-0-foundation`. `pyproject.toml`:
  - `[project]`: name `hoopopt`, version `0.1.0.dev0`, `requires-python = ">=3.11"`, `license = "Apache-2.0"`, author John Hodge.
  - Dependencies: `numpy>=1.26`, `scipy>=1.11`, `pyyaml>=6.0`.
  - Optional dependencies: `data = ["polars>=1.0", "pyarrow>=15"]`, `model = ["scikit-learn>=1.4"]`, `plot = ["matplotlib>=3.8"]`.
  - `[dependency-groups] dev = ["pytest>=8", "hypothesis>=6.100", "ruff>=0.6", "mypy>=1.10", "types-PyYAML"]`.
  - Hatchling build backend.
  - Ruff: line-length 100, target py311, lint select `E,F,I,UP,B,NPY,SIM`.
  - Mypy: python 3.11, `disallow_untyped_defs = true` globally. Overrides `strict = true` for `hoopopt.geometry`, `hoopopt.rules`, `hoopopt.rulesets.*`, and `ignore_missing_imports` for `scipy.*`.
  - Pytest: testpaths `tests`, `addopts = "-ra"`, marker `data: needs pinned raw files under data/raw (skipped when absent)`.
- [ ] **Step 2: Write the failing tests** in `tests/unit/test_package.py`:

```python
import subprocess, sys
import hoopopt

def test_version():
    assert hoopopt.__version__ == "0.1.0.dev0"

def test_import_makes_no_network_calls():
    code = (
        "import socket\n"
        "def boom(*a, **k): raise RuntimeError('network call on import')\n"
        "socket.socket.connect = boom\n"
        "socket.create_connection = boom\n"
        "import hoopopt, pkgutil, importlib\n"
        "for m in pkgutil.walk_packages(hoopopt.__path__, 'hoopopt.'):\n"
        "    try: importlib.import_module(m.name)\n"
        "    except ImportError: pass  # optional extras may be absent\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
```

- [ ] **Step 3: Run `uv sync --all-extras && uv run pytest tests/unit/test_package.py -v`.** Expected: FAIL, because `hoopopt` has no `__version__`.
- [ ] **Step 4: Implement `src/hoopopt/__init__.py`** with `__version__ = "0.1.0.dev0"`, plus an empty `py.typed`. Write `tests/conftest.py` with the `raw_dir` and `require_raw` fixtures.
- [ ] **Step 5: Write the repo files.**
  - `README.md`: three short paragraphs covering what the package studies, its status (pre-release), and how to install for development. Mark it as a stub.
  - `CITATION.cff`: cff-version 1.2.0, title "hoopopt", author John Hodge, version 0.1.0.dev0, license Apache-2.0, repository-code `https://github.com/jman4162/hoopopt`. No email.
  - `DATA_SOURCES.md`: both sources with repository URLs and pinned commits.
    - License status: nba_data is Apache-2.0 for its repository. NBA_Shots_04_25 has no license file. Both mirror NBA.com stats data, whose terms are separate from either repository's license.
    - Raw files are never redistributed here.
    - Checksums live in `hoopopt.data.provenance.PINNED_FILES`.
- [ ] **Step 6: Write `.github/workflows/ci.yml`.**
  - Triggers: push and pull_request.
  - Matrix: os `[ubuntu-latest, macos-latest]` × python `["3.11", "3.13"]`.
  - Steps: checkout, `astral-sh/setup-uv` (current major) with the python version, `uv sync --all-extras`, `uv run ruff check`, `uv run ruff format --check`, `uv run mypy src`, `uv run pytest -m "not data"`.
- [ ] **Step 7: Run `uv run pytest -v && uv run ruff check && uv run ruff format --check && uv run mypy src`.** Expected: all pass.
- [ ] **Step 8: Commit, then push `main` and the branch.**

```bash
git add -- pyproject.toml uv.lock LICENSE README.md CITATION.cff DATA_SOURCES.md .github src tests
git commit -m "Scaffold the hoopopt package, CI and data-source notes"
git push -u origin main && git push -u origin slice-0-foundation
```

### Task 2: Court geometry

**Files:**
- Create: `src/hoopopt/geometry.py`, `tests/unit/test_geometry.py`

**Interfaces:**
- Produces:
  - `Court` (frozen dataclass): `length_ft: float = 94.0`, `width_ft: float = 50.0`, `basket_from_baseline_ft: float = 5.25`. Properties `half_width_ft`, `baseline_y_ft`, `midcourt_y_ft` and `far_baseline_y_ft` return 25.0, −5.25, 41.75 and 88.75.
  - `NBA_COURT: Court`.
  - `distance_ft(x: ArrayLike, y: ArrayLike) -> NDArray[np.float64]`
  - `angle_rad(x, y) -> NDArray[np.float64]`
  - `in_bounds(court: Court, x, y) -> NDArray[np.bool_]` (false for NaN)
  - `arc_points(court: Court, radius_ft: float, n: int = 200) -> tuple[NDArray, NDArray]`: the in-court part of the circle, ordered from −x to +x.
  - `three_point_line_points(court: Court, radius_ft: float = 23.75, corner_ft: float = 22.0, n: int = 200) -> tuple[NDArray, NDArray]`: a polyline from the left baseline, up the corner, over the arc, and down to the right baseline.

- [ ] **Step 1: Write the failing tests:**

```python
import numpy as np, math
from hoopopt.geometry import NBA_COURT, distance_ft, angle_rad, in_bounds, arc_points, three_point_line_points

def test_distance_and_angle():
    assert distance_ft(3, 4) == 5
    assert angle_rad(0, 10) == 0
    assert math.isclose(angle_rad(10, 0), math.pi / 2)
    assert math.isclose(angle_rad(-10, 0), -math.pi / 2)

def test_court_landmarks():
    c = NBA_COURT
    assert (c.half_width_ft, c.baseline_y_ft, c.midcourt_y_ft, c.far_baseline_y_ft) == (25.0, -5.25, 41.75, 88.75)

def test_in_bounds_edges():
    xs = np.array([0, 25, 25.01, 0, 0, 0, 0, np.nan])
    ys = np.array([0, 0, 0, -5.25, -5.3, 88.75, 88.8, 0])
    assert in_bounds(NBA_COURT, xs, ys).tolist() == [True, True, False, True, False, True, False, False]

def test_arc_clipped_to_sidelines():
    x, y = arc_points(NBA_COURT, 32.0)
    assert np.all(np.abs(x) <= 25 + 1e-9)
    assert np.allclose(np.hypot(x, y), 32.0)
    assert math.isclose(x[0], -25.0) and math.isclose(x[-1], 25.0)
    assert math.isclose(y[0], math.sqrt(32**2 - 25**2), rel_tol=1e-9)  # 19.975

def test_short_arc_meets_baseline():
    x, y = arc_points(NBA_COURT, 20.0)
    assert math.isclose(y[0], -5.25) and math.isclose(x[0], -math.sqrt(400 - 5.25**2))

def test_three_point_polyline():
    x, y = three_point_line_points(NBA_COURT)
    assert (x[0], y[0]) == (-22.0, -5.25) and (x[-1], y[-1]) == (22.0, -5.25)
    assert math.isclose(y.max(), 23.75)
    yc = math.sqrt(23.75**2 - 22**2)
    assert np.any(np.isclose(x, -22.0) & np.isclose(y, yc))
```

- [ ] **Step 2: Run `uv run pytest tests/unit/test_geometry.py -v`.** Expected: FAIL (module missing).
- [ ] **Step 3: Implement `geometry.py` with the interfaces above.**
  - For `arc_points`: the visible angle range is limited by the sidelines when radius > 25. When radius ≤ 25, it is limited by the baseline (y ≥ −5.25).
  - Sample `n` angles across the allowed range, symmetric about 0.
- [ ] **Step 4: Run the tests and `uv run mypy src`.** Expected: PASS.
- [ ] **Step 5: Commit** with `git add -- src/hoopopt/geometry.py tests/unit/test_geometry.py` and the message "Add court geometry and arc clipping".

### Task 3: Scoring rules, NBA control ruleset, YAML configs

**Files:**
- Create: `src/hoopopt/rules.py`, `src/hoopopt/rulesets/__init__.py`, `src/hoopopt/rulesets/nba.py`, `configs/rulesets/nba_control.yaml`, `configs/rulesets/nba_reference_32_36_40.yaml`, `tests/unit/test_rules.py`, `tests/property/test_rules_properties.py`
- Modify: `src/hoopopt/__init__.py` (export `RuleSet`, `RadialZone`, `ThreePointLine`, `NBA_COURT`, `nba_2025_26`)

**Interfaces:**
- Consumes: `Court`, `NBA_COURT`, `distance_ft`, `in_bounds` (Task 2).
- Produces:
  - `RuleSetError(ValueError)`.
  - `ThreePointLine(radius_ft: float = 23.75, corner_ft: float = 22.0)` (frozen), with `corner_y_ft -> float` (√(r²−c²)).
  - `RadialZone(points: int, radius_ft: float)` (frozen).
  - `RuleSet` (frozen): `id: str`, `version: str`, `court: Court`, `three_point: ThreePointLine`, `zones: tuple[RadialZone, ...] = ()`, `shot_clock_s: int = 24`, `period_s: int = 720`, `overtime_s: int = 300`, `touch_line: Literal["lower_value"] = "lower_value"`, `eligibility: Literal["full_court"] = "full_court"`, `boundary_tolerance_ft: float = 0.5`. Methods:
    - `points_for(x, y) -> NDArray[np.int8]`: −1 when the location is invalid or out of bounds.
    - `near_boundary(x, y) -> NDArray[np.bool_]`.
    - `with_zones(*zones: RadialZone, id: str | None = None) -> RuleSet`.
    - `max_points -> int`.
  - `nba_2025_26() -> RuleSet` (id `"nba_2025_26"`, version `"2025-26"`, no zones).
  - `load_ruleset(path: str | Path) -> RuleSet`.

- [ ] **Step 1: Write the failing unit tests** (`tests/unit/test_rules.py`):

```python
import numpy as np, pytest
from hoopopt import RadialZone, nba_2025_26
from hoopopt.rules import RuleSetError, load_ruleset

C = nba_2025_26()
M = C.with_zones(RadialZone(4, 32.0), RadialZone(5, 36.0), RadialZone(6, 40.0))

@pytest.mark.parametrize("x,y,pts", [
    (0, 23.7, 2), (0, 23.75, 2), (0, 23.76, 3),        # on the arc -> lower value
    (22.0, 0, 2), (22.01, 0, 3), (-22.5, -5.0, 3),     # corner line
    (21.9, 8.0, 2), (22.1, 8.0, 3), (20, 12, 2), (22.5, 9.5, 3),
])
def test_control_points(x, y, pts):
    assert C.points_for(x, y).item() == pts

@pytest.mark.parametrize("x,y,pts", [
    (0, 31.9, 3), (0, 32.0, 3), (0, 32.1, 4), (0, 36.5, 5), (0, 40.5, 6),
    (0, 60.0, 6),            # backcourt heave counts under the full-court radial rule
    (25, 30, 5),             # d = 39.05
])
def test_multi_zone_points(x, y, pts):
    assert M.points_for(x, y).item() == pts

def test_invalid_locations_score_minus_one():
    assert M.points_for(np.array([np.nan, 30.0]), np.array([10.0, 0.0])).tolist() == [-1, -1]

@pytest.mark.parametrize("zones", [
    (RadialZone(4, 36.0), RadialZone(5, 32.0)),   # radii not increasing
    (RadialZone(4, 32.0), RadialZone(4, 36.0)),   # points not increasing
    (RadialZone(4, 23.0),),                        # inside the three-point arc
    (RadialZone(3, 30.0),),                        # points must be >= 4
])
def test_invalid_rulesets(zones):
    with pytest.raises(RuleSetError):
        C.with_zones(*zones)

def test_with_zones_is_pure_and_names_itself():
    assert C.zones == ()
    assert M.id == "nba_2025_26+4pt32+5pt36+6pt40" and M.max_points == 6

def test_near_boundary():
    xs = np.array([0, 0, 21.6, 0]); ys = np.array([23.5, 23.0, 0, 31.6])
    assert M.near_boundary(xs, ys).tolist() == [True, False, True, True]

def test_load_yaml(tmp_path):
    r = load_ruleset("configs/rulesets/nba_reference_32_36_40.yaml")
    assert [(z.points, z.radius_ft) for z in r.zones] == [(4, 32.0), (5, 36.0), (6, 40.0)]
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: x\nbase: nba_2025_26\nzones: []\nsurprise: 1\n")
    with pytest.raises(RuleSetError):
        load_ruleset(bad)
    evil = tmp_path / "evil.yaml"
    evil.write_text("!!python/object/apply:os.system ['true']\n")
    with pytest.raises(RuleSetError):
        load_ruleset(evil)
```

- [ ] **Step 2: Write the Hypothesis properties** (`tests/property/test_rules_properties.py`):
  - `test_points_monotone_along_a_ray`: angle θ ∈ [−π/2, π/2] and radii 0 ≤ r1 < r2 ≤ 80, both in bounds, imply `M.points_for(r1) <= M.points_for(r2)`.
  - `test_extra_zones_never_change_inner_scoring`: for in-bounds points with distance ≤ 32, `M.points_for == C.points_for`.
  - `test_points_in_allowed_set`: in-bounds points give values in `{2,3,4,5,6}`.
- [ ] **Step 3: Run `uv run pytest tests/unit/test_rules.py tests/property -v`.** Expected: FAIL (module missing).
- [ ] **Step 4: Implement `rules.py`, `rulesets/nba.py`, and the two YAML files.**
  - Three-point "beyond": `|x| > corner_ft` where `y <= corner_y_ft`, otherwise `distance > radius_ft`.
  - Zone k applies when `distance > radius_ft`, and the highest qualifying zone wins.
  - `near_boundary` uses the distance to the corner line (`abs(abs(x) - corner_ft)` for `y <= corner_y`), to the arc (`abs(d - r)` for `y > corner_y`), and to each zone radius, each compared with `boundary_tolerance_ft`.
  - `load_ruleset`:
    - Use `yaml.safe_load` and wrap any `yaml.YAMLError` in `RuleSetError`.
    - Allowed keys: `id`, `version`, `base`, `zones`, `boundary_tolerance_ft`. The only allowed `base` is `nba_2025_26`.
    - Zones are given as `{points, radius_ft}`.
    - The YAML files use the same keys. The control has `zones: []`; the reference has 4@32, 5@36 and 6@40.
- [ ] **Step 5: Run `uv run pytest -v && uv run mypy src && uv run ruff check`.** Expected: PASS.
- [ ] **Step 6: Commit** with the message "Add versioned scoring rules with radial zones and YAML loading". Then push `slice-0-foundation`, wait for green CI (`gh run watch`), and fast-forward main: `git checkout main && git merge --ff-only slice-0-foundation && git push`.

### Task 4: Canonical shot schema, provenance, nba_data adapter

**Files:**
- Create: `src/hoopopt/data/__init__.py`, `src/hoopopt/data/schema.py`, `src/hoopopt/data/provenance.py`, `src/hoopopt/data/adapters.py`, `tests/unit/test_adapters.py`, `tests/fixtures/shotdetail_small.csv`

**Interfaces:**
- Consumes: `distance_ft`, `angle_rad` (Task 2).
- Produces:
  - `CANONICAL_SCHEMA: dict[str, pl.DataType]`, with columns in this order:
    - `league` Utf8, `season` Utf8, `game_id` Utf8, `event_id` Int64 (nullable), `period` Int8, `period_seconds_left` Int16
    - `shooter_id` Utf8, `shooter_name` Utf8, `team_id` Utf8
    - `x_ft`, `y_ft`, `source_x`, `source_y` Float64, `source_units` Utf8
    - `distance_ft`, `angle_rad` Float64, `made` Boolean, `official_points` Int8, `action_type` Utf8
    - `shot_clock_ms` Int32 (always null in these sources), `score_diff_before` Int16 (always null)
    - `source` Utf8, `source_sha256` Utf8
  - `SchemaError(ValueError)` and `validate_schema(df: pl.DataFrame) -> None`.
  - `ProvenanceError(ValueError)`.
  - `PinnedFile(source: str, season: str, url: str, filename: str, sha256: str)`.
  - `PINNED_FILES: tuple[PinnedFile, ...]` (the 11 rows of the pinned-data table).
  - `sha256_file(path) -> str` and `verify_file(path, expected_sha256: str) -> None`.
  - `read_nba_shotdetail(path: str | Path) -> pl.DataFrame` (accepts `.tar.xz` or `.csv`).
  - `read_shots(paths: Iterable[str | Path]) -> pl.DataFrame`: dispatches on the filename (`shotdetail_*` or `NBA_*_Shots*`) and concatenates.

- [ ] **Step 1: Write the fixture** `tests/fixtures/shotdetail_small.csv`. Use the nba_data header, fictional names, and these rows:
  1. GAME_ID `22400001`, GAME_EVENT_ID 7, PLAYER_ID 900001 "Player A", TEAM_ID 1610612737, PERIOD 1, 11 min 43 s, LOC_X −168, LOC_Y 205, `3PT Field Goal`, made 0.
  2. GAME_ID `0022400002`, PERIOD 5, 0 min 2 s, LOC_X 10, LOC_Y 600, `3PT Field Goal`, made 1 (a backcourt heave in overtime).
  3. GAME_ID `42400101`, a playoff game, any values. It must be dropped.
  4. GAME_ID `22400001`, PERIOD 2, 5 min 0 s, LOC_X 0, LOC_Y 50, `2PT Field Goal`, made 1.
- [ ] **Step 2: Write the failing tests:**

```python
import math, tarfile, polars as pl, pytest
from pathlib import Path
from hoopopt.data.adapters import read_nba_shotdetail
from hoopopt.data.schema import validate_schema, CANONICAL_SCHEMA
from hoopopt.data.provenance import PINNED_FILES, sha256_file, verify_file, ProvenanceError

FIX = Path("tests/fixtures/shotdetail_small.csv")

def test_shotdetail_mapping():
    df = read_nba_shotdetail(FIX)
    validate_schema(df)
    assert list(df.columns) == list(CANONICAL_SCHEMA)
    assert df.height == 3                                    # playoff row dropped
    a = df.row(0, named=True)
    assert a["game_id"] == "nba:0022400001" and a["season"] == "2024-25" and a["event_id"] == 7
    assert (a["x_ft"], a["y_ft"]) == (-16.8, 20.5)
    assert math.isclose(a["distance_ft"], math.hypot(16.8, 20.5))
    assert a["official_points"] == 3 and a["made"] is False and a["period_seconds_left"] == 703
    assert a["shooter_id"] == "nba:900001" and a["source_units"] == "tenths_ft_rim_origin"
    b = df.row(1, named=True)
    assert b["game_id"] == "nba:0022400002" and b["period"] == 5 and b["y_ft"] == 60.0
    assert df["shot_clock_ms"].null_count() == 3             # never fabricated

def test_tar_xz_matches_csv(tmp_path):
    tx = tmp_path / "shotdetail_2024.tar.xz"
    with tarfile.open(tx, "w:xz") as t:
        t.add(FIX, arcname="shotdetail_2024.csv")
    left, right = read_nba_shotdetail(tx), read_nba_shotdetail(FIX)
    assert left.drop("source_sha256").equals(right.drop("source_sha256"))

def test_pins_and_verify(tmp_path):
    assert len(PINNED_FILES) == 11 and len({p.sha256 for p in PINNED_FILES}) == 11
    f = tmp_path / "x.bin"; f.write_bytes(b"abc")
    assert sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    with pytest.raises(ProvenanceError):
        verify_file(f, "0" * 64)

@pytest.mark.data
def test_real_season_row_count(require_raw):
    p = require_raw("shufinskiy/shotdetail_2024.tar.xz")[0]
    df = read_nba_shotdetail(p)
    assert df.height == 219_527 and df["game_id"].n_unique() == 1_230
    assert set(df["season"].unique()) == {"2024-25"}
```

- [ ] **Step 3: Run `uv run pytest tests/unit/test_adapters.py -v`.** Expected: FAIL (module missing).
- [ ] **Step 4: Implement the three modules.**
  - Read CSVs with every column as Utf8 (`infer_schema_length=0`), then cast. This preserves GAME_ID leading zeros before `zfill(10)`.
  - Season is the `zfill(10)` GAME_ID characters [3:5] mapped to `f"{2000+yy}-{(yy+1)%100:02d}"`. Keep only rows whose type digit `[2] == "2"` and whose `SHOT_ATTEMPTED_FLAG == "1"`.
  - `x_ft = LOC_X/10`, `y_ft = LOC_Y/10`. Distance and angle come from the geometry functions.
  - `official_points = 3` when SHOT_TYPE starts with `"3PT"`, else 2.
  - `source = "nba_data/shotdetail"`, and `source_sha256 = sha256_file(path)`.
  - `.tar.xz` files are read with `tarfile` (the first `.csv` member) straight into polars from bytes.
- [ ] **Step 5: Run the tests, including `-m data` locally.** Expected: PASS, with the data test running on this machine.
- [ ] **Step 6: Commit** on a new branch `slice-1-shot-data` (created from the updated main), with the message "Add canonical shot schema, pinned provenance and the nba_data adapter".

### Task 5: NBA_Shots_04_25 adapter and cross-source equivalence

**Files:**
- Modify: `src/hoopopt/data/adapters.py` (add `read_domsamangy`)
- Create: `tests/fixtures/domsamangy_small.csv`, `tests/unit/test_adapters_domsamangy.py`

**Interfaces:**
- Produces: `read_domsamangy(path: str | Path) -> pl.DataFrame`. It accepts `.zip` or `.csv` and returns the canonical schema with `source = "NBA_Shots_04_25"` and `source_units = "ft_baseline_origin_mirrored_x"`. `event_id` is null because this source has no GAME_EVENT_ID.

- [ ] **Step 1: Write the fixture.** It holds the same shots as rows 1, 2 and 4 of `shotdetail_small.csv`, in this source's columns:
  - Row 1: `LOC_X 16.8`, `LOC_Y 25.75`, `SHOT_MADE FALSE`, `QUARTER 1`, `MINS_LEFT 11`, `SECS_LEFT 43`, `SEASON_2 2024-25`, `GAME_ID 22400001`.
  - Row 2: `LOC_X -1.0`, `LOC_Y 65.25`, `SHOT_MADE TRUE`, `QUARTER 5`, `MINS_LEFT 0`, `SECS_LEFT 2`.
  - Row 4: `QUARTER 2`, `MINS_LEFT 5`, `SECS_LEFT 0`, `LOC_X 0`, `LOC_Y 10.25`.
- [ ] **Step 2: Write the failing tests:**

```python
import pytest
from pathlib import Path
from hoopopt.data.adapters import read_domsamangy, read_nba_shotdetail

KEY = ["game_id", "period", "period_seconds_left", "shooter_id", "made", "official_points"]

def _canon(df):
    return (df.with_columns(df["x_ft"].round(1), df["y_ft"].round(1))
              .select(KEY + ["x_ft", "y_ft"]).sort(KEY + ["x_ft", "y_ft"]))

def test_domsamangy_mapping_matches_shotdetail():
    d = read_domsamangy(Path("tests/fixtures/domsamangy_small.csv"))
    s = read_nba_shotdetail(Path("tests/fixtures/shotdetail_small.csv"))
    assert _canon(d).equals(_canon(s))
    assert d["event_id"].null_count() == d.height

@pytest.mark.data
def test_sources_agree_for_2024_25(require_raw):
    sd, dm = require_raw("shufinskiy/shotdetail_2024.tar.xz", "domsamangy/NBA_2025_Shots.csv.zip")
    a, b = _canon(read_nba_shotdetail(sd)), _canon(read_domsamangy(dm))
    assert a.height == b.height == 219_527 and a.equals(b)
```

- [ ] **Step 3: Run the tests.** Expected: FAIL (`read_domsamangy` missing).
- [ ] **Step 4: Implement `read_domsamangy`.**
  - `x_ft = -LOC_X`, `y_ft = LOC_Y - 5.25`, so `source_x`/`source_y` hold the raw values.
  - `made = SHOT_MADE.upper() == "TRUE"`, `season = SEASON_2`, `period = QUARTER`, and `period_seconds_left = MINS_LEFT*60 + SECS_LEFT`.
  - Extend `read_shots` to dispatch `NBA_*_Shots*` names to this function.
- [ ] **Step 5: Run the tests (with `-m data`).** Expected: PASS.
- [ ] **Step 6: Commit** with the message "Add the NBA_Shots_04_25 adapter and a cross-source equivalence check".

### Task 6: Strata, filtering, ShotArrays, validation report

**Files:**
- Create: `src/hoopopt/types.py`, `src/hoopopt/data/normalize.py`, `src/hoopopt/data/validate.py`, `tests/unit/test_normalize.py`, `tests/unit/test_validate.py`

**Interfaces:**
- Consumes: `read_nba_shotdetail` (Task 4), `RuleSet.points_for` and `RuleSet.near_boundary` (Task 3), `in_bounds` (Task 2).
- Produces:
  - `ShotArrays` (frozen dataclass, core, in `hoopopt.types`):
    - Fields: `x_ft: NDArray[float64]`, `y_ft`, `made: NDArray[bool_]`, `game: NDArray[int64]` (dense codes), `shooter: NDArray[int64]` (dense codes), `shooter_name: NDArray[np.str_]`, `season: NDArray[np.str_]`, `period_end: NDArray[bool_]`.
    - `__post_init__` checks that all lengths are equal.
    - Property `distance_ft`; methods `select(mask) -> ShotArrays` and `__len__`.
  - `add_strata(df, *, period_end_s: int = 3) -> pl.DataFrame`: adds a Boolean `period_end` column (`period_seconds_left <= period_end_s`).
  - `filter_valid(df, court: Court) -> tuple[pl.DataFrame, dict[str, int]]`: reasons `missing_coordinates` and `out_of_bounds`.
  - `to_shot_arrays(df) -> ShotArrays`: requires a `period_end` column.
  - `ValidationReport` (frozen): `n_rows: int`, `excluded: dict[str, int]`, `official_agree: int`, `official_disagree: int`, `disagree_near_boundary: int`, `null_counts: dict[str, int]`, `rows_by_season: dict[str, int]`, and `to_dict() -> dict`.
  - `validation_report(df, ruleset: RuleSet) -> ValidationReport`: agreement compares `official_points` with `ruleset.points_for` on valid rows, using the control rules.

- [ ] **Step 1: Write the failing tests:**

```python
import numpy as np, polars as pl, pytest
from pathlib import Path
from hoopopt import nba_2025_26, NBA_COURT
from hoopopt.data.adapters import read_nba_shotdetail
from hoopopt.data.normalize import add_strata, filter_valid, to_shot_arrays
from hoopopt.data.validate import validation_report

def _fixture():
    df = read_nba_shotdetail(Path("tests/fixtures/shotdetail_small.csv"))
    bad = df.head(2).with_columns(pl.Series("x_ft", [float("nan"), 0.0]), pl.Series("y_ft", [10.0, 95.0]))
    return pl.concat([df, bad])

def test_period_end_includes_overtime():
    df = add_strata(read_nba_shotdetail(Path("tests/fixtures/shotdetail_small.csv")))
    assert df["period_end"].to_list() == [False, True, False]   # row 2 is OT with 2 s left
    assert add_strata(df, period_end_s=1)["period_end"].to_list() == [False, False, False]

def test_filter_valid_counts_reasons():
    kept, reasons = filter_valid(_fixture(), NBA_COURT)
    assert kept.height == 3 and reasons == {"missing_coordinates": 1, "out_of_bounds": 1}

def test_shot_arrays_codes():
    arr = to_shot_arrays(add_strata(read_nba_shotdetail(Path("tests/fixtures/shotdetail_small.csv"))))
    assert len(arr) == 3 and arr.game.tolist() == [0, 1, 0] and arr.period_end.tolist() == [False, True, False]
    assert np.isclose(arr.distance_ft[2], 5.0)

def test_validation_report_fixture():
    r = validation_report(_fixture(), nba_2025_26())
    assert r.n_rows == 5 and r.excluded == {"missing_coordinates": 1, "out_of_bounds": 1}
    assert r.official_agree == 3 and r.official_disagree == 0
    assert r.null_counts["shot_clock_ms"] == 5 and r.rows_by_season == {"2024-25": 5}

@pytest.mark.data
def test_geometry_agrees_with_official_points_2024_25(require_raw):
    df = read_nba_shotdetail(require_raw("shufinskiy/shotdetail_2024.tar.xz")[0])
    r = validation_report(df, nba_2025_26())
    assert r.official_agree == 219_515 and r.official_disagree == 12
```

- [ ] **Step 2: Run the tests.** Expected: FAIL (modules missing).
- [ ] **Step 3: Implement the modules.**
  - Dense codes use `pl.col(c).rank("dense").cast(pl.Int64) - 1`, so codes follow sorted ID order. In the fixture, `nba:0022400001` < `nba:0022400002`.
  - `validation_report` counts `disagree_near_boundary` as disagreeing rows where `near_boundary` is True. It does not assert a value for it.
- [ ] **Step 4: Run the tests (with `-m data`).** Expected: PASS. Record the real `disagree_near_boundary` value in the commit message.
- [ ] **Step 5: Commit** with the message "Add strata, validity filtering, ShotArrays and the validation report".

### Task 7: Synthetic shot generator

**Files:**
- Create: `src/hoopopt/data/synthetic.py` (core only: numpy, no polars), `tests/unit/test_synthetic.py`

**Interfaces:**
- Consumes: `ShotArrays` (Task 6), `in_bounds`, `NBA_COURT` (Task 2).
- Produces:
  - `true_make_probability(distance_ft: ArrayLike, *, intercept: float = 1.4, slope_per_ft: float = -0.08) -> NDArray[float64]` (logistic in distance).
  - `synthetic_shots(*, n_games: int = 200, shots_per_game: int = 170, n_shooters: int = 150, seed: int = 0, intercept: float = 1.4, slope_per_ft: float = -0.08, skill_sd: float = 0.0, deep_selection: float = 0.0, game_sd: float = 0.0, deep_ft: float = 28.0, period_end_share: float = 0.01) -> ShotArrays`.
  - Shooter names are `"S000"`… and seasons are all `"synthetic"`.

- [ ] **Step 1: Write the failing tests:**

```python
import numpy as np
from hoopopt import NBA_COURT
from hoopopt.geometry import in_bounds
from hoopopt.data.synthetic import synthetic_shots, true_make_probability

def test_deterministic_and_in_bounds():
    a, b = synthetic_shots(seed=7), synthetic_shots(seed=7)
    assert np.array_equal(a.x_ft, b.x_ft) and np.array_equal(a.made, b.made)
    assert in_bounds(NBA_COURT, a.x_ft, a.y_ft).all() and len(a) == 200 * 170

def test_recovers_true_rate_near_the_arc():
    s = synthetic_shots(n_games=600, seed=1)
    m = (s.distance_ft >= 23) & (s.distance_ft < 25)
    p, n = s.made[m].mean(), m.sum()
    truth = true_make_probability(s.distance_ft[m]).mean()
    assert abs(p - truth) < 3 * np.sqrt(truth * (1 - truth) / n)

def test_selection_inflates_raw_deep_rate():
    s = synthetic_shots(n_games=600, seed=2, skill_sd=0.4, deep_selection=3.0)
    deep = s.distance_ft > 30
    assert s.made[deep].mean() - true_make_probability(s.distance_ft[deep]).mean() > 0.03
```

- [ ] **Step 2: Run the tests.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Distance mixture: 30% rim, `1 + |N(0, 2)|`; 20% `U(4, 22)`; 45% `23.75 + Exp(1.5)`; 5% `U(28, 45)`.
  - Angles are uniform within the in-court range for each distance (`|sin θ| ≤ 25/d`, `y ≥ −5.25`).
  - Shooter skill ~ `N(0, skill_sd)`. Deep shots (`d > deep_ft`) draw their shooter with weights `softmax(deep_selection·skill)`; other shots draw uniformly.
  - Game effect ~ `N(0, game_sd)` on the logit.
  - `made ~ Bernoulli(sigmoid(intercept + slope·d + skill + game))`.
  - `period_end` is Bernoulli(`period_end_share`).
  - Use `np.random.default_rng(seed)`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message "Add a seeded synthetic shot generator with optional selection".

### Task 8: Binned shot model with smoothing, cluster bootstrap and support

**Files:**
- Create: `src/hoopopt/shots/__init__.py`, `src/hoopopt/shots/binned.py`, `tests/unit/test_binned.py`

**Interfaces:**
- Consumes: `synthetic_shots`, `true_make_probability` (Task 7, tests only).
- Produces:
  - `BinTable` (frozen):
    - Arrays: `lower_ft`, `upper_ft` (last = `inf`), `attempts` (int64), `makes` (int64), `raw_rate` (NaN at 0 attempts), `prior_mean` (NaN when the window is empty), `smoothed_rate`, `cred_low`, `cred_high`, `supported` (bool).
    - Scalars: `min_support: int`, `prior_strength: float`, `window_bins: int`. Optional arrays `boot_low` and `boot_high` default to None.
    - Method `with_bootstrap(draws: NDArray, level: float = 0.95) -> BinTable`.
  - `fit_bins(distance_ft, made, *, bin_width_ft: float = 1.0, max_ft: float = 50.0, prior_strength: float = 20.0, window_bins: int = 2, min_support: int = 200, credible_level: float = 0.95) -> BinTable`.
  - `bootstrap_bin_rates(distance_ft, made, cluster, *, n_boot: int, seed: int, bin_width_ft: float = 1.0, max_ft: float = 50.0) -> NDArray[float64]`, shape `(n_boot, n_bins)`.
  - `support_limit_ft(table: BinTable, *, start_ft: float) -> float | None`.
  - `max_supported_line_ft(table: BinTable, *, start_ft: float) -> float | None`: `support_limit_ft − bin width`.

- [ ] **Step 1: Write the failing tests:**

```python
import warnings, numpy as np, pytest
from hoopopt.data.synthetic import synthetic_shots, true_make_probability
from hoopopt.shots.binned import fit_bins, bootstrap_bin_rates, support_limit_ft, max_supported_line_ft

def test_recovery_on_synthetic():
    s = synthetic_shots(n_games=800, seed=3)
    t = fit_bins(s.distance_ft, s.made, min_support=500)
    mids = (t.lower_ft + np.minimum(t.upper_ft, t.lower_ft + 1)) / 2
    cover = (t.cred_low <= true_make_probability(mids)) & (true_make_probability(mids) <= t.cred_high)
    assert cover[t.supported].mean() >= 0.85

def test_bin_edges_and_overflow_and_float_noise():
    t = fit_bins(np.array([31.999999999999996, 60.0, 49.9]), np.array([True, False, True]))
    assert len(t.lower_ft) == 51 and np.isinf(t.upper_ft[-1])
    assert t.attempts[32] == 1 and t.attempts[50] == 1 and t.attempts[49] == 1

def test_empty_region_is_nan_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = fit_bins(np.array([0.5, 0.5, 10.5]), np.array([True, False, True]), window_bins=2)
    assert np.isnan(t.raw_rate[5]) and np.isnan(t.smoothed_rate[5]) and not t.supported[5]
    assert t.raw_rate[0] == 0.5

def test_smoothing_sits_between_raw_and_prior():
    s = synthetic_shots(seed=4)
    t = fit_bins(s.distance_ft, s.made)
    ok = t.attempts > 0
    lo = np.minimum(t.raw_rate, t.prior_mean)[ok] - 1e-12
    hi = np.maximum(t.raw_rate, t.prior_mean)[ok] + 1e-12
    assert np.all((lo <= t.smoothed_rate[ok]) & (t.smoothed_rate[ok] <= hi))
    assert np.all((t.cred_low[ok] <= t.smoothed_rate[ok]) & (t.smoothed_rate[ok] <= t.cred_high[ok]))

def test_nan_distance_rejected():
    with pytest.raises(ValueError):
        fit_bins(np.array([np.nan]), np.array([True]))

def test_support_limit_requires_contiguity():
    d = np.concatenate([np.full(300, 30.5), np.full(250, 31.5), np.full(199, 32.5), np.full(500, 33.5)])
    t = fit_bins(d, np.zeros(d.size, bool), min_support=200)
    assert support_limit_ft(t, start_ft=30.0) == 32.0 and max_supported_line_ft(t, start_ft=30.0) == 31.0

def test_bootstrap_reproducible_and_nan_safe():
    s = synthetic_shots(seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = bootstrap_bin_rates(s.distance_ft, s.made, s.game, n_boot=50, seed=9)
    b = bootstrap_bin_rates(s.distance_ft, s.made, s.game, n_boot=50, seed=9)
    assert a.shape == (50, 51) and np.array_equal(a, b, equal_nan=True)
    assert np.isnan(a[:, (fit_bins(s.distance_ft, s.made).attempts == 0)]).all()

def test_cluster_bootstrap_wider_than_iid_when_games_correlate():
    s = synthetic_shots(n_games=200, seed=6, game_sd=1.5)
    by_game = bootstrap_bin_rates(s.distance_ft, s.made, s.game, n_boot=200, seed=1)[:, 2]
    iid = bootstrap_bin_rates(s.distance_ft, s.made, np.arange(len(s)), n_boot=200, seed=1)[:, 2]
    assert np.nanstd(by_game) > 1.2 * np.nanstd(iid)
```

- [ ] **Step 2: Run the tests.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Bin index: `min(floor(d / w + 1e-9), n_regular)`. There are `max_ft/w` regular bins plus one overflow bin.
  - Smoothing ("neighbor-pooled beta prior", labeled empirical Bayes in the docstring):
    - Prior mean `m_i` = makes over attempts summed across bins `[i−window, i+window]`.
    - If that window has no attempts, `smoothed` and both credible bounds are NaN and the bin is unsupported.
    - Posterior: `Beta(makes + κm, attempts − makes + κ(1−m))`. Its mean is `smoothed`; `scipy.stats.beta.ppf` gives the credible bounds.
  - `supported = attempts >= min_support`.
  - Bootstrap:
    - Build per-cluster count matrices with `np.add.at` (clusters × bins).
    - Draw weights with `rng.multinomial(n_clusters, np.full(n_clusters, 1/n_clusters), size=n_boot)`.
    - Rates = `(W @ makes) / (W @ attempts)`, computed with `np.divide(..., where=den > 0, out=np.full(..., nan))`.
  - `support_limit_ft`: start at the bin containing `start_ft` and walk outward while bins are supported. Return the upper edge of the last supported bin, or None if the first bin is unsupported.
  - `with_bootstrap` fills `boot_low` and `boot_high` with `np.nanpercentile`, after first masking all-NaN columns to avoid warnings.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message "Add the binned shot model with smoothing, cluster bootstrap and support limits".

### Task 9: Shooter concentration, preregistration, data fetch, recon check

**Files:**
- Create: `src/hoopopt/shots/selection.py`, `tests/unit/test_selection.py`, `experiments/multi_point/preregistration.md`, `experiments/multi_point/fetch_data.py`, `experiments/multi_point/recon_expected.json`, `experiments/multi_point/recon_check.py`, `tests/integration/test_recon.py`

**Interfaces:**
- Consumes: `PINNED_FILES`, `verify_file` (Task 4), `read_shots`, `add_strata`, `filter_valid`, `to_shot_arrays` (Tasks 4–6), `fit_bins`, `support_limit_ft` (Task 8).
- Produces:
  - `ConcentrationTable` (frozen): `names: tuple[str, ...]`, `attempts: NDArray[int64]`, `makes: NDArray[int64]`, `share: NDArray[float64]`, `cumulative_share: NDArray[float64]`. Sorted by attempts descending, with ties broken by name.
  - `shooter_concentration(shooter_names: ArrayLike, made: ArrayLike) -> ConcentrationTable`.
  - `top_share(table: ConcentrationTable, k: int) -> float`.
  - `recon_check.main(raw_dir: Path) -> dict`: returns the computed summary and exits non-zero on mismatch.

- [ ] **Step 1: Write the failing unit test:**

```python
import numpy as np
from hoopopt.shots.selection import shooter_concentration, top_share

def test_concentration():
    t = shooter_concentration(["a"] * 5 + ["b"] * 3 + ["c"] * 2, [1, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    assert t.names == ("a", "b", "c") and t.attempts.tolist() == [5, 3, 2]
    assert t.makes.tolist() == [1, 2, 0] and np.allclose(t.share, [0.5, 0.3, 0.2])
    assert top_share(t, 2) == 0.8
```

- [ ] **Step 2: Run it.** Expected: FAIL. Implement `selection.py`, rerun, and expect PASS.
- [ ] **Step 3: Write `preregistration.md`.** Dated 2026-12-17, before any model fit. It fixes:
  - Strata: period-end is ≤3 s left in the period (sensitivity 2 and 5 s). Normal play is everything else. Late shot clock is unavailable in these sources.
  - Splits: train 2020-21 to 2023-24; hold out 2024-25; 2025-26 is used only for the heave-attribution audit. Descriptive charts use 2020-21 to 2024-25.
  - Bins: 1 ft from 0, with an overflow bin at 50 ft. Smoothing is κ = 20 pseudo-attempts over a ±2-bin window.
  - Support: `min_support` = 200 normal-play training attempts per bin (sensitivity 100 and 400). The support limit is computed from `start_ft` = 24.
  - Bootstrap: 1,000 game-cluster draws, 95% intervals.
  - Calibration (Plan 2): α ∈ {0.7, 0.8, 0.9, 1.0}. The primary case is α = 0.9 for the 3PA-weighted median shooter, with e_ref taken from the same adjusted model.
  - R1 rule:
    - If a supported crossing exists, R1 is the bootstrap-median crossing.
    - Otherwise R1 = `max_supported_line_ft`, labeled "at least this far".
  - R2/R3 sit on the central what-if curve at `5·p = 0.83·e_ref` and `6·p = 0.67·e_ref`, at least 3 ft apart. The fixed 32/36/40 ft lines are a reference case.
  - Disclosure: during recon the author saw per-bin attempt counts for the training seasons and band-level make rates (28–31, 32–35, 36–39, 40+ ft) for 2020-21 to 2024-25. The expected support limit is therefore already known (34 ft at 200 attempts).
- [ ] **Step 4: Write `fetch_data.py`.**
  - It downloads every `PINNED_FILES` entry with `urllib.request` into `data/raw/<shufinskiy|domsamangy>/<filename>` and calls `verify_file`.
  - It skips files that are present and verified.
  - It prints a one-line notice that the files mirror NBA.com data and are for local research use.
- [ ] **Step 5: Write `recon_expected.json`.** These are values from an independent recon that used `SHOT_DISTANCE` from NBA_Shots_04_25 and kept shots with more than 3 s left. Each band is `[attempts, rate %]`:

```json
{"bands_ft": {"28-31": [28, 31], "32-35": [32, 35], "36-39": [36, 39], "40+": [40, null]},
 "seasons": {
  "2020-21": {"28-31": [4637, 34.7], "32-35": [273, 35.9], "36-39": [37, 24.3], "40+": [9, 11.1], "shooters_32_35": 89, "top10_share_pct_32_35": 53},
  "2021-22": {"28-31": [5116, 33.0], "32-35": [338, 28.4], "36-39": [42, 23.8], "40+": [15, 6.7], "shooters_32_35": 100, "top10_share_pct_32_35": 51},
  "2022-23": {"28-31": [5000, 33.4], "32-35": [284, 30.6], "36-39": [22, 36.4], "40+": [17, 11.8], "shooters_32_35": 93, "top10_share_pct_32_35": 51},
  "2023-24": {"28-31": [5452, 34.4], "32-35": [278, 30.9], "36-39": [25, 24.0], "40+": [12, 8.3], "shooters_32_35": 92, "top10_share_pct_32_35": 46},
  "2024-25": {"28-31": [6888, 33.1], "32-35": [413, 31.0], "36-39": [37, 24.3], "40+": [15, 0.0], "shooters_32_35": 120, "top10_share_pct_32_35": 45}},
 "training_normal_attempts_by_ft": {"30": 2357, "31": 1155, "32": 599, "33": 316, "34": 169, "35": 89, "36": 59},
 "training_support_limit_ft_min200": 34.0}
```

- [ ] **Step 6: Write the failing integration test** `tests/integration/test_recon.py`. It is marked `data` and requires all 11 files. It runs `recon_check.main` and asserts:
  - Attempts and shooter counts match exactly.
  - Rates match to within 0.05 percentage points.
  - Top-10 shares match after rounding to whole percent.
  - Training counts match for 30–36 ft.
  - `support_limit_ft(..., start_ft=24.0) == 34.0` with `min_support=200`.

  The checks run on both the shufinskiy files (2020–2024) and the DomSamangy files.
- [ ] **Step 7: Implement `recon_check.py`** using only package functions. Bands use floor(distance) from `ShotArrays.distance_ft` with the Task 8 epsilon rule. Run `uv run pytest -m data tests/integration -v`. Expected: PASS.
- [ ] **Step 8: Commit** with the message "Pre-register the line study, pin the data fetch and reproduce the recon numbers".

### Task 10: Figures for charts 1–3

**Files:**
- Create: `src/hoopopt/reporting/__init__.py`, `src/hoopopt/reporting/plots.py`, `tests/unit/test_plots.py`

**Interfaces:**
- Consumes: `BinTable` (Task 8), `RuleSet`, `three_point_line_points`, `arc_points` (Tasks 2–3), `ConcentrationTable` (Task 9).
- Produces:
  - `PALETTE: dict[str, str]`, the Wong colors used on john-hodge.com: blue `#0072B2`, vermillion `#D55E00`, green `#009E73`, orange `#E69F00`, sky `#56B4E9`, ink `#333333`, muted `#777777`.
  - `data_cliff_figure(normal: BinTable, period_end: BinTable, *, lines_ft: Sequence[float] = (23.75, 30.0, 32.0, 36.0, 40.0), xlim_ft: tuple[float, float] = (22.0, 51.0), support_limit_ft: float | None = None) -> Figure`.
  - `court_figure(x_ft, y_ft, ruleset: RuleSet, *, extra_arcs_ft: Sequence[float] = (), min_distance_ft: float = 22.0, support_limit_ft: float | None = None, y_max_ft: float = 50.0, gridsize: int = 45) -> Figure`.
  - `shooter_concentration_figure(table: ConcentrationTable, *, band_label: str, top_n: int = 15) -> Figure`.

- [ ] **Step 1: Write the failing smoke tests** (Agg backend, synthetic inputs):

```python
import matplotlib; matplotlib.use("Agg")
import numpy as np
from hoopopt import nba_2025_26, RadialZone
from hoopopt.data.synthetic import synthetic_shots
from hoopopt.shots.binned import fit_bins
from hoopopt.shots.selection import shooter_concentration
from hoopopt.reporting.plots import data_cliff_figure, court_figure, shooter_concentration_figure

S = synthetic_shots(seed=8, skill_sd=0.4, deep_selection=3.0)

def test_data_cliff():
    fig = data_cliff_figure(fit_bins(S.distance_ft[~S.period_end], S.made[~S.period_end]),
                            fit_bins(S.distance_ft[S.period_end], S.made[S.period_end]), support_limit_ft=34.0)
    a, b = fig.axes[:2]
    assert a.get_yscale() == "log" and "attempts" in a.get_ylabel().lower()
    assert "make" in b.get_ylabel().lower()

def test_court_draws_each_arc():
    r = nba_2025_26().with_zones(RadialZone(4, 32.0))
    fig = court_figure(S.x_ft, S.y_ft, r, extra_arcs_ft=(36.0, 40.0), support_limit_ft=34.0)
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert any("4 pt" in s and "32" in s for s in labels) and sum("ft" in s for s in labels) >= 3

def test_concentration_bars():
    deep = S.distance_ft > 30
    t = shooter_concentration(S.shooter_name[deep], S.made[deep])
    fig = shooter_concentration_figure(t, band_label="30+ ft", top_n=10)
    assert len(fig.axes[0].patches) == 10 and "top 10" in fig.axes[0].get_title().lower()
```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Style: white background, grid `#e6e6e6` at 0.6, spines and ticks muted, font size 9.5.
  - **Data cliff:** two stacked axes sharing x.
    - The top axis shows attempts on a log scale as step lines, normal play in blue and period-end in vermillion.
    - The bottom axis shows the smoothed make rate with a credible band for supported normal bins. Unsupported normal bins are hollow markers, and period-end is a vermillion line.
    - Dashed vertical lines mark `lines_ft`, and the region beyond `support_limit_ft` is light gray with the label "below minimum support".
  - **Court:**
    - Court outline, half-court line, 16 ft lane, 6 ft center circle, and the three-point polyline.
    - A hexbin of attempts beyond `min_distance_ft` on a log color scale.
    - Ruleset zone arcs are solid and extra arcs dashed. Each arc gets a text label `"{k} pt · {r:g} ft"` (`"{r:g} ft"` for extra arcs).
    - Hatched shading beyond `support_limit_ft`, with `aspect="equal"`.
  - **Concentration:** horizontal bars of attempt share for the top N, annotated `makes/attempts`. The title reads `f"Top 10 shooters take {top_share:.0%} of {band_label} attempts"`.
- [ ] **Step 4: Run all tests, then `uv run ruff check && uv run mypy src`.** Expected: PASS.
- [ ] **Step 5: Commit** with the message "Add figures for the data cliff, court arcs and shooter concentration". Push `slice-1-shot-data`, wait for green CI, and fast-forward main.

### Task 11: Website figure script (personal_website, local branch)

**Files:**
- Create: `~/Documents/code/personal_website/scripts/hoopopt_figures.py`
- Output: `public/blog/four-point-line/data-cliff.webp`, `court-arcs.webp`, `deep-shooters.webp` (the slug `four-point-line` is a working name)

**Interfaces:**
- Consumes: the public functions from Tasks 4–10 and `experiments/multi_point/recon_expected.json`.

- [ ] **Step 1: Create the branch** with `cd ~/Documents/code/personal_website && git checkout -b hoopopt-post`. Confirm `git status` shows only the pre-existing untracked `newsletter-worker/`.
- [ ] **Step 2: Write the script.** It follows the pattern of `scripts/edgefem_figures.py`: a docstring with the run command and outputs, and verify-before-draw.
  - It loads the 2020-21..2024-25 shufinskiy files, then runs `filter_valid` and `add_strata`.
  - Before drawing, it prints the five-season band table, the 32–35 ft top-10 share and the training support limit. It asserts them against `recon_expected.json` and stops on mismatch.
  - It renders the three figures with the control ruleset plus `extra_arcs_ft=(30, 32, 36, 40)` and `support_limit_ft=34.0`.
  - It saves them as webp at dpi 200.
  - Run command:
    `uv run --project ~/Documents/code/hoopopt --all-extras python scripts/hoopopt_figures.py --raw-dir ~/Documents/code/hoopopt/data/raw`
- [ ] **Step 3: Run it.** Expected: the printed numbers match, and three webp files exist. Open each image (Read tool) and check the labels, arcs and legibility at blog width.
- [ ] **Step 4: Commit locally, without pushing:** `git add -- scripts/hoopopt_figures.py public/blog/four-point-line && git commit -m "Add hoopopt figure script and first three figures"`.

### Task 12: Draft the post's opening sections (personal_website, local branch)

**Files:**
- Create: `~/Documents/code/personal_website/docs/drafts/four-point-line.md`. It stays outside `src/content/` so it cannot be built or published, since the post schema has no draft flag.

- [ ] **Step 1: Draft the opening sections** (about 900–1,200 words, first person, John's technical voice per `docs/WRITING_STYLE.md`):
  - **The question:** where a four-point line would go if NBA shot data placed it, and what five- and six-point shots would do in the last minute.
  - **What leagues have tried:** the PBA 27 ft arc (30/138, 21.7%, first 12 games); the BIG3 30 ft circles (28/102, 27.5%, 2022); and the NBA's 2025-26 heave-recording change. Cite the URLs from `docs/spec-v0.1.md` §13, stripped of tracking parameters.
  - **Where the data runs out:** chart 1 and chart 2, with the five-season band counts from Task 11's printout.
  - **Who takes 32-foot shots:** chart 3 and the selection trap. The raw 31% would make a four-pointer worth 1.24 points per shot. Note that the Berkeley Sports Analytics piece (https://sportsanalytics.studentorg.berkeley.edu/articles/nba-4-point.html) reported a similar naive figure.
  - **What comes next:** a placeholder for Plan 2.
  - Every number quoted must come from Task 11's printout.
- [ ] **Step 2: Run the three writing gates on the draft:**
  `npx --yes slopless docs/drafts/four-point-line.md`,
  `uvx --from "slopscore-lint[all]==0.16.0" slopscore-lint scan docs/drafts/four-point-line.md --profile technical`, and
  `python3 scripts/voice-check.py docs/drafts/four-point-line.md`.
  Fix or consciously accept each flag. The known false positives are "harness", "key", "significant" and "dynamic". Check em-dashes (≤1) and "X, not Y" by hand.
- [ ] **Step 3: Commit locally:** `git add -- docs/drafts/four-point-line.md && git commit -m "Draft the four-point-line post's opening sections"`. Do not push.

---

## Done when

- `main` on `jman4162/hoopopt` (private) has Tasks 1–10, CI is green on Linux and macOS for Python 3.11 and 3.13, and `uv run pytest -m data` passes locally.
- personal_website branch `hoopopt-post` has the figure script, three figures and the draft, all committed locally and unpushed.
- John gets a short report: the three figures, the support limit, the real `disagree_near_boundary` count, and any writing-gate flags accepted.
