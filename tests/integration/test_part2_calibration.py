"""Part 2's script on synthetic shots: the selection, every reported number and the stops.

The fixtures write made-up shots with a known make rate in nba_data's file format, so the
tests run the script from the raw files to the figures. Only the test marked ``data`` reads
real shots, and it is skipped until ``part2_numbers.json`` exists.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tarfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from hoopopt.data.provenance import ProvenanceError, sha256_file
from hoopopt.shots.adjusted import AdjustedDesign, weighted_quantile
from hoopopt.shots.binned import fit_bins
from hoopopt.shots.calibration import BEYOND, line_radius, order_percentile, summarize_line
from hoopopt.shots.evaluation import Interval, band_reliability

pl = pytest.importorskip("polars")
pytest.importorskip("matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "experiments" / "multi_point" / "part2_calibration.py"
RAW_DIR = REPO_ROOT / "data" / "raw"

SEED = 20261218
N_BOOT = 20  # stands in for the script's 1,000 draws
N_SIM = 4
START_YEARS = (2020, 2021, 2022, 2023, 2024)
N_GAMES = 50  # per season
N_PLAYERS = 60
N_ROOKIES = 5  # seen in the hold-out season only
ROOKIE = N_PLAYERS

# Above-the-break threes per season and 1 ft bin. Over four seasons the bins from 32 ft out
# hold 460, 256, 148 and 60 shots, so support ends at 34 ft at 200 attempts, at 35 ft at 100
# and at 33 ft at 400, as it does in the real counts.
ARC = {24: 1500, 25: 1200, 26: 1000, 27: 800, 28: 600, 29: 400, 30: 250, 31: 180}
ARC |= {32: 115, 33: 64, 34: 37, 35: 15, 36: 5}
CORNER = 1500
LATE_PER_SECOND = 10  # threes at each recorded clock from 0 to 5 s, all made
MISLABELED = 5  # attempts from 26.5 ft labeled 2PT, all made


@dataclass(frozen=True)
class World:
    """The make rate behind the synthetic shots: logistic in distance, plus a corner term.

    Players differ in skill (log-odds) and in how fast they fall off with distance (log-odds
    per ft about 27 ft), by normal draws with standard deviations ``skill_sd`` and ``tilt_sd``.
    """

    intercept: float
    slope_per_ft: float
    skill_sd: float = 0.15
    tilt_sd: float = 0.05
    corner: float = 0.15

    def rate(self, distance_ft: Any, corner: Any = False, skill: Any = 0.0, tilt: Any = 0.0) -> Any:
        d = np.maximum(np.asarray(distance_ft, dtype=float), 23.75)
        eta = self.intercept + self.slope_per_ft * d + self.corner * np.asarray(corner)
        return 1.0 / (1.0 + np.exp(-(eta + skill + tilt * (d - 27.0))))


INSIDE = World(intercept=2.8, slope_per_ft=-0.1347)  # the line is near 29 ft
OUTSIDE = World(intercept=-0.2, slope_per_ft=-0.01, tilt_sd=0.0)  # no line up to 33 ft


@dataclass(frozen=True)
class RawFiles:
    """A raw-data folder of synthetic shots, its checksums and the rows written to it."""

    folder: Path
    sha256: dict[str, str]
    rows: Any  # one polars frame over all seasons, with the true distance and corner flag
    world: World

    def threes(self, start_years: tuple[int, ...], *, cut_s: int = 3, limit: float = 34.0) -> Any:
        """Threes the script should keep, worked out from the rows without package code."""
        clock = 60 * pl.col("MINUTES_REMAINING") + pl.col("SECONDS_REMAINING")
        return self.rows.filter(
            pl.col("start_year").is_in(start_years)
            & (pl.col("SHOT_TYPE") == "3PT Field Goal")
            & (clock > cut_s)
            & (pl.col("distance") < limit)
        )


def _season(rng: np.random.Generator, start_year: int, world: World, skill: Any, tilt: Any) -> Any:
    parts = []
    held_out = start_year == START_YEARS[-1]

    def add(distance: Any, *, label: str = "3PT Field Goal", corner: bool = False, **fixed: Any):
        d = np.asarray(distance, dtype=float)
        n = len(d)
        if corner:
            x, y = rng.choice([-22.3, 22.3], n), rng.uniform(-4.0, 8.5, n)
        else:
            angle = rng.uniform(-1.0, 1.0, n) * np.arcsin(np.minimum(24.0 / d, 0.85))
            x, y = d * np.sin(angle), d * np.cos(angle)
        loc_x, loc_y = np.rint(10 * x).astype(int), np.rint(10 * y).astype(int)
        true_d = np.hypot(loc_x, loc_y) / 10
        player = rng.integers(0, N_PLAYERS + (N_ROOKIES if held_out else 0), n)
        player = np.broadcast_to(fixed.get("player", player), n)
        made = rng.random(n) < world.rate(true_d, corner, skill[player], tilt[player])
        made = np.broadcast_to(fixed.get("made", made), n)
        minutes = np.broadcast_to(fixed.get("minutes", rng.integers(1, 12, n)), n)
        seconds = np.broadcast_to(fixed.get("seconds", rng.integers(0, 60, n)), n)
        game = rng.integers(1, N_GAMES + 1, n)
        parts.append(
            pl.DataFrame(
                {
                    "GAME_ID": [f"2{start_year % 100:02d}{g:05d}" for g in game],
                    "GAME_EVENT_ID": np.arange(n),
                    "PLAYER_ID": 900000 + player,
                    "PLAYER_NAME": [f"Player {p:04d}" for p in player],
                    "TEAM_ID": np.full(n, 1),
                    "PERIOD": rng.integers(1, 5, n),
                    "MINUTES_REMAINING": minutes.astype(np.int64),
                    "SECONDS_REMAINING": seconds.astype(np.int64),
                    "ACTION_TYPE": ["Jump Shot"] * n,
                    "SHOT_TYPE": [label] * n,
                    "LOC_X": loc_x,
                    "LOC_Y": loc_y,
                    "SHOT_ATTEMPTED_FLAG": np.ones(n, dtype=np.int64),
                    "SHOT_MADE_FLAG": made.astype(np.int64),
                    "start_year": np.full(n, start_year),
                    "distance": true_d,
                    "corner": np.full(n, corner),
                }
            )
        )

    for foot, count in ARC.items():
        add(rng.uniform(foot + 0.1, foot + 0.9, count))
    add(np.full(CORNER, 23.0), corner=True)
    add(rng.uniform(1.5, 21.0, 800), label="2PT Field Goal")
    for second in range(6):
        add(np.full(LATE_PER_SECOND, 26.5), minutes=0, seconds=second, made=True)
    add(np.full(MISLABELED, 26.5), label="2PT Field Goal", made=True)
    if start_year == START_YEARS[0]:
        add([18.5])  # alone in its bin, which is then empty in some bootstrap draws
    if held_out:
        add([20.5], player=ROOKIE)  # from a bin with no training threes
    return pl.concat(parts)


def _write_raw_files(folder: Path, world: World, *, seed: int) -> RawFiles:
    rng = np.random.default_rng(seed)
    skill = rng.normal(0.0, world.skill_sd, N_PLAYERS + N_ROOKIES)
    tilt = rng.normal(0.0, world.tilt_sd, N_PLAYERS + N_ROOKIES)
    (folder / "shufinskiy").mkdir(parents=True)
    sha256, seasons = {}, []
    for year in START_YEARS:
        rows = _season(rng, year, world, skill, tilt)
        seasons.append(rows)
        csv = rows.drop("start_year", "distance", "corner").write_csv().encode()
        path = folder / "shufinskiy" / f"shotdetail_{year}.tar.xz"
        with tarfile.open(path, "w:gz", compresslevel=1) as tar:
            member = tarfile.TarInfo(f"shotdetail_{year}.csv")
            member.size = len(csv)
            tar.addfile(member, io.BytesIO(csv))
        sha256[path.name] = sha256_file(path)
    return RawFiles(folder=folder, sha256=sha256, rows=pl.concat(seasons), world=world)


@contextlib.contextmanager
def _synthetic_setup(
    part2: ModuleType, raw: RawFiles, numbers: Path
) -> Iterator[pytest.MonkeyPatch]:
    """Point the script at synthetic files and cut the number of draws and simulations."""
    with pytest.MonkeyPatch.context() as patch:
        pins = tuple(replace(f, sha256=raw.sha256[f.filename]) for f in part2.PINS)
        patch.setattr(part2, "PINS", pins)
        patch.setattr(part2, "NUMBERS", numbers)
        patch.setattr(part2, "N_BOOT", N_BOOT)
        patch.setattr(part2, "N_SIM", N_SIM)
        patch.setattr(part2, "check_rules_are_public", lambda: None)
        yield patch


def _run(part2: ModuleType, raw: RawFiles, out_dir: Path, *flags: str) -> str:
    """Run the script's ``main`` and return what it printed."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        part2.main(["--raw-dir", str(raw.folder), "--out-dir", str(out_dir), *flags])
    return printed.getvalue()


@pytest.fixture(scope="module")
def part2() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("part2_calibration", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["part2_calibration"] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    yield module
    del sys.modules["part2_calibration"]


@pytest.fixture(scope="module")
def raw(tmp_path_factory: pytest.TempPathFactory) -> RawFiles:
    return _write_raw_files(tmp_path_factory.mktemp("raw"), INSIDE, seed=5)


SPIED = (
    "choose_sd",
    "choose_sd_slope",
    "bootstrap_calibration",
    "bootstrap_bin_rates",
    "paired_difference",
    "band_reliability",
    "recovery_bias",
    "line_value_figure",
    "accuracy_margin_figure",
)


@pytest.fixture(scope="module")
def done(part2: ModuleType, raw: RawFiles, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """One complete run with ``--update-numbers``, with the library calls it made."""
    folder = tmp_path_factory.mktemp("done")
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    kept: dict[str, Any] = {}

    def spy(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            calls.append((name, args, kwargs))
            return function(*args, **kwargs)

        return call

    run_all = part2.run_all

    def keep_results(data: Any, n_boot: int) -> Any:
        kept["data"], kept["results"] = data, run_all(data, n_boot)
        return kept["results"]

    with _synthetic_setup(part2, raw, folder / "numbers.json") as patch:
        for name in SPIED:
            patch.setattr(part2, name, spy(name, getattr(part2, name)))
        patch.setattr(part2, "run_all", keep_results)
        printed = _run(part2, raw, folder / "out", "--update-numbers")
    return SimpleNamespace(
        folder=folder,
        text=(folder / "numbers.json").read_text(),
        numbers=json.loads((folder / "numbers.json").read_text()),
        printed=printed,
        calls=calls,
        **kept,
    )


def _leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, item in items:
        here = f"{path}/{key}"
        if isinstance(item, dict | list):
            yield from _leaves(item, here)
        else:
            yield here, item


# --- stops ----------------------------------------------------------------------------------


def test_a_mismatch_stops_the_script(
    part2: ModuleType, raw: RawFiles, done: Any, tmp_path: Path
) -> None:
    wrong = json.loads(done.text)
    wrong["bootstrap"]["holdout"]["bands"][2]["observed"] += 1
    pinned = tmp_path / "numbers.json"
    pinned.write_text(json.dumps(wrong))
    with _synthetic_setup(part2, raw, pinned) as patch:
        patch.setattr(part2, "run_all", lambda data, n_boot: done.results)
        with pytest.raises(SystemExit, match=r"CHECK FAILED.*holdout/bands/2/observed"):
            _run(part2, raw, tmp_path / "out")
        assert not (tmp_path / "out").exists()  # no figure from numbers that do not match
        pinned.write_text(done.text)
        assert "match" in _run(part2, raw, tmp_path / "out")


def test_checker_compares_every_kind_of_value(part2: ModuleType) -> None:
    pinned = {"a": 1, "b": [0.25, "beyond"], "c": {"d": True, "e": None}}
    check = part2.Checker()
    check.compare("x", {"a": 1, "b": [0.25 + 1e-9, "beyond"], "c": {"d": True, "e": None}}, pinned)
    assert check.passed == 5
    wrong: list[Any] = [
        {**pinned, "a": 2},
        {**pinned, "a": True},
        {**pinned, "b": [0.25 + 1e-6, "beyond"]},
        {**pinned, "b": [0.25, 33.0]},
        {**pinned, "b": ["beyond", "beyond"]},
        {**pinned, "b": [0.25]},
        {**pinned, "c": {"d": True}},
        {**pinned, "extra": 1},
        {**pinned, "c": 3},
    ]
    for got in wrong:
        with pytest.raises(SystemExit, match="CHECK FAILED"):
            part2.Checker().compare("x", got, pinned)


def test_missing_raw_files_stop_the_script(part2: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"missing raw files.*shotdetail_2020"):
        part2.load_fit_shots(tmp_path)


def test_a_changed_raw_file_stops_the_script(
    part2: ModuleType, raw: RawFiles, tmp_path: Path
) -> None:
    changed = replace(raw, sha256={**raw.sha256, "shotdetail_2022.tar.xz": "0" * 64})
    with (
        _synthetic_setup(part2, changed, tmp_path / "numbers.json"),
        pytest.raises(ProvenanceError, match=r"shotdetail_2022\.tar\.xz"),
    ):
        part2.load_fit_shots(raw.folder)


def test_a_fit_that_raises_stops_the_run(part2: ModuleType, raw: RawFiles, tmp_path: Path) -> None:
    runs = []
    bootstrap = part2.bootstrap_calibration

    def fail_on_the_third(*args: Any, **kwargs: Any) -> Any:
        runs.append(kwargs)
        if len(runs) == 3:
            raise RuntimeError("bootstrap draw 7 failed")
        return bootstrap(*args, **{**kwargs, "n_boot": 2})

    with _synthetic_setup(part2, raw, tmp_path / "numbers.json") as patch:
        patch.setattr(part2, "bootstrap_calibration", fail_on_the_third)
        with pytest.raises(RuntimeError, match="draw 7"):
            _run(part2, raw, tmp_path / "out", "--update-numbers")
    assert len(runs) == 3
    assert not (tmp_path / "numbers.json").exists() and not (tmp_path / "out").exists()


def test_numbers_are_saved_before_the_figures_are_drawn(
    part2: ModuleType, raw: RawFiles, done: Any, tmp_path: Path
) -> None:
    def fail(*args: Any) -> None:
        raise ValueError("the band misses its curve")

    with _synthetic_setup(part2, raw, tmp_path / "numbers.json") as patch:
        patch.setattr(part2, "run_all", lambda data, n_boot: done.results)
        patch.setattr(part2, "render", fail)
        with pytest.raises(ValueError, match="misses its curve"):
            _run(part2, raw, tmp_path / "out", "--update-numbers")
    assert (tmp_path / "numbers.json").read_text() == done.text


def test_results_print_only_after_they_are_saved_or_checked(
    part2: ModuleType,
    raw: RawFiles,
    done: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pinned = tmp_path / "numbers.json"
    options = ["--raw-dir", str(raw.folder), "--out-dir", str(tmp_path / "out")]

    def in_order(printed: str, *parts: str) -> bool:
        places = [printed.index(part) for part in parts]
        return places == sorted(places)

    with _synthetic_setup(part2, raw, pinned) as patch:
        patch.setattr(part2, "run_all", lambda data, n_boot: done.results)
        part2.main([*options, "--update-numbers"])
        assert in_order(capsys.readouterr().out, "wrote numbers.json", "Fitted: ", "R1: ", ".webp")
        part2.main(options)
        assert in_order(capsys.readouterr().out, "values match", "Fitted: ", "R1: ", ".webp")

        wrong = json.loads(done.text)
        wrong["bootstrap"]["r1"]["share_beyond"] += 0.1
        pinned.write_text(json.dumps(wrong))
        with pytest.raises(SystemExit, match="CHECK FAILED"):
            part2.main(options)
        printed = capsys.readouterr().out
        assert "hold-out: " in printed  # the run got as far as the checks of the designs
        assert "Fitted: " not in printed and "R1: " not in printed


def test_a_missing_number_file_stops_the_script_before_any_work(
    part2: ModuleType, raw: RawFiles, tmp_path: Path
) -> None:
    with _synthetic_setup(part2, raw, tmp_path / "numbers.json") as patch:
        patch.setattr(part2, "load_fit_shots", lambda raw_dir: pytest.fail("shots were read"))
        with pytest.raises(SystemExit, match="--update-numbers"):
            _run(part2, raw, tmp_path)


def test_update_numbers_refuses_fewer_draws(
    part2: ModuleType, raw: RawFiles, tmp_path: Path
) -> None:
    with _synthetic_setup(part2, raw, tmp_path / "numbers.json") as patch:
        patch.setattr(part2, "load_fit_shots", lambda raw_dir: pytest.fail("shots were read"))
        with pytest.raises(SystemExit, match=f"needs {N_BOOT} draws"):
            _run(part2, raw, tmp_path, "--update-numbers", "--n-boot", str(N_BOOT - 1))


# --- rules on public main -------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false")
    command = ["git", "-C", str(repo), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def _repo_with_rules(folder: Path) -> tuple[str, str]:
    """A repository with two commits; returns their hashes, oldest first."""
    _git(folder, "init", "--quiet")
    hashes = []
    for message in ("rules", "recovery"):
        _git(folder, "commit", "--quiet", "--allow-empty", "-m", message)
        hashes.append(_git(folder, "rev-parse", "HEAD"))
    return hashes[0], hashes[1]


def test_rules_missing_from_public_main_stop_the_script(
    part2: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rules, recovery = _repo_with_rules(tmp_path)
    monkeypatch.setattr(part2, "REPO", tmp_path)
    monkeypatch.setattr(part2, "RULE_COMMITS", {rules: "the rules", recovery: "the check"})
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", rules)
    with pytest.raises(SystemExit, match=f"{recovery[:7]} .the check.") as stopped:
        part2.check_rules_are_public()
    assert "the rules" not in str(stopped.value)

    _git(tmp_path, "update-ref", "refs/remotes/origin/main", recovery)
    part2.check_rules_are_public()

    monkeypatch.setattr(part2, "RULE_COMMITS", {"0" * 40: "an unknown commit"})
    with pytest.raises(SystemExit, match="an unknown commit"):
        part2.check_rules_are_public()


@pytest.mark.parametrize("kind", ["no repository", "no remote", "inside another repository"])
def test_an_archive_gets_a_note_and_runs(
    kind: str,
    part2: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = tmp_path / "hoopopt"
    folder.mkdir()
    if kind == "no remote":
        _repo_with_rules(folder)
    if kind == "inside another repository":
        rules, _ = _repo_with_rules(tmp_path)
        _git(tmp_path, "update-ref", "refs/remotes/origin/main", rules)
    monkeypatch.setattr(part2, "REPO", folder)
    part2.check_rules_are_public()
    assert "note:" in capsys.readouterr().out


def test_the_rule_commits_are_the_two_in_the_history(part2: ModuleType) -> None:
    assert [h[:7] for h in part2.RULE_COMMITS] == ["461f699", "83b9eb3"]
    assert all(len(h) == 40 for h in part2.RULE_COMMITS)


def test_no_shot_is_read_before_the_rules_are_public(
    part2: ModuleType, raw: RawFiles, tmp_path: Path
) -> None:
    def refuse() -> None:
        raise SystemExit("rules are not public")

    with _synthetic_setup(part2, raw, tmp_path / "numbers.json") as patch:
        patch.setattr(part2, "check_rules_are_public", refuse)
        patch.setattr(part2, "read_shots", lambda paths: pytest.fail("shots were read"))
        with pytest.raises(SystemExit, match="rules are not public"):
            part2.load_fit_shots(raw.folder)


# --- what is fitted -------------------------------------------------------------------------


def test_fitted_shots_are_normal_play_training_threes_inside_the_limit(
    part2: ModuleType, raw: RawFiles, done: Any
) -> None:
    want = raw.threes(START_YEARS[:4])
    fitted = done.results.main.point.fitted
    assert fitted.design.n == want.height
    np.testing.assert_allclose(np.sort(fitted.design.distance_ft), np.sort(want["distance"]))
    assert int(fitted.shots.made.sum()) == want["SHOT_MADE_FLAG"].sum()
    assert int(fitted.design.corner.sum()) == want["corner"].sum()
    counts = done.numbers["point_estimates"]["counts"]
    assert counts["rows"] == raw.rows.height
    assert counts["fitted_threes"] == want.height
    assert counts["fitted_games"] == want["GAME_ID"].n_unique()
    assert counts["fitted_players"] == want["PLAYER_ID"].n_unique()


@pytest.mark.parametrize(("cut_s", "limit"), [(2, 34.0), (5, 34.0), (3, 35.0), (3, 33.0)])
def test_the_sensitivity_cuts_change_the_fitted_shots(
    cut_s: int, limit: float, part2: ModuleType, raw: RawFiles, done: Any
) -> None:
    fitted = part2.fitted_threes(done.data, cut_s=cut_s, limit_ft=limit)
    assert fitted.design.n == raw.threes(START_YEARS[:4], cut_s=cut_s, limit=limit).height
    assert fitted.design.n != done.results.main.point.fitted.design.n
    assert fitted.design.knots_ft == (23.75, 25.5, 27.5, 30.0, limit)
    assert fitted.radii_ft[0] == 25.0 and fitted.radii_ft[-1] == limit - 1


def test_a_support_limit_that_does_not_suit_the_rules_raises(part2: ModuleType) -> None:
    for limit in (28.0, 30.0, 31.0):
        with pytest.raises(ValueError, match="knot"):
            part2.knots_for(limit)
    assert part2.knots_for(32.0)[-1] == 32.0
    with pytest.raises(ValueError, match=r"0\.05 ft grid"):
        part2.line_radii(33.02)


def test_the_main_run_needs_the_support_limit_of_the_rules(
    part2: ModuleType, done: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(part2, "MIN_SUPPORT", 100)
    with pytest.raises(SystemExit, match="35 ft"):
        part2.check_designs(done.data)


def test_every_design_is_checked_before_the_first_fit(
    part2: ModuleType, done: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert done.printed.index("hold-out: ") < done.printed.index("running with")
    monkeypatch.setattr(AdjustedDesign, "fit", lambda *a, **k: pytest.fail("a fit was run"))
    part2.check_designs(done.data)
    with monkeypatch.context() as patch:
        patch.setattr(part2, "OTHER_MIN_SUPPORTS", (700,))  # support then ends at 32 ft
        part2.check_designs(done.data)
        patch.setattr(part2, "OTHER_MIN_SUPPORTS", (900,))  # and here at 31 ft
        with pytest.raises(ValueError, match="knot"):
            part2.check_designs(done.data)
    monkeypatch.setattr(part2, "BANDS_FT", ((36.0, 38.0),))
    with pytest.raises(SystemExit, match="no hold-out threes from 36 to 38 ft"):
        part2.check_designs(done.data)


def test_game_labels_must_be_unique_across_seasons(part2: ModuleType, done: Any) -> None:
    shots = done.data.arrays
    part2.check_game_labels(shots)
    shared = shots.game_id.copy()
    shared[np.flatnonzero(shots.season == "2021-22")[0]] = shots.game_id[0]
    with pytest.raises(SystemExit, match="more than one season"):
        part2.check_game_labels(replace(shots, game_id=shared))


# --- the pinned numbers ---------------------------------------------------------------------


def test_the_run_writes_every_number_of_the_plan(done: Any) -> None:
    point, boot = done.numbers["point_estimates"], done.numbers["bootstrap"]
    assert set(point["counts"]) >= {"rows", "fitted_threes", "fitted_games", "fitted_players"}
    cv = point["cross_validation"]
    assert cv["sd_grid"] == [0.05, 0.1, 0.15, 0.2, 0.3, 0.5] and len(cv["log_loss"]) == 6
    assert cv["chosen_sd"] == cv["sd_grid"][int(np.argmin(cv["log_loss"]))]
    assert len(point["beta"]) == 6

    radii, margins = {"25", "27", "29", "31", "33"}, {"0.9", "1.0"}
    for shooter in ("median", "p90"):
        row = point["shooters"][shooter]
        assert {"intercept", "e_ref", "rate_at_33_5_ft"} <= set(row)
        assert set(row["required_rate"]) == margins and set(row["by_radius"]) == radii
        for at in row["by_radius"].values():
            assert {"rate", "value", "margin_pct_points"} <= set(at)
            assert set(at["margin_pct_points"]) == margins
        what_if = point["what_if"][shooter]
        assert len(what_if) == 6 and all(label.startswith("what-if, ") for label in what_if)
        assert {(r["points"], r["radius_ft"]) for r in what_if.values()} == {(5, 36.0), (6, 40.0)}
        for case in what_if.values():
            assert {"what_if_make_rate", "what_if_value", "required_rate"} <= set(case)
            assert set(case["required_rate"]) == margins

    assert boot["n_boot"] == N_BOOT
    assert {"radius_ft", "at_least", "text", "share_beyond", "margin_pct_points"} <= set(boot["r1"])
    assert set(boot["r1"]["margin_pct_points"]) == margins
    assert set(boot["lines"]) == {"0.7", "0.8", "0.9", "1.0"}
    for line in boot["lines"].values():
        assert {"median_ft", "low_ft", "high_ft", "share_beyond", "placed_ft"} <= set(line)
    assert set(boot["median"]["by_radius"]) == set(boot["p90"]["by_radius"]) == radii
    for at in boot["median"]["by_radius"].values():
        assert set(at) == {"rate", "value", "margin_pct_points"}

    held = boot["holdout"]
    assert (
        set(held["log_loss"])
        == set(held["brier"])
        == {
            "adjusted",
            "binned",
            "adjusted_minus_binned",
        }
    )
    bands = [(b["low_ft"], b["high_ft"]) for b in held["bands"]]
    assert bands == [(0.0, 28.0), (28.0, 32.0), (32.0, 34.0)]
    assert held["verdict"]
    recovery = boot["recovery"]
    assert recovery["radius_ft"] == boot["r1"]["radius_ft"] and recovery["n_sim"] == N_SIM
    assert "rate_bias" in recovery and set(recovery["margin_bias_pct_points"]) == margins

    assert set(boot["sensitivity"]) == {
        "1_players_resampled",
        "2_player_slopes",
        "3_period_end_2_s",
        "3_period_end_5_s",
        "4_min_support_100",
        "4_min_support_400",
        "5_raw_e_ref",
        "6_binned_model",
        "7_alpha_0.7",
        "7_alpha_0.8",
        "7_alpha_1.0",
        "7_p90_shooter",
    }
    for row in boot["sensitivity"].values():
        assert {"line", "margin_pct_points", "farthest_radius_ft", "alpha", "shooter"} <= set(row)
        assert {"median_ft", "low_ft", "high_ft", "share_beyond"} <= set(row["line"])
        assert set(row["margin_pct_points"]) == {"estimate", "low", "high"}


def test_every_number_is_finite_or_says_beyond(done: Any) -> None:
    for path, value in _leaves(done.numbers):
        if isinstance(value, str):
            assert value == "beyond" or not path.endswith("_ft"), path
        else:
            assert value is not None and math.isfinite(value), path


def test_only_a_line_can_be_beyond(part2: ModuleType) -> None:
    assert part2.feet(BEYOND) == "beyond" and part2.feet(29.05) == 29.05
    assert part2.plain({"a": (1, np.float64(0.5)), "b": np.bool_(True)}) == {"a": [1, 0.5], "b": 1}
    for bad in (math.inf, math.nan):
        with pytest.raises(ValueError, match="rate"):
            part2.plain({"rate": bad})


def test_a_second_run_gives_identical_numbers(
    part2: ModuleType, raw: RawFiles, done: Any, tmp_path: Path
) -> None:
    again = tmp_path / "again.json"
    with _synthetic_setup(part2, raw, again):
        _run(part2, raw, tmp_path / "out", "--update-numbers")
    assert again.read_text() == done.text


def test_fewer_draws_skip_the_bootstrap_values_and_say_so(
    part2: ModuleType, raw: RawFiles, done: Any, tmp_path: Path
) -> None:
    pinned, fewer = tmp_path / "numbers.json", ("--n-boot", str(N_BOOT - 1))
    pinned.write_text(done.text)
    with _synthetic_setup(part2, raw, pinned):
        printed = _run(part2, raw, tmp_path / "out", *fewer)
        assert "skipped the pinned bootstrap values" in printed
        wrong = json.loads(done.text)
        wrong["point_estimates"]["beta"][1] += 0.001
        pinned.write_text(json.dumps(wrong))
        with pytest.raises(SystemExit, match=r"CHECK FAILED.*beta/1"):
            _run(part2, raw, tmp_path / "out", *fewer)
    assert "skipped the pinned bootstrap values" not in done.printed


def test_the_script_runs_the_registered_numbers_of_draws_simulations_and_folds(
    part2: ModuleType,
) -> None:
    # Outside `_synthetic_setup`, so these are the values in the script itself.
    assert (part2.N_BOOT, part2.N_SIM, part2.N_FOLDS) == (1000, 200, 5)


def test_every_random_step_gets_the_seed_and_every_bootstrap_the_same_draws(done: Any) -> None:
    random_steps = [(n, k) for n, _, k in done.calls if not n.endswith("_figure")]
    assert {n for n, _ in random_steps} == set(SPIED[:7])
    assert all(k["seed"] == SEED for _, k in random_steps)
    bootstraps = [(n, k) for n, k in random_steps if n.startswith(("bootstrap", "paired"))]
    assert all(k["n_boot"] == N_BOOT for _, k in bootstraps)
    assert all(k["n_sim"] == N_SIM for n, k in random_steps if n == "recovery_bias")


# --- what the numbers say -------------------------------------------------------------------


def _true_line(raw: RawFiles) -> float:
    """Line of a shooter of average skill under the true curve, on a 0.001 ft grid."""
    fitted = raw.threes(START_YEARS[:4])
    e_ref = 3 * raw.world.rate(fitted["distance"], fitted["corner"]).mean()
    grid = np.arange(25.0, 33.0, 0.001)
    ahead = np.linspace(0, 1, 101)
    value = 4 * raw.world.rate(grid[:, None] + ahead).mean(axis=1)
    return float(grid[np.argmax(value <= 0.9 * e_ref)])


def test_a_known_line_reaches_the_numbers(raw: RawFiles, done: Any) -> None:
    truth = _true_line(raw)
    assert 27.0 < truth < 31.0
    r1 = done.numbers["bootstrap"]["r1"]
    assert not r1["at_least"] and abs(r1["radius_ft"] - truth) < 0.6
    assert r1["text"] == f"{r1['radius_ft']:g} ft"
    line = done.numbers["bootstrap"]["lines"]["0.9"]
    assert line["median_ft"] == line["placed_ft"] == r1["radius_ft"]
    assert f"R1: {r1['text']}" in done.printed and "% of draws" in done.printed


def test_the_fallback_reaches_the_numbers(part2: ModuleType, tmp_path: Path) -> None:
    raw = _write_raw_files(tmp_path / "raw", OUTSIDE, seed=6)
    numbers = tmp_path / "numbers.json"
    with _synthetic_setup(part2, raw, numbers):
        printed = _run(part2, raw, tmp_path / "out", "--update-numbers")
    boot = json.loads(numbers.read_text())["bootstrap"]
    assert boot["r1"]["radius_ft"] == 33.0 and boot["r1"]["at_least"] is True
    assert boot["r1"]["text"] == "at least 33 ft"
    line = boot["lines"]["0.9"]
    assert line["median_ft"] == line["low_ft"] == line["high_ft"] == "beyond"
    assert line["share_beyond"] == 1.0
    assert "R1: at least 33 ft" in printed and "100.0% of draws" in printed


def test_line_text_names_both_ends_of_the_search(part2: ModuleType) -> None:
    def text(draws: list[float]) -> str:
        return part2.placed_text(summarize_line(draws, max_line_ft=33.0), 33.0)

    assert text([25.0]) == "25 ft or closer"
    assert text([29.05]) == "29.05 ft"
    assert text([33.0]) == "33 ft"
    assert text([BEYOND]) == "at least 33 ft"
    assert part2.line_text(part2.feet(BEYOND), 34.0) == "beyond 34 ft"


def test_reported_rates_and_margins_follow_from_the_fit(raw: RawFiles, done: Any) -> None:
    point = done.results.main.point
    row = done.numbers["point_estimates"]["shooters"]["median"]
    attempts = np.bincount(point.fitted.design.player)
    intercept = weighted_quantile(point.fit.player_intercept, attempts, 0.5)
    everywhere = point.fit.make_rate(
        point.fitted.design.distance_ft, intercept=intercept, corner=point.fitted.design.corner
    )
    assert row["e_ref"] == pytest.approx(3 * everywhere.mean(), abs=1e-7)
    rate = point.fit.make_rate(31.0 + (np.arange(20) + 0.5) / 20, intercept=intercept).mean()
    at = row["by_radius"]["31"]
    assert at["rate"] == pytest.approx(rate, abs=1e-7)
    assert at["value"] == pytest.approx(4 * rate, abs=1e-7)
    for alpha in ("0.9", "1.0"):
        need = float(alpha) * 3 * everywhere.mean() / 4
        assert row["required_rate"][alpha] == pytest.approx(need, abs=1e-7)
        assert at["margin_pct_points"][alpha] == pytest.approx(100 * (rate - need), abs=1e-6)


def test_intervals_come_from_the_draws(done: Any) -> None:
    main, boot = done.results.main, done.numbers["bootstrap"]
    i = int(np.flatnonzero(main.point.fitted.radii_ft == 31.0)[0])
    margin = 100 * (main.draws.rate[:, 0, i] - 0.9 * main.draws.e_ref[:, 0] / 4)
    got = boot["median"]["by_radius"]["31"]["margin_pct_points"]["0.9"]
    assert got["low"] == pytest.approx(order_percentile(margin, 0.025), abs=1e-7)
    assert got["high"] == pytest.approx(order_percentile(margin, 0.975), abs=1e-7)
    full = done.numbers["point_estimates"]["shooters"]["median"]["by_radius"]["31"]
    assert got["estimate"] == full["margin_pct_points"]["0.9"]


def test_the_headline_margin_is_taken_at_r1(done: Any) -> None:
    main, r1 = done.results.main, done.numbers["bootstrap"]["r1"]
    i = int(np.flatnonzero(main.point.fitted.radii_ft == r1["radius_ft"])[0])
    for alpha in (0.9, 1.0):
        rate, e_ref = main.point.curves.rate[0, i], main.point.curves.e_ref[0]
        got = r1["margin_pct_points"][f"{alpha:.1f}"]["estimate"]
        assert got == pytest.approx(100 * (rate - alpha * e_ref / 4), abs=1e-7)


def test_the_90th_percentile_shooter_has_intervals_for_line_and_margin_only(done: Any) -> None:
    boot = done.numbers["bootstrap"]
    assert set(boot["p90"]) == {"by_radius"}
    assert all(set(at) == {"margin_pct_points"} for at in boot["p90"]["by_radius"].values())
    row = boot["sensitivity"]["7_p90_shooter"]
    assert set(row["e_ref"]) == {"estimate"}
    full = done.numbers["point_estimates"]["shooters"]["p90"]["e_ref"]
    assert row["e_ref"]["estimate"] == full
    assert row["shooter"] == "p90" and row["alpha"] == 0.9


# --- sensitivity runs -----------------------------------------------------------------------


def test_sensitivity_bootstraps_use_the_right_shots_clusters_and_penalties(done: Any) -> None:
    runs = [(a, k) for n, a, k in done.calls if n == "bootstrap_calibration"]
    fitted = done.results.main.point.fitted
    sd = done.numbers["point_estimates"]["cross_validation"]["chosen_sd"]
    assert len(runs) == 7 and all(k["sd"] == sd for _, k in runs)
    main, players, slopes, cut_2, cut_5, support_100, support_400 = runs
    n_games = len(np.unique(fitted.shots.game_id))
    assert len(np.unique(main[0][2])) == len(np.unique(slopes[0][2])) == n_games
    np.testing.assert_array_equal(players[0][2], fitted.shots.shooter_id)
    assert players[1]["quantiles"] == (0.5,)
    rows = done.numbers["bootstrap"]["sensitivity"]
    assert slopes[1]["sd_slope"] == rows["2_player_slopes"]["chosen_sd_slope"] > 0
    assert all(k.get("sd_slope", 0.0) == 0.0 for _, k in (main, players, cut_2, cut_5))
    assert cut_2[0][0].n > fitted.design.n > cut_5[0][0].n
    assert support_100[0][0].knots_ft[-1] == 35.0 and support_400[0][0].knots_ft[-1] == 33.0
    assert [rows[f"4_min_support_{m}"]["farthest_radius_ft"] for m in (100, 400)] == [34.0, 32.0]
    assert [rows[f"3_period_end_{s}_s"]["farthest_radius_ft"] for s in (2, 5)] == [33.0, 33.0]
    (slope_cv,) = [k for n, _, k in done.calls if n == "choose_sd_slope"]
    assert slope_cv["sd"] == sd


def test_the_slope_run_prints_the_slope_sd_it_chose(part2: ModuleType, done: Any) -> None:
    def printed_row(numbers: Any) -> str:
        lines = part2.describe(numbers).splitlines()
        (row,) = [line for line in lines if line.startswith("  2_player_slopes: ")]
        return row

    numbers = json.loads(done.text)
    slopes = numbers["bootstrap"]["sensitivity"]["2_player_slopes"]
    slopes["chosen_sd_slope"] = 0.03
    assert "slope sd 0.03 per ft" in printed_row(numbers)
    assert "same as the main run" not in printed_row(numbers)
    slopes["chosen_sd_slope"] = 0.0
    assert "slope sd 0 per ft, same as the main run" in printed_row(numbers)


def test_a_slope_sd_of_zero_gives_the_main_run(part2: ModuleType, done: Any) -> None:
    main = done.results.main
    sd = main.point.cv.best
    curves, draws = part2.refit_run(main.point.fitted, sd=sd, sd_slope=0.0, n_boot=main.n_boot)
    row = part2.plain(part2.sensitivity_row(curves, draws))
    boot = done.numbers["bootstrap"]
    assert row["line"] == boot["lines"]["0.9"]
    assert row["e_ref"] == boot["median"]["e_ref"]
    assert row["margin_pct_points"] == boot["median"]["by_radius"]["33"]["margin_pct_points"]["0.9"]


def _draw_weights(
    part2: ModuleType, main: Any, n_boot: int, monkeypatch: pytest.MonkeyPatch
) -> np.ndarray[Any, Any]:
    """Shot weights of each bootstrap draw, as the fit received them: (n_boot, shots)."""
    seen = []
    fit = AdjustedDesign.fit

    def keep_weight(self: AdjustedDesign, made: Any, **kwargs: Any) -> Any:
        if kwargs.get("weight") is not None:
            seen.append(kwargs["weight"])
        return fit(self, made, **kwargs)

    fitted = main.point.fitted
    monkeypatch.setattr(AdjustedDesign, "fit", keep_weight)
    part2.bootstrap_calibration(
        fitted.design,
        fitted.shots.made,
        fitted.shots.game,
        sd=main.point.fit.sd,
        radii_ft=[25.0],
        n_boot=n_boot,
        seed=SEED,
    )
    return np.stack(seen)


def test_raw_e_ref_uses_the_weights_of_each_draw(
    part2: ModuleType, done: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = done.results.main
    weight = _draw_weights(part2, main, 3, monkeypatch)
    made = main.point.fitted.shots.made
    curves, draws = part2.raw_e_ref_run(main)
    assert curves.e_ref[0] == pytest.approx(3 * made.mean())
    want = 3 * (weight @ made) / weight.sum(axis=1)
    np.testing.assert_allclose(draws.e_ref[:3, 0], want, rtol=1e-12)
    np.testing.assert_array_equal(draws.rate, main.draws.rate)
    row = done.numbers["bootstrap"]["sensitivity"]["5_raw_e_ref"]
    assert row["e_ref"]["estimate"] == pytest.approx(3 * made.mean(), abs=1e-7)


def test_binned_run_averages_the_bins_of_each_draw(
    part2: ModuleType, done: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = done.results.main
    shots = main.point.fitted.shots
    weight = _draw_weights(part2, main, 6, monkeypatch).astype(np.int64)
    alone = shots.distance_ft < 19
    assert alone.sum() == 1 and 0 < np.sum(weight[:, alone] == 0) < 6
    curves, draws = part2.binned_run(main)
    at_29_4 = int(np.flatnonzero(np.isclose(curves.radii_ft, 29.4))[0])
    cases = [(np.ones_like(weight[0]), curves.rate[0], curves.e_ref[0])]
    cases += [(weight[b], draws.rate[b, 0], draws.e_ref[b, 0]) for b in range(6)]
    for times, rate, e_ref in cases:
        # Repeating each shot as often as it was drawn gives the same table as weighting it.
        table = fit_bins(np.repeat(shots.distance_ft, times), np.repeat(shots.made, times))
        smoothed = np.nan_to_num(table.smoothed_rate)
        assert rate[at_29_4] == pytest.approx(0.6 * smoothed[29] + 0.4 * smoothed[30])
        assert e_ref == pytest.approx(3 * table.attempts @ smoothed / table.attempts.sum())


def test_sensitivity_lines_follow_the_line_rule(done: Any) -> None:
    point, rows = done.results.main.point, done.numbers["bootstrap"]["sensitivity"]
    for alpha in (0.7, 0.8, 1.0):
        row = rows[f"7_alpha_{alpha}"]
        value, e_ref = 4 * point.curves.rate[0], point.curves.e_ref[0]
        want = line_radius(point.curves.radii_ft, value, alpha * e_ref)
        assert row["line"]["full_data_ft"] == ("beyond" if math.isinf(want) else want)
        margin = 100 * (value[-1] - alpha * e_ref) / 4
        assert row["margin_pct_points"]["estimate"] == pytest.approx(margin, abs=1e-7)
        assert row["alpha"] == alpha and row["farthest_radius_ft"] == 33.0
    others = [row for name, row in rows.items() if not name.startswith("7_alpha")]
    assert all(row["alpha"] == 0.9 for row in others)


# --- hold-out and recovery check ------------------------------------------------------------


def test_the_hold_out_is_the_last_season_and_new_players_get_the_center(
    raw: RawFiles, done: Any
) -> None:
    held = done.numbers["bootstrap"]["holdout"]
    want = raw.threes(START_YEARS[4:])
    assert held["shots"] == want.height and held["games"] == want["GAME_ID"].n_unique()
    known = raw.threes(START_YEARS[:4])["PLAYER_ID"].unique().to_list()
    assert held["shots_by_new_players"] == want.filter(~pl.col("PLAYER_ID").is_in(known)).height > 0

    point = done.results.main.point
    code = {int(p.split(":")[1]): i for i, p in enumerate(point.fitted.player_ids)}
    intercept = [
        point.fit.player_intercept[code[p]] if p in code else 0.0 for p in want["PLAYER_ID"]
    ]
    p = point.fit.make_rate(want["distance"], intercept=intercept, corner=want["corner"])
    made = want["SHOT_MADE_FLAG"].to_numpy()
    loss = -np.mean(np.where(made == 1, np.log(p), np.log(1 - p)))
    assert held["log_loss"]["adjusted"] == pytest.approx(loss, abs=1e-7)
    assert held["brier"]["adjusted"] == pytest.approx(np.mean((p - made) ** 2), abs=1e-7)

    trained = raw.threes(START_YEARS[:4])
    table = fit_bins(trained["distance"], trained["SHOT_MADE_FLAG"])
    q = np.where(table.attempts > 0, table.smoothed_rate, table.prior_mean)
    q = q[np.floor(want["distance"].to_numpy() + 1e-9).astype(int)]
    loss = -np.mean(np.where(made == 1, np.log(q), np.log(1 - q)))
    assert held["log_loss"]["binned"] == pytest.approx(loss, abs=1e-7)
    assert held["shots_in_bins_without_training_threes"] == 1
    for args in [a for n, a, _ in done.calls if n == "paired_difference"]:
        assert len(args[2]) == want.height and len(np.unique(args[2])) == held["games"]
    for score in (held["log_loss"], held["brier"]):
        difference = score["adjusted"] - score["binned"]
        assert score["adjusted_minus_binned"]["estimate"] == pytest.approx(difference, abs=2e-8)
    deep = want.filter(pl.col("distance") >= 32)
    assert held["bands"][2]["attempts"] == deep.height
    assert held["bands"][2]["observed"] == deep["SHOT_MADE_FLAG"].sum()


def test_band_draws_come_from_the_main_bootstrap(part2: ModuleType, done: Any) -> None:
    main = done.results.main
    (args,) = [a for n, a, _ in done.calls if n == "band_reliability"]
    assert iter(args[2]) is args[2]  # a generator, so no draws x shots array is held
    d, corner, codes = np.array([33.0]), np.array([False]), np.array([7])
    rates = [float(p[0]) for p in part2.draw_rates(main, d, corner, codes)]
    assert len(rates) == N_BOOT
    beta, intercept = main.draws.beta[3], main.draws.player_intercept[3, 7]
    fit = replace(main.point.fit, beta=beta)
    assert rates[3] == pytest.approx(float(fit.make_rate(33.0, intercept=intercept)))


def test_binned_prediction_uses_the_bin_rate_or_its_prior(part2: ModuleType) -> None:
    distance = np.repeat([24.5, 26.5], [60, 40])
    made = np.arange(100) % 3 == 0
    table = fit_bins(distance, made)
    got = part2.binned_prediction(table, np.array([24.0, 26.99, 25.5]))
    np.testing.assert_array_equal(
        got, [table.smoothed_rate[24], table.smoothed_rate[26], table.prior_mean[25]]
    )
    with pytest.raises(ValueError, match="30 ft"):
        part2.binned_prediction(table, np.array([24.5, 30.5]))


@pytest.mark.parametrize(
    ("difference", "inside", "expected", "absent"),
    [
        (-0.001, True, ["neither"], ["higher log loss", "fall outside"]),
        (0.0, True, ["neither"], ["higher log loss", "fall outside"]),
        (0.001, True, ["higher log loss"], ["neither", "fall outside"]),
        (-0.001, False, ["from 32 to 34 ft fall outside"], ["neither", "higher log loss"]),
        (0.001, False, ["higher log loss", "from 32 to 34 ft fall outside"], ["neither"]),
    ],
)
def test_the_verdict_follows_the_two_failure_conditions(
    difference: float, inside: bool, expected: list[str], absent: list[str], part2: ModuleType
) -> None:
    text = part2.hold_out_verdict(difference, deep_band_inside=inside)
    assert all(part in text for part in expected)
    assert not any(part in text for part in absent)


@pytest.mark.parametrize(
    ("difference", "inside", "higher_loss", "outside"),
    [
        (-0.01, (False, False, True), False, False),
        (0.01, (True, True, False), True, True),
    ],
)
def test_the_verdict_reads_the_log_loss_and_the_deep_band(
    difference: float,
    inside: tuple[bool, ...],
    higher_loss: bool,
    outside: bool,
    part2: ModuleType,
    done: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def set_bands(*args: Any, **kwargs: Any) -> Any:
        bands = band_reliability(*args, **kwargs)
        return [replace(band, inside=i) for band, i in zip(bands, inside, strict=True)]

    def set_difference(loss_a: Any, loss_b: Any, *args: Any, **kwargs: Any) -> Interval:
        of_log_loss = np.max(loss_a) > 1  # a Brier score is at most 1
        return Interval(difference if of_log_loss else -difference, -1.0, 1.0)

    monkeypatch.setattr(part2, "band_reliability", set_bands)
    monkeypatch.setattr(part2, "paired_difference", set_difference)
    verdict = part2.holdout_check(done.data, done.results.main)["verdict"]
    assert ("higher log loss" in verdict) == higher_loss
    assert ("fall outside" in verdict) == outside


def test_the_recovery_check_runs_at_r1(part2: ModuleType, done: Any) -> None:
    (call,) = [(a, k) for n, a, k in done.calls if n == "recovery_bias"]
    r1 = done.numbers["bootstrap"]["r1"]["radius_ft"]
    assert r1 in call[1]["radii_ft"] and set(call[1]["radii_ft"]) >= {25.0, 33.0}
    assert call[0][1] is done.results.main.point.fit
    bias = part2.recovery_bias(*call[0], **{**call[1], "radii_ft": [r1]})
    got = done.numbers["bootstrap"]["recovery"]
    assert got["rate_bias"]["bias"] == pytest.approx(bias.rate[0], abs=1e-7)
    for a, alpha in enumerate(("0.9", "1.0")):
        margin = got["margin_bias_pct_points"][alpha]["bias"]
        assert margin == pytest.approx(bias.margin[a, 0], abs=1e-7)


def test_recovery_bias_over_one_point_goes_next_to_the_headline(part2: ModuleType) -> None:
    for bias in (1.01, -1.01):
        assert "next to the headline margin" in part2.recovery_placement(bias)
    for bias in (1.0, -1.0, 0.4):
        assert "with the limitations" in part2.recovery_placement(bias)


# --- figures --------------------------------------------------------------------------------


def test_figures_show_the_median_shooter(part2: ModuleType, raw: RawFiles, done: Any) -> None:
    for name in ("line-value", "accuracy-margin"):
        assert (done.folder / "out" / f"{name}.webp").stat().st_size > 5000
    main = done.results.main
    (value,) = [(a, k) for n, a, k in done.calls if n == "line_value_figure"]
    (curve,) = value[0][1]
    np.testing.assert_allclose(curve.center, 4 * main.point.curves.rate[0])
    assert curve.low[-1] == order_percentile(4 * main.draws.rate[:, 0, -1], 0.025)
    assert curve.high[-1] == order_percentile(4 * main.draws.rate[:, 0, -1], 0.975)
    assert value[1]["e_ref"] == main.point.curves.e_ref[0] and value[1]["alpha"] == 0.9
    assert value[1]["placed_ft"] == done.numbers["bootstrap"]["r1"]["radius_ft"]
    assert value[1]["at_least"] is False

    (margin,) = [(a, k) for n, a, k in done.calls if n == "accuracy_margin_figure"]
    np.testing.assert_allclose(margin[0][1].center, main.point.curves.rate[0])
    required = margin[1]["required"]
    assert list(required) == ["needed to match 90% of a three", "needed to match a three"]
    for level, alpha in zip(required.values(), (0.9, 1.0), strict=True):
        np.testing.assert_allclose(level, alpha * main.point.curves.e_ref[0] / 4)
    deep = raw.threes(START_YEARS[:4]).filter(pl.col("distance") >= 33)
    assert margin[1]["raw"].attempts[33] == deep.height


def test_a_band_that_misses_its_curve_stops_the_figures(
    part2: ModuleType, done: Any, tmp_path: Path
) -> None:
    main = done.results.main
    shifted = replace(main, draws=replace(main.draws, rate=main.draws.rate + 0.2))
    with pytest.raises(ValueError, match="low <= center <= high"):
        part2.render(tmp_path, shifted)


# --- real data, phase 2 ---------------------------------------------------------------------


@pytest.mark.data
def test_pinned_point_estimates_match_the_shot_data(part2: ModuleType) -> None:
    if not part2.NUMBERS.is_file():
        pytest.skip("part2_numbers.json does not exist yet")
    if not all((RAW_DIR / "shufinskiy" / f.filename).is_file() for f in part2.PINS):
        pytest.skip("missing raw files")
    point = part2.point_estimates(part2.load_fit_shots(RAW_DIR))
    pinned = json.loads(part2.NUMBERS.read_text())["point_estimates"]
    part2.Checker().compare("point_estimates", part2.plain(point.numbers), pinned)
