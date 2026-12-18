# HoopOpt Plan 2: Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Place the four-point line with a player-adjusted make-rate model under the rules of Amendment 1, with a bootstrap, a hold-out check, sensitivity runs, two figures and a file of checked numbers.

**Architecture:** `shots/adjusted.py` holds the spline, the penalized fit and the reference shooters. `shots/calibration.py` turns a fitted curve into a line and repeats that over bootstrap draws. `shots/scenarios.py` extends a curve past the support limit and labels it what-if. `shots/evaluation.py` scores the hold-out. All four take plain numpy arrays, so the core package still needs only numpy and scipy. One experiment script joins them to the real data.

**Tech Stack:** Python ≥3.11, numpy, scipy, polars (`data` extra), matplotlib (`plot` extra), pytest, Hypothesis, ruff, mypy, uv.

**Spec:** `experiments/multi_point/preregistration.md`, Amendment 1 (the binding rules) and `docs/superpowers/specs/2026-12-18-part-2-design.md`.

## Global Constraints

- Amendment 1 is binding. Every number below is copied from it. If code and amendment disagree, the amendment wins.
- **Tasks 1 to 7 use synthetic data only.** No one fits or tabulates real make/miss outcomes before Task 8.
- Core dependencies stay `numpy`, `scipy`, `pyyaml`. New modules under `shots/` import without polars or matplotlib.
- Fitted shots: normal play, official points = 3, distance < support limit (34 ft), training seasons 2020-21 to 2023-24.
- Spline knots 23.75, 25.5, 27.5, 30, 34 ft. Distances under 23.75 ft enter the spline as 23.75. Corner: y ≤ √(23.75² − 22²) ≈ 8.9477 ft.
- sd grid {0.05, 0.1, 0.15, 0.2, 0.3, 0.5}; 5 folds of whole games; ties go to the smaller sd.
- Line search 25 to 33 ft in 0.05 ft steps; band just beyond the line is 1 ft.
- Bootstrap 1,000 draws; seed 20261218; percentiles are order statistics over all draws, with "beyond" = `math.inf`.
- Primary case: alpha 0.9, median shooter. Five points at 36 ft, six at 40 ft, what-if exponents m = 1, 2, 4.
- ruff line length 100; `uv run mypy src` clean; every public function has a docstring that states units.
- Prose rules: no puffery, no AI vocabulary, at most one em-dash per document, no "X, not Y".
- The repo is public. No private project names, no raw data, no local absolute paths in any commit.
- Commits end with the Co-Authored-By trailer of the model that wrote them.

## Review Focus

1. A player whose every attempt is a make (or a miss): the penalty keeps the intercept finite. Pinned in Task 2.
2. A bootstrap draw in which a player has zero weight: intercept 0, no NaN, no warning. Pinned in Task 2.
3. A value curve that dips under the target and comes back: the line is the last crossing. Pinned in Task 4.
4. More than half the draws "beyond": the median is `inf`, the placed line is 33 ft and is flagged "at least". Pinned in Task 4.
5. A hold-out player the fit never saw: predicted with intercept 0. Pinned in Task 6.

---

### Task 1: `is_three` on ShotArrays, and drop the scikit-learn extra

**Files:**
- Modify: `src/hoopopt/types.py`, `src/hoopopt/data/normalize.py`, `src/hoopopt/data/synthetic.py`, `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`
- Test: `tests/unit/test_normalize.py`, `tests/unit/test_synthetic.py`

**Interfaces:**
- Produces: `ShotArrays.is_three: NDArray[np.bool_]`, placed after `made`.

- [ ] **Step 1: Write the failing tests**

```python
def test_is_three_comes_from_official_points(...):      # normalize
    # fixture rows with official_points 3, 2, 3
    assert shots.is_three.tolist() == [True, False, True]

def test_null_official_points_is_an_error(...):         # normalize
    with pytest.raises(ValueError, match="official_points"):
        to_shot_arrays(frame_with_a_null_official_points)

def test_synthetic_is_three_matches_the_control_rules():
    s = synthetic_shots(n_games=20, seed=3)
    np.testing.assert_array_equal(s.is_three, nba_2025_26().points_for(s.x_ft, s.y_ft) == 3)
```

- [ ] **Step 2:** Run `uv run pytest tests/unit/test_normalize.py tests/unit/test_synthetic.py -q`. Expected: FAIL, no `is_three`.
- [ ] **Step 3:** Add the field. `to_shot_arrays` sets it from `official_points == 3` and adds `official_points` to its null check. `synthetic_shots` sets it with the control rule set's `points_for`. Update the direct `ShotArrays(...)` call in `test_normalize.py`.
- [ ] **Step 4:** Remove the `model` extra from `pyproject.toml`, run `uv lock`, and remove `"sklearn"` from the core-only job's list in `ci.yml`.
- [ ] **Step 5:** Run `uv run pytest -q`, `uv run pytest -q -m data`, `uv run ruff check`, `uv run ruff format --check`, `uv run mypy src`, `uv lock --check`. Expected: all pass. The data tests must still pass, since no count changes.
- [ ] **Step 6:** Commit: `Add is_three to ShotArrays and drop the unused scikit-learn extra`.

---

### Task 2: The player-adjusted fit

**Files:**
- Create: `src/hoopopt/shots/adjusted.py`
- Test: `tests/unit/test_adjusted.py`

**Interfaces:**
- Produces:

```python
ARC_FT = 23.75
CORNER_BREAK_Y_FT = math.sqrt(23.75**2 - 22.0**2)
DEFAULT_KNOTS_FT = (23.75, 25.5, 27.5, 30.0, 34.0)
SLOPE_CENTER_FT = 27.0

def natural_spline_basis(x: ArrayLike, knots: Sequence[float]) -> NDArray[np.float64]: ...
    # shape (n, len(knots) - 1), no intercept column, linear outside the end knots

def corner_three(y_ft: ArrayLike) -> NDArray[np.bool_]: ...            # y <= CORNER_BREAK_Y_FT

@dataclass(frozen=True)
class AdjustedFit:
    knots_ft: tuple[float, ...]
    beta: NDArray[np.float64]              # intercept, spline terms, corner
    player_intercept: NDArray[np.float64]  # (n_players,)
    player_slope: NDArray[np.float64]      # (n_players,), log-odds per ft about 27 ft; zeros if unused
    sd: float
    sd_slope: float
    n_iter: int
    def make_rate(self, distance_ft: ArrayLike, *, intercept: ArrayLike = 0.0,
                  slope: ArrayLike = 0.0, corner: ArrayLike = False) -> NDArray[np.float64]: ...
    def predict(self, distance_ft: ArrayLike, corner: ArrayLike, player: ArrayLike) -> NDArray[np.float64]: ...
        # player code -1 means never seen: intercept 0, slope 0

class AdjustedDesign:
    def __init__(self, distance_ft, corner, player, *, n_players: int,
                 knots_ft: Sequence[float] = DEFAULT_KNOTS_FT) -> None: ...
    n: int; n_players: int; player: NDArray[np.int64]
    distance_ft: NDArray[np.float64]; corner: NDArray[np.bool_]
    def fit(self, made: ArrayLike, *, sd: float, sd_slope: float = 0.0, weight: ArrayLike | None = None,
            start: AdjustedFit | None = None, tol: float = 1e-8, max_iter: int = 50) -> AdjustedFit: ...
```

- Objective: minimize −Σ wᵢ·loglik(yᵢ, ηᵢ) + Σⱼ uⱼ²/(2 sd²) + Σⱼ vⱼ²/(2 sd_slope²), with ηᵢ = Xᵢβ + u_{j(i)} + v_{j(i)}·(dᵢ' − 27) and dᵢ' = max(dᵢ, 23.75). `sd_slope = 0` leaves v out.
- Algorithm: Newton steps. The player block of the Hessian is block diagonal (1×1, or 2×2 with slopes), so eliminate it and solve the small dense system for β, then back-substitute. Build the player sums with `np.bincount`. Scale the design columns inside the solver and return β on the original scale. Halve the step if the objective rises. Raise `RuntimeError` if it does not converge.

- [ ] **Step 1: Write the failing tests**

```python
def test_spline_is_linear_outside_the_end_knots(): # second differences 0 below 23.75 and above 34
def test_spline_second_derivative_is_continuous_at_interior_knots():

def test_fit_matches_a_general_optimizer():
    # 600 shots, 12 players, weights in {0,1,2}; minimize the same objective with
    # scipy.optimize.minimize(method="BFGS", gtol=1e-8)
    np.testing.assert_allclose(fit.beta, ref_beta, atol=1e-4)
    np.testing.assert_allclose(fit.player_intercept, ref_u, atol=1e-4)
    # repeat with sd_slope=0.03

def test_integer_weights_equal_repeated_rows():
def test_all_makes_player_has_a_finite_intercept():
def test_zero_weight_player_gets_zero_intercept_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ...
    assert fit.player_intercept[k] == 0.0

def test_adjusted_curve_beats_raw_rate_under_selection():
    s = synthetic_shots(n_games=3000, n_shooters=300, skill_sd=0.3, deep_selection=4.0, seed=11)
    # among threes under 34 ft: at 30-33 ft the raw rate exceeds the truth at skill 0 by > 0.03,
    # and the adjusted curve at the mean intercept is within 0.02 of the truth
    assert raw_gap > 0.03 and abs(adjusted_gap) < 0.02

def test_unseen_player_uses_zero_intercept():
def test_rejects_bad_input():   # length mismatch, sd <= 0, player code out of range, negative weight
```

The truth for the selection test is `true_make_probability`, averaged over the same distances.

- [ ] **Step 2:** Run `uv run pytest tests/unit/test_adjusted.py -q`. Expected: FAIL, module missing.
- [ ] **Step 3:** Implement. Add `"hoopopt.shots.adjusted"` to the core-only module list in `ci.yml`.
- [ ] **Step 4:** Run the same tests, then the full gates from Task 1 Step 5. Expected: pass.
- [ ] **Step 5:** Time one fit on 340,000 synthetic rows with 800 players and put the number in the report. Expected: well under 1 s.
- [ ] **Step 6:** Commit: `Add the player-adjusted make-rate fit`.

---

### Task 3: Cross-validated shrinkage and reference shooters

**Files:**
- Modify: `src/hoopopt/shots/adjusted.py`
- Test: `tests/unit/test_adjusted.py`

**Interfaces:**
- Consumes: `AdjustedDesign`, `AdjustedFit`.
- Produces:

```python
SD_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
SD_SLOPE_GRID = (0.0, 0.01, 0.02, 0.03, 0.05)

def game_folds(game: ArrayLike, *, n_folds: int, seed: int) -> NDArray[np.int64]: ...
    # fold per row; unique games sorted, permuted by default_rng(seed), dealt round-robin

@dataclass(frozen=True)
class CvResult:
    best: float
    grid: tuple[float, ...]
    log_loss: tuple[float, ...]     # pooled held-out mean log loss per grid value

def choose_sd(distance_ft, corner, made, player, game, *, n_players: int,
              knots_ft=DEFAULT_KNOTS_FT, grid=SD_GRID, n_folds: int = 5, seed: int) -> CvResult: ...
def choose_sd_slope(..., sd: float, grid=SD_SLOPE_GRID, ...) -> CvResult: ...
    # same arguments as choose_sd plus the fixed sd; grid value 0.0 means no slopes

def weighted_quantile(values: ArrayLike, weights: ArrayLike, q: float) -> float: ...
    # smallest value whose cumulative weight share is >= q; zero-weight values never chosen
def reference_intercept(fit: AdjustedFit, attempts: ArrayLike, q: float) -> float: ...
```

- A player with no shots in the fitting folds is predicted with intercept 0.

- [ ] **Step 1: Write the failing tests**

```python
def test_weighted_quantile_hand_cases():
    assert weighted_quantile([3.0, 1.0, 2.0], [1, 1, 2], 0.5) == 2.0
    assert weighted_quantile([1.0, 2.0], [1, 1], 0.5) == 1.0      # share reaches one half at 1.0
    assert weighted_quantile([1.0, 9.0], [1, 0], 0.9) == 1.0
def test_folds_keep_games_whole_and_are_reproducible():
def test_cv_picks_small_sd_without_skill_and_larger_sd_with_it():
    # skill_sd 0.0 -> best <= 0.1 ; skill_sd 0.4 -> best >= 0.3 (n_games=1500, n_shooters=150)
def test_ties_go_to_the_smaller_sd():    # monkeypatch the per-grid scores to be equal
def test_cv_handles_a_player_seen_in_one_fold_only():
```

- [ ] **Step 2:** Run the tests. Expected: FAIL, names missing.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full gates. Expected: pass.
- [ ] **Step 5:** Commit: `Choose player shrinkage by game-grouped cross-validation`.

---

### Task 4: Line rule, percentiles and accuracy margin

**Files:**
- Create: `src/hoopopt/shots/calibration.py`
- Test: `tests/unit/test_calibration.py`, `tests/property/test_calibration_properties.py`

**Interfaces:**
- Consumes: `AdjustedDesign`, `AdjustedFit`, `reference_intercept`, `weighted_quantile`.
- Produces:

```python
BEYOND = math.inf

def radius_grid(start_ft: float = 25.0, stop_ft: float = 33.0, step_ft: float = 0.05) -> NDArray[np.float64]: ...
def rate_just_beyond(rate: Callable[[NDArray[np.float64]], NDArray[np.float64]], radii_ft: ArrayLike,
                     *, band_ft: float = 1.0, n_sub: int = 20) -> NDArray[np.float64]: ...
    # mean of rate at the n_sub midpoints of [r, r + band_ft]
def line_radius(radii_ft: ArrayLike, value: ArrayLike, target: float) -> float: ...
    # smallest radius with value <= target there and at every larger radius; BEYOND if none
def order_percentile(draws: ArrayLike, q: float) -> float: ...
    # order statistic ceil(q * n), 1-based, at least 1; inf allowed, NaN raises ValueError

@dataclass(frozen=True)
class LineEstimate:
    median_ft: float; low_ft: float; high_ft: float     # inf = beyond the search range
    share_beyond: float
    placed_ft: float                                    # median, or max_line_ft if the median is inf
    at_least: bool                                      # True when the median is inf
def summarize_line(draws_ft: ArrayLike, *, max_line_ft: float, level: float = 0.95) -> LineEstimate: ...

@dataclass(frozen=True)
class ShooterCurves:                  # one row per reference quantile
    radii_ft: NDArray[np.float64]     # (R,)
    quantiles: tuple[float, ...]
    intercept: NDArray[np.float64]    # (Q,)
    rate: NDArray[np.float64]         # (Q, R), mean make rate from r to r + 1 ft, above the break
    e_ref: NDArray[np.float64]        # (Q,), 3 x mean modeled rate over the fitted shots
    rate_at_base: NDArray[np.float64] # (Q,), make rate at base_ft
def shooter_curves(fit: AdjustedFit, design: AdjustedDesign, *, radii_ft: ArrayLike,
                   quantiles: Sequence[float] = (0.5, 0.9), weight: ArrayLike | None = None,
                   base_ft: float = 33.5) -> ShooterCurves: ...

def required_rate(e_ref: ArrayLike, *, alpha: float, points: int) -> NDArray[np.float64]: ...  # alpha*e_ref/points
def accuracy_margin(rate: ArrayLike, e_ref: ArrayLike, *, alpha: float, points: int = 4) -> NDArray[np.float64]: ...
```

- With slopes in the fit, `shooter_curves` uses the second definition in Amendment 1 (sensitivity 2): at each radius, the attempt-weighted quantile over players of their own rate; `e_ref` is 3 times the attempt-weighted quantile of each player's average modeled rate over the fitted locations. For that average, evaluate each player on a 0.25 ft histogram of locations split by corner, and state that in the docstring. `intercept` is NaN in that case.

- [ ] **Step 1: Write the failing tests**

```python
def test_line_is_the_last_crossing():
    r = np.array([25., 26., 27., 28., 29.])
    assert line_radius(r, [1.2, 0.9, 1.1, 0.95, 0.9], 1.0) == 28.0
def test_line_beyond_when_the_last_radius_is_above_target():
    assert line_radius(r, [0.9, 0.9, 0.9, 0.9, 1.01], 1.0) == math.inf
def test_line_at_the_first_radius():
    assert line_radius(r, [0.9] * 5, 1.0) == 25.0
def test_value_equal_to_target_counts():

def test_order_percentile_hand_cases():
    assert order_percentile([1, 2, 3, 4], 0.5) == 2
    assert order_percentile([1, 2, math.inf, math.inf], 0.975) == math.inf
    with pytest.raises(ValueError): order_percentile([1, math.nan], 0.5)
def test_median_beyond_gives_the_fallback():
    e = summarize_line([30., 31., math.inf, math.inf, math.inf], max_line_ft=33.0)
    assert (e.placed_ft, e.at_least, e.share_beyond) == (33.0, True, 0.6)
def test_median_inside_is_placed():
    e = summarize_line([30., 31., 32., math.inf, math.inf], max_line_ft=33.0)
    assert (e.placed_ft, e.at_least) == (32.0, False)

def test_rate_just_beyond_averages_the_band():      # linear rate -> value at r + 0.5
def test_e_ref_is_three_times_the_weighted_mean_rate():
def test_required_rate_and_margin():
    assert required_rate(1.08, alpha=0.9, points=4) == pytest.approx(0.243)

# properties (Hypothesis): for a strictly decreasing value curve the line never moves in when
# the target falls; order_percentile is one of the draws
```

- [ ] **Step 2:** Run the tests. Expected: FAIL, module missing.
- [ ] **Step 3:** Implement. Add `"hoopopt.shots.calibration"` to the core-only module list.
- [ ] **Step 4:** Run the full gates. Expected: pass.
- [ ] **Step 5:** Commit: `Add the line rule, order-statistic percentiles and accuracy margin`.

---

### Task 5: Bootstrap of the whole calibration

**Files:**
- Modify: `src/hoopopt/shots/calibration.py`
- Test: `tests/unit/test_calibration.py`

**Interfaces:**
- Produces:

```python
@dataclass(frozen=True)
class CalibrationDraws:
    radii_ft: NDArray[np.float64]
    quantiles: tuple[float, ...]
    rate: NDArray[np.float64]              # (B, Q, R)
    e_ref: NDArray[np.float64]             # (B, Q)
    rate_at_base: NDArray[np.float64]      # (B, Q)
    beta: NDArray[np.float64]              # (B, p)
    player_intercept: NDArray[np.float64]  # (B, n_players)
    def line_draws(self, *, alpha: float, quantile: float, points: int = 4) -> NDArray[np.float64]: ...

def bootstrap_calibration(design: AdjustedDesign, made: ArrayLike, cluster: ArrayLike, *, sd: float,
                          sd_slope: float = 0.0, radii_ft: ArrayLike, quantiles: Sequence[float] = (0.5, 0.9),
                          n_boot: int, seed: int, base_ft: float = 33.5) -> CalibrationDraws: ...
```

- Each draw resamples clusters with multinomial weights from one seeded generator, as `bootstrap_bin_rates` does, refits starting from the full-data fit, and calls `shooter_curves` with the same weights. `cluster` is the game for the main run and the player for sensitivity 1.

- [ ] **Step 1: Write the failing tests**

```python
def test_bootstrap_is_reproducible_and_seed_sensitive():
def test_known_line_inside_the_range_is_found():
    # synthetic shots whose true line at alpha=0.9 for the mean shooter is 29.0 ft (choose the
    # slope so that 4*p(just beyond 29) = 0.9*e_ref; compute the truth from true_make_probability)
    # n_games=4000, skill_sd=0, n_boot=100: |median - truth| < 1.0, interval covers truth, share_beyond < 0.05
def test_known_line_outside_the_range_is_beyond():
    # shallow slope: share_beyond > 0.95, placed 33.0, at_least True
def test_player_clusters_give_a_different_interval():
def test_line_draws_matches_line_radius_per_draw():
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Keep the unit tests under 30 s in total.
- [ ] **Step 4:** Run the full gates. Expected: pass.
- [ ] **Step 5:** Commit: `Bootstrap the full calibration by cluster`.

---

### Task 6: What-if curves and hold-out scoring

**Files:**
- Create: `src/hoopopt/shots/scenarios.py`, `src/hoopopt/shots/evaluation.py`
- Test: `tests/unit/test_scenarios.py`, `tests/unit/test_evaluation.py`

**Interfaces:**
- Consumes: `AdjustedFit.predict`, `CalibrationDraws`, `rate_just_beyond`.
- Produces:

```python
# scenarios.py
WHAT_IF_EXPONENTS: Mapping[str, float]    # {"optimistic": 1.0, "central": 2.0, "pessimistic": 4.0}
def what_if_rate(distance_ft: ArrayLike, *, rate_at_base: float, exponent: float, base_ft: float = 33.5) -> NDArray[np.float64]: ...
    # rate_at_base * (base_ft / d) ** exponent; ValueError for d < base_ft
@dataclass(frozen=True)
class WhatIfLine:
    label: str                  # always starts with "what-if"
    points: int; radius_ft: float; exponent: float
    make_rate: float            # mean over the 1 ft beyond the line
    value: float                # points * make_rate
def what_if_line(scenario: str, *, points: int, radius_ft: float, rate_at_base: float) -> WhatIfLine: ...

# evaluation.py
def log_loss(p: ArrayLike, made: ArrayLike) -> NDArray[np.float64]: ...      # per shot
def brier(p: ArrayLike, made: ArrayLike) -> NDArray[np.float64]: ...         # per shot
@dataclass(frozen=True)
class Interval: estimate: float; low: float; high: float
def paired_difference(loss_a, loss_b, cluster, *, n_boot: int, seed: int) -> Interval: ...
    # mean(loss_a - loss_b), percentile interval from resampling clusters
@dataclass(frozen=True)
class BandCheck: low_ft: float; high_ft: float; attempts: int; observed: int; expected: float; predicted_low: int; predicted_high: int; inside: bool
def band_reliability(distance_ft, made, p_draws: Iterable[NDArray[np.float64]], *, bands_ft, seed: int) -> list[BandCheck]: ...
    # per draw: Bernoulli make/miss from that draw's rates, summed per band; 95% order-statistic interval
@dataclass(frozen=True)
class RecoveryBias:                        # refit minus truth, mean over simulations
    radii_ft: NDArray[np.float64]          # (R,)
    alphas: tuple[float, ...]
    rate: NDArray[np.float64]              # (R,), make rate just beyond the line
    e_ref: float
    margin: NDArray[np.float64]            # (A, R), percentage points
    margin_se: NDArray[np.float64]         # (A, R), Monte Carlo standard error of margin
def recovery_bias(design: AdjustedDesign, fit: AdjustedFit, *, radii_ft: ArrayLike, alphas: Sequence[float] = (0.9, 1.0),
                  quantile: float = 0.5, n_sim: int = 200, seed: int) -> RecoveryBias: ...
    # the "Recovery check" section of the preregistration
```

- Bands are half open, `[0, 28)`, `[28, 32)`, `[32, 34)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_what_if_matches_the_hand_numbers():
    # 0.312 at 33.5 ft: 36.5 ft -> 0.286, 0.263, 0.221 ; 40.5 ft -> 0.258, 0.213, 0.146 (abs 0.001)
def test_what_if_is_continuous_at_the_base_and_rejects_inner_distances():
def test_every_what_if_line_says_so():      # label.startswith("what-if")
def test_unknown_scenario_is_an_error():
def test_log_loss_and_brier_hand_values():  # p=.25, made -> 1.3863, 0.5625
def test_log_loss_rejects_rates_of_zero_or_one_that_are_wrong():  # ValueError on p outside (0, 1)
def test_paired_difference_of_equal_losses_is_zero():
def test_band_reliability_covers_the_truth_and_flags_a_biased_model():
    # p equal to truth -> inside True ; p inflated by 0.10 with n=3000 -> inside False
def test_recovery_bias_is_reproducible_and_seed_sensitive():
def test_recovery_bias_is_positive_at_depth_when_better_shooters_go_deep():
    # synthetic_shots with skill_sd=0.3 and deep_selection on: rate bias at 32 ft > 2 of its standard errors
def test_recovery_bias_is_small_without_selection():
    # deep_selection=0: |rate bias| at every radius under 0.005
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Add both modules to the core-only list.
- [ ] **Step 4:** Run the full gates. Expected: pass.
- [ ] **Step 5:** Commit: `Add labeled what-if curves and hold-out scoring`.

---

### Task 7: The two figures

**Files:**
- Modify: `src/hoopopt/reporting/plots.py`
- Test: `tests/unit/test_plots.py`

**Interfaces:**
- Consumes: arrays only, so the functions stay free of model code.
- Produces:

```python
@dataclass(frozen=True)
class CurveBand: label: str; center: NDArray[np.float64]; low: NDArray[np.float64]; high: NDArray[np.float64]

def line_value_figure(radii_ft: ArrayLike, curves: Sequence[CurveBand], *, e_ref: float, alpha: float = 0.9,
                      placed_ft: float, at_least: bool) -> Figure: ...
def accuracy_margin_figure(radii_ft: ArrayLike, modeled: CurveBand, *, required: Mapping[str, NDArray[np.float64]],
                           raw: BinTable | None = None) -> Figure: ...
```

- `line_value_figure`: x is the line's distance from 25 to 33 ft, y is expected points per four-point attempt just beyond it. One band per reference shooter, a horizontal line at `e_ref` labeled "a three" and one at `alpha * e_ref` labeled "target". A marker at `placed_ft`, with the text "at least 33 ft" when `at_least`.
- `accuracy_margin_figure`: y is make rate in percent. The modeled band, one line per entry of `required`, the gap shaded, and the raw binned rates as hollow markers labeled "shots players chose".
- Use `PALETTE`, `_style`, `_new_figure`. No text overlaps another label or leaves the axes. Labels sit on the lines; a legend is used only where a direct label does not fit.

- [ ] **Step 1: Write the failing tests:** each function returns a `Figure`; axis labels name units; the "at least 33 ft" text appears only when `at_least`; every text box lies inside the figure and no two overlap (use the renderer, as the existing tests do); raw bins with no attempts are not drawn.
- [ ] **Step 2:** Run `uv run pytest tests/unit/test_plots.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement with synthetic inputs, save both to the scratch directory, and look at them.
- [ ] **Step 4:** Run the full gates. Expected: pass.
- [ ] **Step 5:** Commit: `Add the line-value and accuracy-margin figures`.

---

### Task 8: The real-data run

**Files:**
- Create: `experiments/multi_point/part2_calibration.py`, `experiments/multi_point/part2_numbers.json`, `experiments/multi_point/results/part2-calibration.md`
- Modify: `README.md`
- Test: `tests/integration/test_part2_calibration.py`

**Precondition:** `git merge-base --is-ancestor <commit> origin/main` succeeds for both the Amendment 1 commit and the commit that added its "Recovery check" section. This is the first task that touches real outcomes.

**Interfaces:**
- Consumes: everything above, `read_shots`, `add_strata`, `filter_valid`, `to_shot_arrays`, `verify_file`, `fit_bins`, `support_limit_ft`, `max_supported_line_ft`.
- Produces: the script with `--raw-dir`, `--out-dir` (default `runs/part2`), `--n-boot` (default 1000) and `--update-numbers`; functions `load_fit_shots(raw_dir)`, `point_estimates(shots)`, `main_run(shots, n_boot)`, `holdout_check(...)`, `sensitivity_runs(...)`.

- [ ] **Step 1: Write the failing tests:** a mismatch stops the script; missing raw files stop the script; and one `@pytest.mark.data` test that recomputes the point estimates (no bootstrap) and matches `part2_numbers.json`.
- [ ] **Step 2:** Implement. The script recomputes every value, compares it with the pinned file and exits on a mismatch. `--update-numbers` writes the file. With `--n-boot` under 1000 it skips the pinned bootstrap values and says so.
- [ ] **Step 3:** Run it once with 1,000 draws and `--update-numbers`, then again without, to show it reproduces. Record the run time.
- [ ] **Step 4:** The pinned file holds: shot and player counts; the cross-validation table and chosen sd; beta; both reference intercepts; e_ref; rate, value, required rate and margin at 25, 27, 29, 31 and 33 ft for both shooters; R1 with its interval and share beyond, at every alpha; the what-if table at 36 and 40 ft with required rates; the hold-out results; the recovery bias of the rate and the margin at R1; and one row per sensitivity run.
- [ ] **Step 5:** Write `results/part2-calibration.md`, under 600 words: what the rule gave, the margin, the hold-out verdict, the recovery bias (next to the margin if it is over 1 point at alpha = 0.9), each sensitivity in one line, and anything that went against the expectation written in Amendment 1. No claim beyond the pinned numbers.
- [ ] **Step 6:** Update `README.md`: status, "What works today", "Planned", the limitations line on the player adjustment, and the reproduce commands.
- [ ] **Step 7:** Run the full gates plus `uv run pytest -m data`, `recon_check.py` and `part1_figures.py`. Expected: pass, with Part 1's numbers unchanged.
- [ ] **Step 8:** Commit: `Run the part 2 calibration and pin its numbers`.
