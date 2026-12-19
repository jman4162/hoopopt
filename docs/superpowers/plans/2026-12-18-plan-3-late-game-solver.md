# HoopOpt Plan 3: Late-Game Solver Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compute late-game win chances with and without four-, five- and six-point lines, with rates measured on four seasons and one test on a fifth, under the rules of Amendment 2.

**Architecture:** `data/possessions.py` reads the two new source files into tidy tables. `data/late_game.py` turns them into numpy samples. `simulation/` needs only numpy and scipy: `rates.py` (pooled rates and the log-odds move), `endgame.py` (the exact solver), `monte_carlo.py` (an independent simulation of the solver's policy), `compare.py` (tuning and the real-game test). One experiment script joins them to the real data and to part 2's calibration.

**Tech Stack:** Python ≥3.11, numpy, scipy, polars (`data` extra), matplotlib (`plot` extra), pytest, Hypothesis, ruff, mypy, uv.

**Spec:** `experiments/multi_point/preregistration.md`, Amendment 2 (the binding rules, public on main at 7fe42ac since 2026-12-18T22:23Z) and `docs/superpowers/specs/2026-12-18-part-2-design.md`, Stage B.

## Global Constraints

- Amendment 2 is binding. Every number below is copied from it. If code and amendment disagree, the amendment wins.
- **Tasks 1 to 7 never tabulate, print or plot a make, miss, point or winner from the fourth quarter or overtime of a real file.** Real files may be opened for first-quarter rows, column names and possession counts only. Every late-game test uses made-up files. Task 8 is the first late read, and only after its script is on a public branch.
- 2024-25 is scored once, by Task 8. Its late makes never set a rate.
- Training seasons 2020-21, 2021-22, 2022-23, 2023-24. Test season 2024-25. Seed 20261218.
- Late: fourth quarter, 1 to 120 s on the recorded clock. Close: starts within 8 points.
- Solver: seconds 0 to 120, shot clock 24 (14 after an offensive rebound), margin beyond 20 decided, tie at 0 s worth 0.5.
- Look grid {0.02, 0.04, 0.06, 0.08, 0.12} for a2 and a3. Predictions held between 0.001 and 0.999 in the log loss.
- Rule sets: A today; B adds four at 33 ft; C adds five at 36 ft; D adds six at 40 ft.
- Core dependencies stay `numpy`, `scipy`, `pyyaml`. Everything under `simulation/` imports without polars or matplotlib, and `ci.yml`'s core-only list names each new module.
- `experiments/multi_point/part2_calibration.py`, `part2_numbers.json` and the code they run are frozen. `part1_figures.py` and `recon_check.py` still pass.
- Win chances are probabilities in code and percentage points in the numbers file where a key ends in `_pct_points`.
- ruff line length 100; `uv run mypy src` clean on 3.11 and 3.12; every public function has a docstring that states units.
- Prose rules: no puffery, no AI vocabulary, at most one em-dash per document, no "X, not Y".
- The repo is public. No private project names, no raw data, no local absolute paths in any commit.
- Commits end with the Co-Authored-By trailer of the model that wrote them.

## Readings of the amendment

These settle what the text leaves to the builder. None changes a rule.

1. **Event order** is file order. `SCORE` is "visitor - home". The score before an event is the last `SCORE` on an earlier row of the same game, any period, or 0-0.
2. **Home team** is the team whose player events carry `HOMEDESCRIPTION`. A team rebound or team turnover has no `PLAYER1_TEAM_ID`; its team is `PLAYER1_ID`.
3. **Shot type and place** come from `shotdetail` (official points, coordinates), matched on game and `GAME_EVENT_ID` = `EVENTNUM`. Unmatched shots are dropped and counted. Every three counted in p3, p3_must, p3_end and r3 is inside 34 ft.
4. **Free-throw codes:** 10 is "1 of 1", 11 "1 of 2", 12 "2 of 2", 13 to 15 "of 3". `ft` uses codes 10 to 15. The last free throw of a trip is code 10, 12 or 15. Codes 16 and up are technical, flagrant or clear-path and are left out.
5. **The foul behind a "1 of 2"** is the nearest earlier foul row (type 6) by the other team at the same clock, skipping every technical code (11, 12, 13, 16, 17, 18, 19, 25, 30, 32 and 33). Shooting foul: code 2. Intentional foul: codes 1 and 28.
6. **A miss's rebound** is the next type 4 row in the same game and period, if it comes before the next row of type 1, 2 or 3 and its clock is above 0 s.
7. **Margins** are from the side of the team taking the action (the fouled team for `s2`). "Within 8" and "trailing by 3 or more" use the score before the event.
8. **h** is the turnovers of close late possessions, leaving out shot-clock violations, over the total of start minus end seconds, both from `pbpstats`.
9. **k:** for each close possession that starts with the offense ahead, the first intentional foul by the defense with start ≥ clock ≥ end. When two possessions fit, the one that came first in the game (higher start, then higher end); the file is not in time order. The wait is start minus the foul's clock.
10. **Resampling weights** are whole counts per game. `k` is the median of the waits repeated by their counts, then rounded with halves up, and at least 1.
11. **"More than k seconds left"** holds for both foul rules, "trailing" and "any".
12. **A shot's rate group** at second t: end (t ≤ 3, or the last second of the shot clock), else p3_must (a three or deeper, trailing by 3 or more, t ≤ 24), else regular.
13. **The kind a possession ends in** is set by its last event before the change of possession or the end of the game: a shot's points (a shooting foul on a two counts as two), a foul, or a turnover. A possession with none of these is "none". A missed shot that the offense rebounds and then loses counts as a turnover. The write-up says so.
14. **The "worth three" run** keeps the four's look and make rate and scores it 3.
15. **Interval draws** are the first 200 of the calibration's bootstrap, regenerated from its seed. Game weights are regenerated from the same generator and checked by refitting draw 0.

## Review Focus

1. A team rebound or turnover, which has no player team: it must count for the right side. Pinned in Task 1.
2. Two possessions that touch the same second, or a possession of zero length: no event is counted twice. Pinned in Task 2.
3. A resample in which a rate has no attempts, or a group makes every shot: a named error, never a NaN that reaches the solver. Pinned in Task 2.
4. A win chance of exactly 0 or 1 in the log loss. Pinned in Task 5.
5. A 2024-25 file reaching a rate or the tuning. Pinned in Task 7.

---

### Task 1: Pins and the possession and event readers

**Files:**
- Modify: `src/hoopopt/data/provenance.py`, `experiments/multi_point/fetch_data.py`, `tests/unit/test_adapters.py` (pin count 11 becomes 21), `tests/integration/test_recon.py` (its source-to-folder rule), `DATA_SOURCES.md`
- Create: `src/hoopopt/data/possessions.py`, `tests/fixtures/pbpstats_small.csv`, `tests/fixtures/nbastats_small.csv`
- Test: `tests/unit/test_possessions.py`, `tests/integration/test_possession_layout.py`

**Interfaces:**
- Produces:

```python
def read_possessions(path: str | Path) -> pl.DataFrame
    # one row per possession, regular season only, in file order:
    # season, game_id ("nba:0022200001"), period, defense (team abbreviation), start_s, end_s,
    # start_margin (offense's side), turnovers, clock_violation (bool), records, order
def read_events(path: str | Path) -> pl.DataFrame
    # one row per event in file order:
    # season, game_id, event_id, order, period, seconds_left, type, action, team (abbreviation or
    # null), is_miss (bool), points (what the attempt is worth: 1 for a free throw, 3 for a shot whose
    # text says 3PT, 2 for any other shot, null for every other event), home_team, away_team, home_before, away_before, home_after, away_after
def final_margins(events: pl.DataFrame) -> pl.DataFrame   # game_id, home_team, away_team, home_margin
def first_quarter_layout(possessions: pl.DataFrame, events: pl.DataFrame) -> dict[str, int | float]
```

- Pins: source `nba_data_pbpstats` and `nba_data_nbastats`, both in `data/raw/shufinskiy`. New source names keep them out of the frozen script's `source == "nba_data"` filter. URL pattern as the existing `shotdetail` pins.

| File | sha256 |
|---|---|
| `nbastats_2020.tar.xz` | 40a1126ecf66c4068c994d9a207040d0a62e40bd4634949f9b199b86bf5e79af |
| `nbastats_2021.tar.xz` | 549915410733f799f61ff54c18b69185138f61f462b9f82b8c17dd5777de3780 |
| `nbastats_2022.tar.xz` | 46fead1357db9d1e56ed8158c820fe8e65e12c444151448c4e225889296629d0 |
| `nbastats_2023.tar.xz` | ec0029c0d45a90b769d173010f60b73c6c8866acf1d4d914a72476373ce3a913 |
| `nbastats_2024.tar.xz` | 8f370da00ad0a6d4157921bd161d56ea32647a165d906516f2b36384a6a4989a |
| `pbpstats_2020.tar.xz` | a582a23f93f6fcd110b7dac4a42e297d81cfe3c42c2ab0bc67275978f420e130 |
| `pbpstats_2021.tar.xz` | e9969cd6b5c00e42ae93307a8aa577322be67f38a8bfd60143747ea509cc4e6c |
| `pbpstats_2022.tar.xz` | a4847be1f5adeda20453b14cfcd7e67aaffb85398b00bdacd15ae00b3f91d710 |
| `pbpstats_2023.tar.xz` | c4eff1692da05ec83094a056aa8d773fe7965f3d0aa7c01d1b3dd5f50a0e3fe8 |
| `pbpstats_2024.tar.xz` | 3e124793cc7fbc279627926e207b634fd593e5b56a69b8d0324f21460913c5c6 |

- [ ] **Step 1:** Write two small made-up fixtures in the source layout (invented players and scores; game IDs 22200901 and 22200902; one game tied after the fourth quarter and decided in period 5). Columns: `pbpstats` ENDTIME, EVENTS, FG2A, FG2M, FG3A, FG3M, GAMEDATE, GAMEID, NONSHOOTINGFOULSTHATRESULTEDINFTS, OFFENSIVEREBOUNDS, OPPONENT, PERIOD, SHOOTINGFOULSDRAWN, STARTSCOREDIFFERENTIAL, STARTTIME, STARTTYPE, TURNOVERS, DESCRIPTION, URL. `nbastats` GAME_ID, EVENTNUM, EVENTMSGTYPE, EVENTMSGACTIONTYPE, PERIOD, WCTIMESTRING, PCTIMESTRING, HOMEDESCRIPTION, NEUTRALDESCRIPTION, VISITORDESCRIPTION, SCORE, SCOREMARGIN, the person and player columns 1 to 3, VIDEO_AVAILABLE_FLAG.
- [ ] **Step 2:** Write the failing tests:

```python
def test_rows_of_one_possession_collapse_to_one(): ...          # 3 event rows, 1 possession, order kept
def test_start_margin_is_the_offenses_side(): ...               # "-6" -> -6, and "-6.0" -> -6
def test_shot_clock_violation_is_flagged(): ...                 # EVENTS holds "Turnover: Shot Clock"
def test_score_before_is_the_last_earlier_score(): ...          # carries over periods; 0-0 at the start
def test_score_is_visitor_then_home(): ...                      # "10 - 8" -> away 10, home 8
def test_team_rebound_and_team_turnover_get_their_team(): ...   # PLAYER1_ID is the team, no team column
def test_winner_comes_from_the_last_score_overtime_included(): ...
def test_unknown_defense_abbreviation_is_an_error(): ...        # ValueError names the game
def test_playoff_rows_are_dropped(): ...                        # game id 004...
def test_new_pins_do_not_enter_the_calibration_filter(): ...    # source == "nba_data" still gives 6 files
```

- [ ] **Step 3:** Run `uv run pytest tests/unit/test_possessions.py -q`. Expected: FAIL, no module.
- [ ] **Step 4:** Add the ten pins, add both sources to `SUBDIR` in `fetch_data.py`, and write `possessions.py`. Reuse `adapters._read_csv_bytes`. A key (game, period, defense, start, end) whose rows differ is one possession with its first record if start = end, with the number of records in a `records` column; a longer one raises `ValueError`.
- [ ] **Step 5:** `first_quarter_layout` filters both tables to period 1 before anything else and returns: `possessions`, `games`, `teams_unknown`, `clock_backward` (events whose clock rises in file order), `chain_breaks` (possessions whose start differs from the previous end), `margin_agreement` (share of start margins equal to a running score at that second), `score_steps_wrong` (makes after which the recorded score did not rise by the make's points for its own team, and only that).
- [ ] **Step 6:** Write the `data`-marked test over all five seasons, on that function only: `teams_unknown == 0`, `clock_backward == 0`, `margin_agreement >= 0.99`, `games` equal to 1,080 for 2020-21, 1,228 for 2023-24 (0022301177 and 0022301195 have no possessions in the source) and 1,230 for the rest. If a season fails, stop and report; do not loosen the test.
- [ ] **Step 7:** Run `uv run python experiments/multi_point/fetch_data.py`, then all checks: `uv run pytest -q`, `uv run ruff check`, `uv run ruff format --check`, `uv run mypy src`, `uv lock --check`.
- [ ] **Step 8:** Describe the new files in `DATA_SOURCES.md` (what they hold, the pin commit, 115 MB for five seasons, the two layout facts above). Commit: `Read possessions and play-by-play events from pinned files`.

---

### Task 2: Late-game samples, rates and the log-odds move

**Files:**
- Create: `src/hoopopt/simulation/__init__.py`, `src/hoopopt/simulation/rates.py`, `src/hoopopt/data/late_game.py`
- Modify: `.github/workflows/ci.yml` (core-only list)
- Test: `tests/unit/test_late_rates.py`, `tests/unit/test_late_game.py`

**Interfaces:**
- Consumes: Task 1's tables and the canonical shot table from `read_shots`.
- Produces, in `simulation/rates.py` (numpy only):

```python
@dataclass(frozen=True)
class Counted:            # one entry per trial
    value: NDArray[np.float64]; game: NDArray[np.int64]
@dataclass(frozen=True)
class LateThrees:         # one entry per three, inside 34 ft
    made: NDArray[np.bool_]; game: NDArray[np.int64]; shooter_id: NDArray[np.str_]
    distance_ft: NDArray[np.float64]; corner: NDArray[np.bool_]
@dataclass(frozen=True)
class ClosePossessions:
    start_s: NDArray[np.int64]; margin: NDArray[np.int64]; won: NDArray[np.bool_]
    game: NDArray[np.int64]; season: NDArray[np.str_]
@dataclass(frozen=True)
class LateSample:
    game_ids: NDArray[np.str_]                 # sorted; every `game` code indexes it
    trials: Mapping[str, Counted]              # p2, p2_end, s2, ft, r2, r3, r_ft (values 0 or 1)
    threes: Mapping[str, LateThrees]           # p3, p3_must, p3_end
    turnovers: Counted; seconds: Counted; foul_wait: Counted
    possessions: ClosePossessions
    dropped: Mapping[str, int]
@dataclass(frozen=True)
class LateRates:
    p2: float; p3: float; p3_must: float; p2_end: float; p3_end: float
    s2: float; ft: float; r2: float; r3: float; r_ft: float; h: float; k: int
def estimate_rates(sample: LateSample, weight: ArrayLike | None = None) -> LateRates   # weight: whole counts per game code
def log_odds_move(modeled: ArrayLike, made: ArrayLike, weight: ArrayLike | None = None) -> float
def moved_rate(rate: float, move: float) -> float
```

- Produces, in `data/late_game.py`: `late_sample(possessions, events, shots) -> LateSample` for training seasons, and `close_possessions(possessions, events) -> ClosePossessions`, which `late_sample` also uses. The test season goes through `close_possessions` only, so none of its shots is ever collected. `game` codes index the sorted game IDs of the events passed in, so the two games without possessions keep their shots, free throws and rebounds.

- [ ] **Step 1:** Write the failing tests. Build small tables in the test file with a helper, each with a hand-counted answer:

```python
def test_rate_groups_split_on_recorded_clock(): ...        # clocks 3, 4, 24, 25 at margin -3: p3_end, p3_must, p3_must, p3
def test_margin_nine_before_the_event_is_left_out(): ...   # and margin 8 is kept
def test_three_from_34_ft_is_left_out_everywhere(): ...    # p3 groups and r3
def test_shooting_foul_share_counts_fouls_and_attempts(): ...  # 1 foul giving "1 of 2" + 4 attempts -> 0.2; an and-one adds an attempt only
def test_technical_flagrant_and_clear_path_free_throws_do_not_count(): ...
def test_rebound_rules(): ...       # team rebound counts; none before the next shot is dropped; one at 0 s is dropped
def test_turnover_rate_leaves_out_shot_clock_violations(): ...   # 2 turnovers, 1 violation, 50 s -> 1 / 50
def test_foul_wait_uses_the_first_intentional_foul_by_a_trailing_defense(): ...
def test_possessions_sharing_a_second_count_a_foul_once(): ...
def test_possession_at_zero_seconds_is_left_out(): ...
def test_k_rounds_halves_up(): ...                         # waits 3, 4 -> 4; counts 0 and 2 drop and repeat games
def test_weighted_rates_equal_rates_of_repeated_games(): ...
def test_a_rate_with_no_trials_is_an_error(): ...          # ValueError names the rate
def test_log_odds_move_makes_expected_equal_actual(): ...  # abs(sum(expit(logit(p) + c)) - sum(made)) < 1e-9
def test_log_odds_move_rejects_all_makes_or_no_makes(): ...
def test_winner_is_the_offenses_result(): ...
```

- [ ] **Step 2:** Run them. Expected: FAIL, no module.
- [ ] **Step 3:** Implement, following Readings 1 to 11. Solve the move with `scipy.optimize.brentq` on log-odds in [-10, 10]. Every filter uses the score before the event. `dropped` counts unmatched shots, misses with no rebound, rebounds at 0 s, possession keys with two records, games without possessions, "1 of 2" free throws with no foul behind them, and makes whose recorded score step is wrong (not the make's points, to its own team).
- [ ] **Step 4:** Run the tests, then all checks, then the same on Python 3.11. Expected: pass.
- [ ] **Step 5:** Commit: `Measure late-game rates from possessions and events`.

---

### Task 3: The exact solver

**Files:**
- Create: `src/hoopopt/simulation/endgame.py`
- Test: `tests/unit/test_endgame.py`, `tests/property/test_endgame_properties.py`

**Interfaces:**
- Consumes: `LateRates`, `moved_rate`.
- Produces:

```python
MAX_SECONDS, SHOT_CLOCK, REBOUND_CLOCK, MARGIN_CAP = 120, 24, 14, 20
FoulRule = Literal["trailing", "any", "none"]
@dataclass(frozen=True)
class Moves:              # log-odds, one per three-point group
    p3: float; p3_must: float; p3_end: float
NO_MOVE = Moves(0.0, 0.0, 0.0)
@dataclass(frozen=True)
class Zone:               # a shot zone as the solver sees it
    points: int; look: float                   # chance per second that a look appears
    rate: float; rate_must: float; rate_end: float
    rebound: float; foul_share: float          # foul_share is s2 for a two, 0 elsewhere
def base_zones(rates: LateRates, *, a2: float, a3: float) -> tuple[Zone, Zone]
def deep_zone(points: int, base_rate: float, *, moves: Moves, look: float, rates: LateRates) -> Zone
@dataclass(frozen=True)
class Solution:
    rates: LateRates; zones: tuple[Zone, ...]; foul: FoulRule
    win: NDArray[np.float64]          # [seconds, shot clock, margin + offset], offense's win chance
    fouls: NDArray[np.bool_]          # same shape: the defense fouls here
    shot_value: NDArray[np.float64]   # [seconds, last second of the shot clock 0/1, zone, margin + offset]
    wait_value: NDArray[np.float64]   # same shape as win
    def win_chance(self, seconds: ArrayLike, margin: ArrayLike, shot_clock: ArrayLike = SHOT_CLOCK) -> NDArray[np.float64]
def solve(rates: LateRates, zones: Sequence[Zone], *, foul: FoulRule = "trailing") -> Solution
```

- [ ] **Step 1:** Write the failing tests. `MADE_UP = LateRates(p2=.50, p3=.345, p3_must=.27, p2_end=.36, p3_end=.23, s2=.14, ft=.78, r2=.27, r3=.25, r_ft=.12, h=.008, k=3)`, looks 0.06, and the four's base rate 0.29 moved by logit(group rate) − logit(0.3667):

```python
@pytest.mark.parametrize("points, rate, win", [(4, .24, .12), (5, .18, .18), (6, .12, .12)])
def test_hand_computed_last_shot(points, rate, win): ...   # 1 s, margin -4, h=0, foul="none": abs error < 1e-12
def test_made_up_rates_match_the_second_solver(): ...
    # 24 s, margin -4, in %, to 0.05: "trailing" A 4.4, B 9.0; "any" A 4.2, B 7.8
    # gains A to B at margins -1..-6, "trailing": 0.8, 5.6, 5.7, 4.6, 3.3, 2.0; "any": 0.9, 5.3, 4.2, 3.6, 2.0, 0.8
def test_the_same_look_worth_three_adds_six_tenths(): ...  # +0.6 at 24 s, margin -4
def test_small_case_by_brute_force(): ...                  # 5 s, recursion over plain Python dicts, all margins, < 1e-12
def test_foul_needs_more_than_k_seconds(): ...             # no True in fouls[:k + 1]; trailing rule: none at margin <= 0
def test_end_rates_apply_at_three_seconds_and_at_the_last_shot_clock_second(): ...
def test_margin_beyond_the_cap_is_decided(): ...
def test_shot_clock_turnover_gives_the_other_team_the_ball(): ...
```

Property tests (Hypothesis, rates drawn from valid ranges, at most 30 s): win chances lie in [0, 1]; with `foul="none"` and one three-point rate for all three groups, they never fall as the margin rises (with the groups' own rates they may, so the test must not claim it); a deep zone with `look = 0` and all rates 0 changes nothing (the "no line added" check); with `foul="none"`, adding a zone never lowers the offense's win chance in the last second.

- [ ] **Step 2:** Run them. Expected: FAIL, no module.
- [ ] **Step 3:** Implement by backward steps over seconds, vectorized over shot clock and margin. Each second: foul decision, turnover, looks, then best look or wait, in the amendment's order. Looks are independent, and the offense takes the best one that appears and beats waiting. Ties: defend, wait. A shot, a wait and a turnover take 1 s; free throws take none.
- [ ] **Step 4:** Print the time of one solve for A and D. Target: under 50 ms each (200 draws × 25 pairs must finish in minutes).
- [ ] **Step 5:** Run all checks on 3.12 and 3.11. Commit: `Solve the last two minutes exactly`.

---

### Task 4: The simulation check

**Files:**
- Create: `src/hoopopt/simulation/monte_carlo.py`
- Test: `tests/unit/test_monte_carlo.py`

**Interfaces:**
- Consumes: `Solution` (its `fouls`, `shot_value`, `wait_value` as the policy; its `rates` and `zones` as the chances). It must not read `win`.
- Produces:

```python
@dataclass(frozen=True)
class SimulatedGames:
    win_chance: float; standard_error: float; n_games: int
    first_possession: Mapping[str, float]   # shares by ending: "2", "3", "4", "5", "6", "foul", "turnover", "none"; "3 (deep)" for a deep look worth three
def simulate_games(solution: Solution, *, seconds: int, margin: int, n_games: int, seed: int) -> SimulatedGames
```

- [ ] **Step 1:** Write the failing tests:

```python
def test_simulation_agrees_with_the_solver(): ...   # A, B, D; trailing and any; (24, -4), (24, 2), (60, -6), (120, 0): within 0.5 points at 100,000 games
def test_simulation_catches_a_wrong_value(): ...    # solve with r3 = .25, simulate with r3 = .60: differs by more than 1 point at (60, -6)
def test_shares_sum_to_one(): ...
def test_same_seed_same_result(): ...
def test_tie_is_worth_half(): ...                   # margin 0, 1 s, all rates 0: exactly 0.5, standard error 0
```

- [ ] **Step 2:** Run them. Expected: FAIL, no module.
- [ ] **Step 3:** Implement as a vectorized forward simulation written from the amendment's numbered order. Do not copy equations from `endgame.py`; the check is worth something only if the dynamics are coded twice.
- [ ] **Step 4:** All checks on both Pythons. Commit: `Simulate games from the solver's policy`.

---

### Task 5: Tuning and the test against real games

**Files:**
- Create: `src/hoopopt/simulation/compare.py`
- Test: `tests/unit/test_compare.py`

**Interfaces:**
- Consumes: `LateRates`, `ClosePossessions`, `solve`, `base_zones`.
- Produces:

```python
LOOK_GRID = (0.02, 0.04, 0.06, 0.08, 0.12)
PREDICTION_FLOOR = 0.001
TIME_BINS_S = ((1, 24), (25, 60), (61, 120))
def possession_log_loss(predicted: ArrayLike, won: ArrayLike, weight: ArrayLike | None = None) -> float
@dataclass(frozen=True)
class Tuning:
    a2: float; a3: float; log_loss: Mapping[tuple[float, float], float]
def tune_looks(rates: LateRates, possessions: ClosePossessions, *, game_weight: ArrayLike | None = None, foul: FoulRule = "trailing") -> Tuning
@dataclass(frozen=True)
class CellTest:           # 51 cells ordered by time bin, then margin -8 to 8
    margin: NDArray[np.int64]; time_bin: NDArray[np.int64]; n: NDArray[np.int64]
    predicted: NDArray[np.float64]; actual: NDArray[np.float64]   # NaN where n == 0
    average_gap: float; trailing_bias: float; passed: bool        # probabilities
def cell_test(predicted: ArrayLike, possessions: ClosePossessions) -> CellTest
def cell_share_prediction(train: ClosePossessions, test: ClosePossessions) -> NDArray[np.float64]
```

- [ ] **Step 1:** Write the failing tests:

```python
def test_log_loss_survives_a_certain_upset(): ...       # predicted 0, won True -> -log(0.001)
def test_ties_go_to_the_smaller_a3_then_a2(): ...       # 1 s left, margin 8 and -8 only: every pair predicts the same -> (0.02, 0.02)
def test_tuning_finds_the_truth_from_exact_chances(): ...
    # every state twice, won and lost, each its own game, weighted by the solver's chance p and 1 - p at (0.06, 0.08):
    # the expected log loss is lowest at the truth, so the choice is (0.06, 0.08)
def test_bins_split_at_24_and_60(): ...                 # 24 -> bin 0, 25 -> 1, 60 -> 1, 61 -> 2
def test_gap_is_weighted_by_possessions(): ...          # cells of 10 and 30 with gaps .10 and .02 -> .04
def test_bias_is_the_signed_gap_for_deficits_one_to_six(): ...
def test_pass_rule_at_the_boundary(): ...               # .05 passes both parts; .0501 fails either
def test_margin_nine_or_zero_seconds_is_an_error(): ...
def test_empty_cell_has_no_gap(): ...
def test_training_share_prediction_needs_every_cell(): ...  # ValueError names an empty training cell
```

- [ ] **Step 2:** Run them. Expected: FAIL, no module.
- [ ] **Step 3:** Implement. `average_gap` is Σ n |gap| / Σ n; `trailing_bias` is Σ n gap / Σ n over margins -6 to -1, gap = predicted − actual.
- [ ] **Step 4:** All checks on both Pythons. Commit: `Tune the look rates and test win chances by cell`.

---

### Task 6: Two figures

**Files:**
- Modify: `src/hoopopt/reporting/plots.py`
- Test: `tests/unit/test_plots.py`

**Interfaces:**
- Consumes: `CellTest`.
- Produces:

```python
def solver_check_figure(test: CellTest) -> Figure
    # three panels, one per time bin: x margin -8 to 8; a line for the solver, dots with 95% binomial bars for games
def comeback_gain_figure(deficit: ArrayLike, gains: Mapping[int, CurveBand], *, also: Mapping[int, ArrayLike] | None = None) -> Figure
    # x deficit 1 to 12, y change in win chance in percentage points, one curve with its interval per seconds left; `also` draws the any-defense case dashed
```

- [ ] **Step 1:** Read the `dataviz` guidance in the module's existing figures and reuse `_style`, `_new_figure`, the palette and the label placement.
- [ ] **Step 2:** Write failing tests in the style of the file: axis labels carry units ("offense's lead at the start of the possession (points)", "win chance (%)", "change in win chance (percentage points)"); panel titles read "1 to 24 s left", "25 to 60 s left", "61 to 120 s left"; an empty cell draws no dot; a band may miss its curve, since a percentile interval need not hold the estimate, and low above high raises; no label overlaps another at 1x and 2x size; every series has a legend entry or a direct label.
- [ ] **Step 3:** Implement, render both with made-up numbers, and look at the images before committing.
- [ ] **Step 4:** All checks on both Pythons. Commit: `Draw the real-game check and the comeback gains`.

---

### Task 7: The script, on made-up files

**Files:**
- Create: `experiments/multi_point/part2_solver.py`, `configs/endgame/assumptions.yaml`, `tests/late_game_files.py` (writes made-up season files in the three source layouts)
- Test: `tests/integration/test_part2_solver.py`

**Interfaces:**
- Consumes: everything above, plus `load_fit_shots`, `point_estimates`, `plain`, `Checker`, `SEED` from `part2_calibration.py`, imported without changing it.
- Produces: `part2_solver_numbers.json` through `--update-numbers`, and two figures in `runs/part2/`: `solver-check.webp`, `comeback-gain.webp`.

`assumptions.yaml` holds the values with no data behind them, each tagged `assumption: true` with a note: deep looks at a3 (low 0.5, high 2), end-of-game rates in the last shot-clock second, a tie worth 0.5, the what-if rates' exponents 1, 2 and 4. The script reads them and fails on an unknown or missing key.

**Order of the run** (a later step never starts if an earlier one fails):

1. Amendment 2's commit 7fe42ac6f1d085e6e7888788a11d8b73b47631ca and part 2's rule commits are on origin/main; checksums match.
2. `first_quarter_layout` passes for all five seasons.
3. Checks on made-up rates: the hand-computed last shot, and no change when no line is added.
4. Calibration point estimates, compared with `part2_numbers.json` (median rate at 33 ft 0.2903 and the what-if rates). Any difference exits.
5. Training sample, rates, moves, tuning. The 2024-25 possessions are read only in step 7.
6. The exact solver within 0.5 points of 100,000 simulated games from (24 s, margin -4) under A and B.
7. The test on 2024-25, then the rows the amendment reports next to it: each training season, the any-defense solver, the training win share as the prediction, and predicted and actual win shares for deficits 3 to 6 at 1 to 24 s.
8. Results and intervals.

**Numbers file sections:** `settings`; `sample` (counts per rate, dropped rows, possessions per season); `rates`; `moves`; `tuning` (25 log losses, the choice); `checks`; `real_game_test`; `main_result` (A, B and the change in `_pct_points`, with its interval; any defense; worth three; no move; deep looks at half and twice a3; lowest and highest of the 25 pairs for both foul rules); `table` (A, B, C, D by deficit 1 to 12 at 24, 60 and 120 s, C and D at three accuracy levels, intervals for A to B); `possession_endings` (A to D at the main state).

- [ ] **Step 1:** Write `tests/late_game_files.py`: seeded games whose possessions, shots, fouls, rebounds and free throws follow known rates, written as `pbpstats`, `nbastats` and `shotdetail` CSVs inside `.tar.xz`, with every free-throw, foul and rebound case of Readings 2 to 6 present.
- [ ] **Step 2:** Write the failing tests:

```python
def test_rates_come_back_from_the_files(): ...          # each within 4 standard errors of the truth, k exact
def test_counts_match_a_second_count(): ...             # the test recounts each sample from the raw rows without package code
def test_2024_25_never_reaches_a_rate_or_the_tuning(): ...   # replace its makes and winners: rates, moves, tuning, main_result unchanged
def test_real_game_test_uses_only_2024_25(): ...
def test_interval_draws_regenerate_the_calibrations_weights(): ...   # draw 0 refit equals the calibration's draw 0
def test_a_failed_check_stops_before_any_result(): ...  # break the simulation check: SystemExit, no output with a win chance
def test_unpublished_rules_stop_the_run(): ...
def test_numbers_file_round_trip(): ...                 # write, then check; one changed value exits
def test_results_print_only_after_they_are_saved_or_checked(): ...
def test_assumptions_file_rejects_unknown_keys(): ...
```

- [ ] **Step 3:** Implement the script in the style of `part2_calibration.py`, with `--raw-dir`, `--out-dir`, `--n-draws` (default 200) and `--update-numbers`. Printing order: progress lines carry no results.
- [ ] **Step 4:** Run the whole script on made-up files and read every printed number against the truth.
- [ ] **Step 5:** All checks on both Pythons. `part1_figures.py` and `recon_check.py` pass. Commit: `Add the late-game solver script`.

A reviewer then recomputes the script's numbers on made-up files with separate code, before Task 8.

---

### Task 8: The real run

**Files:**
- Create: `experiments/multi_point/part2_solver_numbers.json`, `experiments/multi_point/results/part2-solver.md`
- Modify: `README.md`, `tests/integration/test_part2_solver.py` (the `data`-marked test that reruns and compares)

- [ ] **Step 1:** The controller confirms that Amendment 2 is on public main and that the script's commit is on a public branch with CI green. Record both times in the ledger.
- [ ] **Step 2:** Run `uv run python experiments/multi_point/part2_solver.py --update-numbers` once. Commit and push `part2_solver_numbers.json` at once, before the rerun and before any writing, so that the first result is on record. Then run it again without the flag. Expected: the second run matches every value. Any later code change that moves a number is listed as a deviation, with the old number.
- [ ] **Step 3:** If a check in steps 1 to 6 of the run fails, stop and report. Do not change a rule, a rate definition or a threshold.
- [ ] **Step 4:** Write `part2-solver.md`: the main result with its interval and the any-defense result in the same paragraph; whether the real-game test passed and what a pass can show; the rates and what each is based on; the one-more-look share; the range over 25 pairs; limits; deviations (none, or each one). Every number comes from the JSON. If the test failed, report only differences between rule sets.
- [ ] **Step 5:** Add a short README section and the rerun command. Look at both figures.
- [ ] **Step 6:** All checks, including `-m data`. Commit: `Run the late-game solver on five seasons`.
- [ ] **Step 7:** Report the real-game check and the main comparison to the project owner before any post is written.
