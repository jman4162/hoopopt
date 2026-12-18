# HoopOpt — Open-source basketball rules optimization framework

**Specification:** 0.1 (proposed)  
**Date:** 2026-12-17  
**Status:** Design only; not an implemented, validated, or published package.  
**Working name:** `hoopopt` (verify PyPI, repository-name, and trademark availability before release).  
**Recommended license:** Apache-2.0 for original code; independent, documented rights for data and other assets.

## 1. Executive recommendation

Build a small, composable Python research library that estimates basketball shot probabilities, evaluates counterfactual scoring rules, simulates possession-level game states, and searches for rule sets that improve explicitly defined competitive outcomes. The flagship study is the probability-calibrated four-, five-, and six-point shot. The architecture should support additional rules without making the MVP a comprehensive basketball simulator.

**Key product decision:** start with a reproducible NBA-focused shot study and an analytically tractable endgame engine. Add a full-game simulator only after the existing-rules model is validated; add NCAA men's and women's calibrations separately. Never present historical shot-rescoring as a causal estimate of what would happen under a changed rule.

The project should be open source, noncommercial by default, and suitable for an independently published research article. No commercial or affiliation claims. No league logos or proprietary user interfaces. An eventual interactive web viewer is separate from the library and should consume frozen experiment artifacts or call the same deterministic engine.

### Research questions

1. At what distances and angles would extra-point shots have approximately 70–100% of the expected efficiency of conventional shots under specified conditions?
2. How do four-, five-, and six-point choices change rational strategies in the final possessions?
3. What combination of line placement, player ability, opportunity availability, defense and training adaptation makes deep shots valuable without dominating the offense?
4. Can candidate rules increase meaningful late-game competitive opportunities without materially eroding the relationship between team strength and win probability?
5. How sensitive are recommendations to selection bias, sparse long-range observations, foul rules, defensive responses and uncertainty about adaptation?
6. Can conclusions transfer between the NBA, men's college and women's college basketball, or must rules differ?

### Non-goals

- Predicting individual real games, betting advice, live sportsbook integrations or guaranteed comeback outcomes.
- Replacing professional tracking systems, building a movement-physics engine or predicting individual skill adaptation from observational data alone.
- Scraping every basketball source, redistributing unlicensed data, or bundling proprietary tracking/roster assets.
- Claiming a Nash equilibrium or causal effect without an identified model, adequate assumptions and validation.
- A full lineup, injuries, substitutions, scouting, reinforcement-learning or real-time web application in v0.1.

## 2. Package architecture and dependency direction

```text
hoopopt/
├── pyproject.toml
├── README.md
├── LICENSE
├── CITATION.cff
├── DATA_SOURCES.md
├── CONTRIBUTING.md
├── docs/
│   ├── methodology.md
│   ├── assumptions.md
│   ├── validation.md
│   └── rules.md
├── src/hoopopt/
│   ├── __init__.py
│   ├── types.py
│   ├── geometry.py           # court coordinates, boundaries, arcs
│   ├── rules.py              # immutable league and scoring configurations
│   ├── data/
│   │   ├── schema.py
│   │   ├── adapters.py
│   │   ├── normalize.py
│   │   ├── possessions.py
│   │   └── provenance.py
│   ├── shots/
│   │   ├── baseline.py       # binned empirical and smoothed estimators
│   │   ├── models.py         # probability model protocol
│   │   ├── calibration.py
│   │   ├── contours.py
│   │   └── uncertainty.py
│   ├── rulesets/
│   │   ├── nba.py
│   │   └── ncaa.py          # versioned geometry; calibration later
│   ├── policies/
│   │   ├── base.py
│   │   ├── reference.py
│   │   └── win_probability.py
│   ├── simulation/
│   │   ├── state.py
│   │   ├── transitions.py
│   │   ├── endgame.py       # finite-state solver
│   │   ├── monte_carlo.py
│   │   └── metrics.py
│   ├── optimization/
│   │   ├── design.py
│   │   ├── search.py
│   │   └── pareto.py
│   ├── reporting/
│   │   ├── manifests.py
│   │   └── plots.py
│   └── cli.py
├── configs/
│   ├── nba_control.yaml
│   ├── nba_four_point.yaml
│   └── nba_multi_point.yaml
├── experiments/
│   └── multi_point/
│       ├── preregistration.md
│       ├── fit_shots.py
│       ├── run_sweep.py
│       └── results_template.md
├── examples/
│   ├── synthetic_endgame.py
│   └── shot_contours.ipynb
└── tests/
    ├── unit/
    ├── property/
    ├── integration/
    ├── fixtures/
    └── regression/
```

Architecture: data adapters → normalized observations → fitted shot/opportunity/transition models → policy + rules + transition kernel → solver/simulator → metrics → comparison/optimization. Domain types and rules have no dependency on data providers, plotting or network. Separate deterministic model interfaces from random sampling. Avoid large speculative modules until a genuine need arises.

## 3. Geometry and rules

Use one basket-relative coordinate convention internally: x in feet lateral to the attacking basket center, y in feet toward the attacking team's midcourt. Origin is center of attacking rim projected vertically onto court. Map each source explicitly, including possessions attacking opposite ends. Reject or flag unknown coordinates instead of guessing. Preserve source coordinates and units for verification. Use signed coordinates until an explicitly symmetric transform is requested. A full court has frontcourt/backcourt and sideline/endline validity checks. Distance d = sqrt(x² + y²); angle is computed with a documented convention.

Rules must be a versioned immutable configuration, not hard-coded branches. Include court dimensions, basket offset, three-point arc and corner segments, period/shot-clock lengths, overtime, scoring zones, activation windows, boundary convention and foul handling. An eligible shot on an added arc is assigned the lower point value if a foot touches the line, analogous to the conventional boundary convention; the exact experimental official rule and shot-foot approximation must be explicit. Coordinates from historical shot charts approximate release position, not foot placement: flag a tolerance band +/- 6–12 inches around each candidate boundary, report sensitivity, and avoid false precision.

New arcs are clipped to actual court boundaries; no artificially shortened corners for 4+ unless chosen deliberately. A long backcourt attempt toward its attacking basket can qualify under a radial rule; half-court variants use midcourt as the explicit threshold. A frontcourt-only option is a separate ruleset, not silently implied by an arc. Reject overlapping/inconsistent definitions, illegal zones, non-increasing point values and radii. The scorer returns a unique highest *eligible* value. Zone precedence and handling of unavailable coordinates are tested. Do not change conventional three-point geometry accidentally when adding outer arcs.

Illustrative configuration (not fitted):

```yaml
id: nba_multi_point_v0
base_rules: nba_2025_26
zones:
  - {kind: radial, points: 4, radius_ft: 32.0}
  - {kind: radial, points: 5, radius_ft: 36.0}
  # Optional research scenario:
  - {kind: radial, points: 6, radius_ft: 40.0}
activation: always
eligibility: full_court
touch_line: lower_value
foul_policy: equal_value_free_throws_experimental
```

Fouls are essential for credible late-game results. The initial extended-scoring rule should test one free throw per missed shot point and one additional FT on a made, fouled attempt, then compare alternative penalty regimes. Four to six free throws create game-duration and strategic distortions; capping them may reward intentional fouling. Do not silently reuse baseline foul probabilities or penalties after changing shot valuation. Model foul strategy as sensitivity, clearly mark simplified endgame runs without fouls, and avoid recommending a real rule until foul mechanics have been studied. For each league, source and version baseline foul/bonus rules.

## 4. Data pipeline and provenance

### Sources (candidates, not bundled)

- NBA official court/rules and shooting statistics: https://official.nba.com/rule-no-1-court-dimensions-equipment/ and https://www.nba.com/stats/teams/shooting
- NCAA court diagram and rules: https://ncaaorg.s3.amazonaws.com/championships/sports/basketball/rules/common/PRXBB_CourtDiagram.pdf
- NBA historical shot location: https://github.com/DomSamangy/NBA_Shots_04_25
- NBA historical play-by-play and shots: https://github.com/shufinskiy/nba_data
- SportsDataverse and hoopR: https://github.com/sportsdataverse/hoopR and https://github.com/sportsdataverse/sportsdataverse-data
- Source use policy: https://github.com/sportsdataverse/sportsdataverse-data/blob/main/DATA-USE.md

Do not make all of these dependencies. First support user-provided Parquet/CSV and one verified reproducible NBA provider adapter. Prefer pinned snapshots and local imports to repeated live API access. Audit coverage, access requirements and provider-specific use terms before acquisition, publication or redistribution. A dataset maintainer's license does not automatically grant all upstream permissions; code license and data rights must be tracked separately. Ship owned synthetic fixtures and small permissibly reusable test inputs only. Publish code, source URLs, schema, checksums and permission-appropriate aggregates, not raw files by default.

### Canonical ShotEvent schema

| Field | Type / semantics |
|---|---|
| league, season_id, game_id, event_id | Stable composite identity; source namespace included |
| period | Integer; overtime explicitly represented |
| game_clock_ms, shot_clock_ms | Remaining time, nullable if not provided; no fabricated values |
| shooter_id, offense_team_id, defense_team_id | Namespace-qualified IDs |
| x_ft, y_ft | Normalized coordinates, nullable with quality flag |
| original_x, original_y, source_units | Auditable raw geometry |
| distance_ft, angle_rad | Derived, not independently trusted |
| made | Boolean for recorded attempts; exclude non-attempts |
| official_points | Recorded shot value, independent of simulated rule value |
| score_diff_before | Offense minus defense, derived from ordered events |
| shot_type | Catch-and-shoot, pull-up, layup, unknown, etc. when available |
| nearest_defender_ft | Optional tracking, truly missing when unavailable |
| context_flags | Heave, clock-pressure, garbage-time, coordinate uncertainty, shot-type unknown |
| data_source, source_version, coordinate_quality | Reproducibility and capability metadata |

Companion possession records: possession_id, team, start/end time and margin, period, event IDs, shot attempts, turnover, rebound and foul/FT events, elapsed time and resulting points. Offensive rebounds can extend a possession; distinguish event from possession and keep initial/continuation clock state explicit. Validate event ordering, duplicates, unusual corrections, possession count, score reconciliation, coordinate map and league rules. Report excluded events and field missingness by season and shot distance.

The NBA official end-of-quarter heave recording change (2025–26) means provider attempt attribution may shift. Use game/team event records where available and audit player-level exclusions across seasons. Source: https://www.nba.com/news/nbas-heave-rule-will-allow-deep-end-of-quarter-shots-without-hurting-shooting-percentages.

### Research strata

Retain heaves rather than discarding them categorically. Fit or report separately: ordinary run of play, late shot-clock, period-end desperation, and open/contested when measured. Define cutoffs before analysis and run sensitivity to alternative definitions. Distinguish league average over attempted shots from standardized player-population/shot-opportunity estimates. At extreme distances, shot selection and player specialization are strong confounders.

## 5. Statistical shot model and line design

### Tier 0: transparent baseline (MVP)

Compute attempts, makes, empirical make rates and binomial uncertainty in distance bins and angular sectors. Use e.g. contiguous 1-foot bins with pre-specified minimum support, explicitly show low support, merge bins or decline to estimate beyond training support. Use beta-binomial smoothing/partial pooling or another documented regularizer; if a prior is estimated from the data, label empirical Bayes and account for uncertainty. Cluster-bootstrap by game (and season or player in sensitivity runs) because attempts are not all independent. Compare shot frequency, make probability and current expected points as different quantities.

### Tier 1: interpretable conditional model

Balanced smooth logistic regression / generalized additive model, with a distance spline, angle, shot context, late-clock effects, and player/team effects where supported. Standardize contexts or evaluate at realistic shot opportunities. Include player random intercepts and distance slopes when feasible; use shrinkage, particularly for rare deep attempts. Where defender-distance is unavailable, use clearly labeled proxy-based scenarios, not invented tracking values. Constrain only a standardized deep-range curve if justified; observational raw accuracy can be nonmonotonic. Don't extrapolate robustly from a handful of observations.

### Tier 2: probabilistic research model (after MVP)

Hierarchical Bayesian logistic model with shooter-level/cross-league hierarchical effects, splines and interactions, posterior probabilities and uncertainty in line position. Fit separately by league unless transfer is supported. Optional PyMC/ArviZ extra; posterior predictive checks, convergence diagnostics, sparse-data warnings and model cards. Compare against Tier 0 and 1 on held-out seasons before claiming improved estimates. The shot model is P(make | observed attempt and context), not the probability that a player can create that attempt.

### Line placement hypotheses

Let k be shot value, p_k(r; C) the estimated accuracy near the line radius r for a specified player population and context mixture C, and e_ref a conventional scoring benchmark. Target
`k * p_k(r; C) = alpha_k * e_ref`, with alpha below or at 1. Define p_k using a narrow neighborhood just outside an arc (e.g. 1 ft), not an average of all distances beyond it. Solve on supported intervals using grid interpolation / robust root finding; return all supported crossings if nonmonotonic, or "no supported solution". Sample model uncertainty to produce a distribution for candidate r (not just standard errors in p). A simple circular arc is preferred for officiating; optional isolines visualize probability variation with angle but are not an MVP rule recommendation.

Illustrative reference: 36% three-point success -> 1.08 expected points per attempt.

| k | Break-even accuracy | Example discounted accuracy | Example expected points | Initial radius |
|---|---:|---:|---:|---:|
| 4 | 27.0% | 24% | 0.96 | 32 ft |
| 5 | 21.6% | 18% | 0.90 | 36 ft |
| 6 | 18.0% | 12% | 0.72 | 40 ft |

These are design hypotheses from earlier discussion, not fitted NBA figures. Search multiple alpha values (0.70, 0.80, 0.90, 1.00) and absolute candidate distances; do not force parity per shooter. Publish team-weighted, attempt-weighted and standardized skill-percentile results separately, including top 10% shooter efficiency. An elite shooter may rationally exceed the baseline reference. The design goal is not to erase skill differences, but to avoid a dominant strategy for most teams.

## 6. Counterfactual methodology: three distinct evidence levels

**A. Static rescoring.** Replay actual recorded shot locations and change only the number of points. This is a descriptive accounting exercise with the historical shot trajectory fixed. Do not call the resulting score changes causal win probability or predict real strategy; incentives, clock decisions and defense would have changed.

**B. Policy-based endgame.** Assign feasible shot opportunities, probabilities, time costs, non-shot outcomes and transition rules conditional on game state. Solve the objective of winning under these *assumed* processes. Validate control before comparing candidates. Report conditional probabilities, not observed effects.

**C. Adaptation scenarios.** Let offensive usage and accuracy, opportunity generation, spacing, fouls and opponent responses shift as rules change. Use baseline, pessimistic and optimistic scenario families; quantify uncertainty. PBA's 27-foot arc and BIG3's 30-foot circles are external evidence of real adaptation, not interchangeable NBA data. Their league, player selection and geometry differ. Actual experimental games are required for causal evidence.

Opportunity sets must constrain which shot is achievable and at what cost/time. Do not allow a solver to summon an open elite shooter at any location. MVP can use a probability mixture of offered opportunities and a separate turnover/time model; later fit opportunity frequency from tracking or possessions. Sensitivity families should distinguish improved make probabilities from improved shot availability. For extrapolation, use log-odds shifts and/or bounded probability multipliers, not unconstrained additive values. Model defense adjustments and interior opportunity tradeoffs; do not assume spacing only helps offense.

## 7. Simulation and policy engine

### State, actions, transitions

Use a fixed team A/B viewpoint to avoid possession/sign errors:
`GameState(period, remaining_ms, margin_a, possession, shot_clock_ms, bonus_state, overtime_count, opportunity_id, ...)`.
Margin A = score A minus score B, regardless of possession. Optional team-strength parameters and player classes can be attached to scenario context, not required in every state. MVP uses a configurable late-game interval, discretized 1- or 2-second clock, bounded margin and an explicit absorbing terminal state. Report discretization/truncation effects. Model only features supported by fixtures or estimated transitions. Do not imply timeout/advancement/substitutions are implemented if omitted.

Actions: choose available shot (zone + shooter class and context), wait/search (with clock/turnover risk), defend normally/extend pressure, and in later stages intentionally foul or manage timeouts. Reference policies mimic empirical baseline choices and time use; an optimal offense and opponent-response model compare win objective, not just maximizing expected points. Offensive rebound continues same possession with reset shot clock consistent with active rules. Score update, elapsed time, turnover, fouls/free throws and next possession are a joint outcome rather than independent means.

### Endgame solver

For finite states, enumerate transitions with valid probabilities and nonnegative times. State time must decrease or a bounded event index must progress; no infinite zero-time events. Terminal value uses A's winning indicator on a lead/loss and the configured overtime resolver on a tie (e.g. 0.5 for equal teams, explicitly a simplifying assumption, or simulate OT). For fixed opponent policy use a Markov decision process. If both sides have strategic actions, alternating offense/defense decisions can be modeled via max/min backups; when actions are simultaneous and unobserved, use a matrix-game solution rather than incorrectly assuming perfect information. State exactly what each side knows and when.

```text
V(s) = max_{a in feasible_actions(s)} sum_o P(o | s,a) V(next(s,a,o))
```

Use min on opponent-controlled nodes when optimizing worst-case against team A; compare this bound with empirical opponent policy. If interactions are approximations, don't call the resulting solution an equilibrium. Report Bellman residual and state coverage. In the simplest terminal-shot example, trailing by 4 with p4=24%, p5=18%, p6=12% and 50% OT chance gives 12%, 18%, 12% win probability respectively. Optimal choice is the five-pointer, conditional on all three being available and no foul/rebound/following possession.

### Monte Carlo engine

Independent seeded streams; vectorize batches of possessions/games where easy. Use NumPy Generator/SeedSequence and deterministic ordering; save RNG seed and algorithm/version. Compare rules using paired initial states and common random numbers for analogous stochastic events; preserve valid marginal distributions and acknowledge trajectories diverge. Use paired effect estimates/intervals rather than unpaired differences when appropriate. Report Monte Carlo error separately from statistical/structural uncertainty. Validate against the exact endgame solver in small states.

Later add full-game possession durations, team-strength heterogeneity, offense/defense ratings, period/shot clock, fouls, transition opportunities and state-dependent policies; check historical score distribution before optimizing. Include score inflation and normalize comparisons by expected points per possession or a declared relative margin definition. Keep a fixed conventional game duration for comparisons unless duration is itself an explicit rule variable.

## 8. Rule search and objective

RuleDesign contains scoring radii and values, arc vs midcourt, activation windows, penalty policy, and baseline league. Search first with a deterministic grid, not RL. Candidate radii: r4=27–35 ft, r5=32–40 ft, r6=38–41 ft (0.5–1 ft increments initially); enforce increasing radii with minimum separation, plausible court geometry, and minimum empirical support. Allow no extra zone. Use 27 ft / 30 ft external precedent scenarios, plus 32/36/40 ft and 4PT + backcourt 5PT. Include both late-only and all-game rulesets without biased privileges for trailing teams. Use feasibility filtering before simulation. Apply finer local search only after robust coarse results. Optional later Bayesian optimization if evaluating designs is expensive.

Metrics (compare against control with matched team-strength distributions and initial conditions):

- P(win | trailing by m points with t seconds, possession and strength known), 2D heat maps with intervals.
- Fraction of games remaining competitively uncertain at 120/60/30/10 seconds (e.g. either side still >= 10% modeled win probability; report threshold sensitivity).
- Final margin and lead-change distributions; blowout share using both fixed and relative margin thresholds.
- Team-strength fidelity: stronger-team win rate, rank correlation across simulated seasons, upset probability by skill differential.
- Shot usage by value/location and player type, efficiency, shot mix diversity (entropy and interpretable shot shares).
- Fouls, free throws, dead-ball time, game length; spacing/interior-shot impacts only when modeled.
- Expected points per possession and pace, score inflation, referee line clarity / geometry complexity.
- Robustness under adaptation and model uncertainty. Report candidate failure rates across scenario draws.

Do not optimize comeback probability alone. Declare primary metric and guardrails before evaluating held-out data; use uncertainty-aware Pareto frontier among competitive closeness, skill fidelity, excessive long-range usage and game duration. Illustrative, not normative thresholds: at most 5% relative loss in stronger-team win rate, less than 15% of attempts from 4+ points in normal play, and no more than 5% increase in median game duration. Stakeholder preferences should set actual thresholds; sweep them and publish sensitivity. Full-game metrics cannot be calculated from an endgame-only model; disable or mark unsupported. Avoid overfitting by tuning on development scenarios and holding out posterior draw sets and model scenarios; report multiple-comparison effects and instability of "winner".

## 9. Notional public API (design, not executable yet)

```python
from hoopopt import RuleSet, RadialZone, GameState
from hoopopt.data import load_shots, load_possessions
from hoopopt.shots import BinnedShotModel, calibrate_arc
from hoopopt.simulation import EndgameSolver, EndgameConfig
from hoopopt.optimization import compare_rules

shots = load_shots("data/normalized/nba-shots.parquet")
possessions = load_possessions("data/normalized/nba-possessions.parquet")
model = BinnedShotModel.fit(shots, train_seasons=["2021-22", "2022-23", "2023-24"])
calibration = calibrate_arc(
    model, points=4, reference_pps=1.08, efficiency_ratio=0.90,
    search_ft=(27, 35), context="normal_play",
)
control = RuleSet.nba(season="2025-26")
experimental = control.with_zones(
    RadialZone(points=4, radius_ft=32),
    RadialZone(points=5, radius_ft=36),
)
state = GameState(
    period=4, remaining_ms=15_000, margin_a=-4,
    possession="A", shot_clock_ms=15_000,
)
solver = EndgameSolver.fit_reference(
    possessions, model, config=EndgameConfig(step_ms=1000)
)
comparison = compare_rules(
    solver, state=state, rulesets=[control, experimental],
    scenarios=["reference", "adaptation_low", "adaptation_high"],
)
# Object contract: per-design estimates, uncertainty and diagnostics,
# opportunity and policy assumptions, support flags, manifest.
```

This uses only training seasons as an example; freeze a held-out more recent complete season and check split applicability. API should accept explicitly provided generative transition models as well as fitted models. Do not use the shot-only model to invent possession transitions. `fit_reference` checks provider capability and fails if required columns/samples are absent. Calibration results distinguish unsupported radii. Seed Monte Carlo separately; the exact solver should be deterministic given inputs.

Proposed CLI:

```bash
hoopopt data validate --shots shots.parquet --possessions possessions.parquet
hoopopt shots fit --config configs/nba_fit.yaml --output runs/shot-fit/
hoopopt shots calibrate --model runs/shot-fit/ --points 4 --target-ratio 0.9
hoopopt endgame solve --config configs/nba_four_point.yaml --margin-a -4 --seconds 15
hoopopt experiment sweep --config experiments/multi_point/design.yaml --seed 42
hoopopt report runs/multi_point/ --format html
```

CLI and Python API must share the same core functions; no duplicated engine in notebooks or web frontend. Output a manifest JSON (schema version, rule/config hash, package version, git revision if present, dataset checksums, split, seed, model/options, limitations), Parquet/CSV of results, and SVG/PNG charts; no raw licensed data in outputs unless authorized. Export optional compact JSON for future browser visualization. Use safe config parsing and schema validation. No network calls on import or default examples.

## 10. Validation and testing gates

1. **Geometry and rules:** known locations, corner and arc intersections, each arc exactly on/inside/outside, full-court directions/reflection, impossible locations, activation window boundaries; unchanged conventional 2/3 line. Document coordinate tolerance and compare locations with recorded official points. Validate unique score value and legal region.
2. **Data reconciliation:** strict IDs/units, chronology and score identity, report unmatched possessions and observed vs reconstructed scores. Use audited sample games; fail on unexplained inconsistencies that affect the study.
3. **Probability:** p in [0,1], finite uncertainty, correct made-rate in known synthetic samples, no overconfident sparse-bin estimates, no leakage across games/seasons. Hold out latest complete season or chronological fold, use player-stratified evaluation for generalization. Compare log loss, Brier score, reliability diagrams and bin-level calibration versus empirical/Beta baseline with uncertainty; don't rely on ROC AUC alone. Report depth-specific calibration, support and missingness. Pre-register threshold tolerances before results.
4. **Simulation:** transition probabilities sum to 1, no illegal score/time changes, no negative clock, sign/possession invariants, foul/FT handling, rebounds, ties/OT, terminal states, bounded runtime. Exact one-shot and two-shot hand-computed fixtures; crosscheck exact DP against Monte Carlo confidence intervals using fixed seeds. Monotonic win probability with lead under identical reference opportunity/transition processes, not universally after endogenous policy changes.
5. **Control fit:** compare baseline scoring/possession time, free throws, shot shares, late-game decisions and margin/time win calibration with held-out real games. For full-game mode test held-out game score, margin and upset distributions; do not publish rule superiority absent baseline fit. Compare against simple empirical/reference policies; report failures and uncertainty in rare extreme states.
6. **Counterfactual sanity:** with no feasible extra points, identical control outputs under paired seeds; with all rules equal, zero paired difference; measure sensitivity to opportunity availability, defensive response, probability shifts, foul parameters, OT resolver and discretization. Static rescoring cannot claim causality.
7. **Optimization:** feasible output always, known synthetic Pareto-frontier and dominance cases, order-independent deterministic results, test candidate selection on unseen scenarios. No "optimal" claims outside evaluated assumptions.
8. **Engineering:** pytest + Hypothesis; ruff, static typing, basic coverage for decision logic (target >=90% for rules/terminal solver), Linux/macOS CI, deterministic synthetic offline examples, sdist/wheel install smoke tests. Separate expensive integration/model runs from routine CI. Publish reproducible runtime/memory benchmarks on stated hardware; no artificial performance claims.

Acceptance criteria for v0.1: a clean local install; synthetic dataset demo offline; normalized shot-data adapter; standard court + added radial arcs; transparent binned probability estimates and uncertainty/support map; exact last-possession/short-endgame solver under documented assumptions; Monte Carlo cross-check; reference versus >=2 experimental rules; downloadable manifest/config and result plots; README and model limitations. Full-game and causal conclusions not required.

## 11. Technology stack and deployment

- Python 3.11+ proposed, src layout, pyproject + Hatchling or equivalent, pinned dev environment with uv, versioned config.
- Core: NumPy, SciPy; dataclasses and typing.Protocol; optional Pydantic for strict public config validation.
- Data extra: Polars, PyArrow; DuckDB for large offline analytics if beneficial. Avoid both pandas and Polars as mandatory dependencies; interop at boundaries.
- Modeling extra: scikit-learn or statsmodels for interpretable baseline; later PyMC/ArviZ (optional).
- Plotting extra: matplotlib, optionally Plotly for notebooks; CLI: argparse or Typer optional. Build deterministic headless examples.
- Testing: pytest, Hypothesis, ruff, mypy or pyright; GitHub Actions. Documentation: MkDocs with runnable examples.
- Performance: begin vectorized NumPy and table-backed DP; profile before introducing Numba/JAX/Rust or parallel solvers. Heavy probabilistic modeling and data fetch are optional extras, no GPU required.
- Publish source and wheels to GitHub/PyPI only after name/rights/quality checks. Version code, rule specifications and data/model artifacts separately. Repository should include LICENSE, CITATION.cff, reproducibility instructions, source attribution, privacy/data-use docs and model cards. Attach paper artifacts to tagged release/DOI archive if appropriate.

Apache-2.0 is recommended for explicit patent grant and broad ecosystem reuse; MIT is a similarly credible simpler license. Choose before accepting outside contributions; confirm third-party compatibility. Avoid bundling real logo art or data unless permissions are confirmed. This is technical planning, not a legal rights determination.

## 12. Roadmap (estimated for a solo project, subject to data quality)

| Stage | Scope | Exit gate |
|---|---|---|
| 0: research design (1–2 focused sessions) | Data audit, source permissions, geometry conventions, pre-register hypotheses, synthetic fixtures | Data fields and intended claims match |
| 1: shot economy (1–2 weeks part-time) | Normalization, binned rates, shot chart, static rescoring, target-distance scan | Reproducible plots and support diagnostics |
| 2: endgame (1–2 weeks part-time) | Finite-state solver, basic opportunities/time, control and 4/5/6 zones, MC verification | Hand-derived DP tests and calibrated limitations |
| 3: first release (about 1 week) | CLI/API docs, sample runs, tests, report, tagged release | v0.1 acceptance gates pass; publish research cautiously |
| 4: realistic possession model | Fouls/clock/rebounds, baseline play-by-play calibration, scenario sensitivity | Validate control; measured behavior vs assumptions |
| 5: inverse rule design | Full-game simulation, constrained Pareto search, league-specific models | Robust results on held-out scenarios |
| 6: research dissemination | Public interactive tool, notebook, paper, reproducibility archive | Evidence and limitations visible alongside claims |

First week backlog: (1) geometry/test cases; (2) synthetic data generator; (3) source metadata audit and sample import; (4) shot reliability plot; (5) equal-vs-discounted value design; (6) exact one-shot and two-shot endgame cases; (7) baseline README demo. No web UI or large-scale hierarchical model before these work.

## 13. First research release and deliverables

Working title: **Engineering a Better Basketball Game: Designing Scoring Zones with Probability and Game Theory.**

Deliver:
- Reproducible GitHub package and short README quickstart.
- A versioned notebook and CLI experiment configuration with synthetic examples.
- Shot-volume and accuracy maps, uncertainty bands, shot-value contours, historical fixed-trajectory rescoring summaries.
- NBA endgame win-probability heat maps (baseline vs alternatives), assumption and uncertainty panels.
- Measured versus simulated table, sensitivity to shot availability/skill and shooting accuracy, and explicit limitations.
- Later full-game Pareto frontier and optional separate static/interactive site showing what changes when users move lines.

Related research (background, not direct validation of proposed scoring zones):
- Goldman & Rao, *Live by the Three, Die by the Three? The Price of Risk in the NBA*: https://www.sloansportsconference.com/research-papers/live-by-the-three-die-by-the-three
- Skinner, *The Problem of Shot Selection in Basketball*: https://pubmed.ncbi.nlm.nih.gov/22295109/
- Skinner & Goldman, *Optimal Strategy in Basketball*: https://arxiv.org/abs/1512.05652
- BIG3 four-point analysis: https://big3.com/news/teams-may-want-to-increase-how-many-four-pointers-they-take/
- Philippine Basketball Association adoption of a 27-foot arc: https://www.pna.gov.ph/articles/1229557
- PBA opening sample: https://sports.inquirer.net/582203/pba-low-4-point-percentage-has-some-players-shy-away-from-change

## 14. Decisions to revisit

Provisional name, Apache-2.0, Python requirement, initial radius ranges, efficiency-discount targets, thresholds for entertainment/skill fidelity, foul policy, league/season order, exact opportunity and defense model, budget and roadmap. These are recommendations, not user-approved constraints or empirical facts.

**Bottom line:** build a counterfactual rule-design research framework, not a generic basketball simulator. Prove that geometry, actual shot probabilities, and a validated late-game decision model can connect before attempting full-game strategic equilibrium or claiming improved competition. The most valuable result might be a negative one: if a proposed line cannot improve meaningful competitiveness robustly without sacrificing skill fidelity, HoopOpt should say so.
