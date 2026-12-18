# Part 2 design: calibrated line, late-game solver, comeback explorer

Date: 2026-12-18. Builds on `2026-12-17-hoopopt-v0.1-design.md`. Where the two disagree, this
document applies. The analysis rules live in `experiments/multi_point/preregistration.md`.

## Intent

Part 1 of the blog series showed that NBA shot data supports a four-point line out to 33 ft and
that deep make rates come from players who chose those shots. It promised a second part with a
line placed by a player-adjusted model, a check against a season the fit does not see, and a
late-game solver that tests four, five and six points. This design covers the code and the post
that keep those promises.

## What planning turned up

The player-adjusted model was not fit on real make/miss outcomes before Amendment 1 was public.
The binned model was, for part 1. The correction at the end of the preregistration has the details.

- The four-point rule probably finds no line inside the data. At alpha = 0.9 the target make rate
  is about 24%, and the published rate from 32 to 35 ft is 31.2%.
- The old rule for five and six points puts both lines past half court (about 59 and 76 ft, with
  half court 41.75 ft from the rim).
- A 2016 inpredictable study found teams trailing by 3 late made 15 to 30% of their threes,
  against 35.6% overall. Normal-play rates would overstate comebacks.
- nba_data has possession files. They hold about 54,000 fourth-quarter possessions that start in
  the last two minutes of 2020-21 to 2024-25. Only counts were looked at.

## Decisions (John, 2026-12-18)

1. Five and six points are fixed at 36 and 40 ft. Accuracy is the what-if.
2. Late-game possession data sets the solver's rates and tests the solver.
3. The interactive piece is a comeback explorer that reads saved solver results. It replaces the
   last-possession widget.
4. Work goes on a branch per stage. Main moves once CI passes.

## Approaches considered

- **Order.** Rules, calibration, solver, explorer, post (chosen). Building the widget first would
  give something visible sooner, with a second set of numbers to keep in step with the solver.
- **Adjusted model.** Penalized logistic regression with one intercept per player (chosen). A
  hierarchical Bayesian model would give fuller uncertainty for much more machinery, and it has
  the same gap: nobody has shot data from an NBA game with a four-point line.
- **Solver inputs.** Rates from late-game possessions (chosen). Published league averages need no
  new data and leave the late-game shooting drop as a guess.
- **Release.** Part 2 ships before the command-line tool and PyPI (chosen). A pinned commit and a
  file of checked numbers already let readers reproduce the post.

## Goals, non-goals, anti-goals

Goals: every number in the post recomputed and checked by a script in this repo; the solver tested
against real games before any rule changes; a result reported whichever way it falls.

Non-goals: timeouts, shooting fouls on deep shots, substitutions, full-game simulation, hierarchical
models, the command-line tool, PyPI.

Anti-goals: those of the v0.1 design, plus tuning anything on 2024-25.

## Stage A: calibration

Rules: Amendment 1. Code:

| File | Purpose |
|---|---|
| `src/hoopopt/shots/adjusted.py` | spline, penalized fit, cross-validation, reference shooters |
| `src/hoopopt/shots/calibration.py` | line rule, accuracy margin, percentiles that allow "beyond" |
| `src/hoopopt/shots/scenarios.py` | what-if make rates past the support limit |
| `src/hoopopt/reporting/plots.py` | line-value and accuracy-margin figures |
| `experiments/multi_point/part2_calibration.py` | the real-data run and its checked numbers |

The fit solves the player block directly (it is diagonal), so it needs only numpy. On 340,000
synthetic shots one fit took 0.05 s. The unused scikit-learn extra goes away.

## Stage B: late-game solver

Amendment 2 in `experiments/multi_point/preregistration.md` now governs this stage. Where the two
differ, the amendment holds. It adds `shotdetail` for shot locations, lets only trailing defenses
foul in the main run, and checks the solver to within 0.5 points of 100,000 simulated games.

- Amendment 2 goes public before any win or loss is tabulated. Rates use 2020-21 to 2023-24. The
  test uses 2024-25, once.
- Data: `pbpstats` (possessions) and `nbastats` (final scores and free throws) from the pinned
  nba_data commit, 115 MB for five seasons, gitignored. A reader collapses the one-row-per-event
  layout to one row per possession.
- Solver: the last 120 s in 1 s steps, with shot clock, margin within 20 points, and possession.
  The defense first defends or fouls. The offense then holds or shoots. Overtime counts as 0.5.
- The late-game drop in three-point accuracy applies to four-, five- and six-point shots too, with
  a no-drop run next to it.
- Rates with no data behind them sit in `configs/endgame/` tagged "assumption", each with a low
  and a high run.
- Rule sets: today's rules; a four at R1; plus a five at 36 ft; plus a six at 40 ft.
- Checks: the hand-computed last shot; the solver inside the 99% interval of a simulation of the
  same model; no change when no line is added; win chances against 2024-25 games under today's rules.

## Stage C: explorer and post

- One export script writes compact solver results with no raw data.
- The explorer takes a deficit, the seconds left, the lines in play and an accuracy level, and shows
  the win chance and the best shot. It looks values up and computes nothing. The default case
  renders without JavaScript.
- The post has four figures: value of a four by line distance, accuracy margin, solver against real
  games, and change in comeback chances.
- Both posts carry their math in the text (John, 2026-12-18), for engineers and other quantitative
  readers. Each equation follows a plain sentence with the same idea, most are worked with the
  post's own numbers, and all fit a phone screen. Part 1 has six, and part 2 about ten: the shooter
  model, its penalty and shrinkage, the accuracy margin, the distance law, the solver's recursion
  and the late-game shift. With them the post runs to about 3,000 words, over the earlier limit of
  2,000. A math appendix and full derivations were considered and left out.
- The printed recursion is coded as written and compared with the solver before the post ships.
- Publishing waits for John's OK.

## Verification

- `uv run pytest`, `uv run pytest -m data`, `uv run ruff check`, `uv run ruff format --check`,
  `uv run mypy src` and `uv lock --check` pass, and CI is green before main moves.
- `git log` shows each amendment on public main before the first result that depends on it.
- From a fresh clone, the README steps rebuild every Part 2 number, and `part1_figures.py` still
  passes.

## Outside evidence for the post (checked 2026-12-18)

- **Philippine league, 2024-25, the first season with a four at 27 ft.** Spin.ph (Dodo Catacutan,
  Sep 15, 2025) reports "no less than 2,052" attempts, about four per team per game with 0.97 made,
  and 24% overall. Read in the Wayback Machine copy of 2025-12-25:
  https://web.archive.org/web/20251225170720/https://www.spin.ph/basketball/pba/pba-coaches-opinion-on-4-point-shot-changed-after-1-season-a791-20250915?ref=feed_1_author
- A web search summary credits the Inquirer with 554 of 2,298 (24.1%) over the same season. The
  article is blocked and has no archived copy, so the post does not use those counts. Both give 24%.
- That line is 6 ft closer than 33 ft and the league is different, so the post gives the figure as
  context. It does not test the calibration.
