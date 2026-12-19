# hoopopt

hoopopt studies basketball scoring rules with public NBA shot data. The question behind it:
if the court had a four-point line, how far out could it go, and what would five- and
six-point shots do to the end of a close game?

Two posts explain the work for readers: [part 1](https://john-hodge.com/blog/four-point-line-shot-data/)
on the shot data, and [part 2](https://john-hodge.com/blog/four-point-line-late-game/) on where the
line goes and what it changes late in a game. Part 2 includes a comeback explorer.

Status: pre-release (0.1.0.dev0). The shot data, the line calibration and the late-game solver work
today. The API will change.

## What the data says so far

These results use NBA regular seasons 2020-21 to 2024-25 (1,063,151 shots). "Normal play"
means 4.0 s or more left in the period. The source records whole seconds and drops the
fraction, so a recorded 3 s can be anything from 3.0 to 3.9 s.

- A 1 ft distance bin counts as supported when it has at least 200 normal-play attempts in
  the four training seasons, 2020-21 to 2023-24. Support ends at 34 ft, so the farthest line
  the data supports is 33 ft.
- From 32 to 35 ft, players made 495 of 1,586 normal-play attempts (31.2%). Ten players took
  44.6% of those attempts.
- That 31.2% comes from players who chose the shot. It does not estimate how the rest of the
  league would shoot from there.
- The preregistered rule puts a four-point line at "at least 33 ft". It asks for a four worth at
  most 90% of a three, at the line and at every larger radius up to 33 ft. In 99.6% of 1,000
  bootstrap draws of a player-adjusted model, no line from 25 to 33 ft meets that. With 100% in
  place of 90%, 18.8% of draws do have such a line. The fit uses 2020-21 to 2023-24. The
  [write-up](experiments/multi_point/results/part2-calibration.md) has the margins, the checks
  and the limits.
- In the late-game solver, a four-point line at 33 ft raises the win chance of a team that has just
  gained the ball, trailing by 4 with 24 s left, by 4.62 percentage points (95% interval 3.71 to
  5.93), from 4.23% to 8.84%. If a leading team may also foul on purpose, the change is 3.52 (2.81
  to 4.42). If the new look is worth three, it is 0.54 (0.23 to 0.95). The make rate of the four is
  modeled.
- The solver passed its test against the games of 2024-25. That is a low bar, since the win
  shares of the four earlier seasons pass it too, and it covers today's rules only. The
  [write-up](experiments/multi_point/results/part2-solver.md) has the gaps, the other deficits and
  the limits.

## What works today

- Court geometry in feet from the rim, and versioned rule sets with radial scoring zones.
  A shot on a line takes the lower value.
- Adapters for two public shot-data mirrors, with pinned checksums, exclusion counts and a
  validation report.
- A binned make-rate model with beta smoothing, credible intervals, a bootstrap that
  resamples whole games, and an explicit support limit.
- A player-adjusted make-rate curve: a spline in distance, a corner term and one shrunken
  intercept per player.
- A rule that places the four-point line at a chosen share of a three's value, with intervals
  from refitting the curve on resampled games.
- What-if make rates for five- and six-point lines. They are assumed, because the data does
  not support a rate that far out.
- Shooter concentration, grouped by player ID.
- A solver for the last 120 s of a close game, which gives exact win chances under any set of
  scoring lines, and simulated games to check it. The experiment gives it late-game rates from
  2020-21 to 2023-24.
- A synthetic shot generator with a known make-rate curve, for testing without real data.
- Seven matplotlib figures.

Planned for 0.1: a command-line tool.

## Install

hoopopt needs Python 3.11 or later and is not on PyPI yet. Install it from GitHub:

```bash
pip install "hoopopt[data,plot] @ git+https://github.com/jman4162/hoopopt"
```

Add `@<commit>` to the end of the URL to pin a version. The core package needs only numpy,
scipy and PyYAML. The `data` extra adds polars and pyarrow, and the `plot` extra adds
matplotlib.

## Example without real data

```python
from hoopopt import RadialZone, nba_2025_26
from hoopopt.data.synthetic import synthetic_shots
from hoopopt.shots.binned import fit_bins, max_supported_line_ft, support_limit_ft

# Score a shot 33 ft from the rim under today's rules and with a 30 ft four-point line.
control = nba_2025_26()
four_point = control.with_zones(RadialZone(points=4, radius_ft=30.0))
print(control.points_for([0.0], [33.0]), four_point.points_for([0.0], [33.0]))

# Fit the binned model to made-up shots.
shots = synthetic_shots(n_games=400, seed=1)
normal = shots.select(~shots.period_end)
table = fit_bins(normal.distance_ft, normal.made, min_support=200)
print(support_limit_ft(table, start_ft=24), max_supported_line_ft(table, start_ft=24))
```

## Reproduce the numbers

No raw data is stored in this repository. The steps below download about 150 MB of pinned
files into `data/raw`, which git ignores, and check each file's SHA-256.

```bash
git clone https://github.com/jman4162/hoopopt
cd hoopopt
uv sync --all-extras
uv run python experiments/multi_point/fetch_data.py
uv run python experiments/multi_point/recon_check.py
uv run python experiments/multi_point/part1_figures.py
uv run python experiments/multi_point/part2_calibration.py
uv run python experiments/multi_point/part2_solver.py
uv run python experiments/multi_point/part2_export.py
uv run pytest -m data
```

`recon_check.py` tabulates attempts by distance for both data sources, compares them with
`recon_expected.json`, and exits with an error on any mismatch. `part1_figures.py` checks
every number the first blog post quotes from the shot data against `part1_numbers.json`,
then draws the post's three figures into `runs/part1`. `part2_calibration.py` recomputes the
four-point line with 1,000 bootstrap draws, compares every result with `part2_numbers.json`,
and draws two figures into `runs/part2`. It takes about 10 minutes on a laptop.
`experiments/multi_point/results/part2-calibration.md` reports what it gave.
`part2_solver.py` solves the last 120 s with and without the deep lines, compares every result with
`part2_solver_numbers.json`, and draws two more figures into `runs/part2`. It takes about a minute.
`experiments/multi_point/results/part2-solver.md` reports what it gave.
`part2_export.py` needs no raw data: it solves the same rule sets from the numbers files, compares
the win chances by seconds left, deficit and shot with `part2_explorer.json`, a compact table for
part 2's comeback explorer, and writes that file with `--update`; part of the file was computed
after the solver's results were known.

## Limitations

- **Selection.** Every deep shot in the data was taken by a player who chose it, in a
  situation where they chose it. The binned rates describe those shots. The player-adjusted
  model adjusts for who shot. It does not adjust for shot quality or when players choose to
  shoot.
- **No four-point line exists in the data.** Players and defenses would adapt to a new line,
  and nothing here measures that. Results are conditional on the stated model and make no
  causal claim.
- **No defender or shot-clock data.** Neither source records them.
- **Older heave accounting.** The five seasons above predate the rule, finalized in
  September 2025, that records some end-of-quarter heaves as team attempts.

## Data and license

The code is licensed under Apache-2.0. The shot data comes from
[nba_data](https://github.com/shufinskiy/nba_data), with
[NBA_Shots_04_25](https://github.com/DomSamangy/NBA_Shots_04_25) as a cross-check. Both mirror
NBA.com, whose terms of use apply to the underlying data. `DATA_SOURCES.md` lists the pinned
commits and every known difference between the two. hoopopt is not affiliated with the NBA.

The analysis rules were written down before the player-adjusted model was fit to real shots, in
`experiments/multi_point/preregistration.md`.

## Development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check
uv run mypy src
```
