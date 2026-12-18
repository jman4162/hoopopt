# Pre-registration: where a four-point line could go

Dated 2026-12-17. Written before any model is fit on the real shot data.

This file fixes the analysis choices. A change after the first real fit goes in a dated
amendment at the bottom, with the reason.

## Data and exclusions

- Sources: the pinned files in `hoopopt.data.provenance.PINNED_FILES` (nba_data for
  2020-21 to 2025-26, NBA_Shots_04_25 for 2020-21 to 2024-25). All rows are regular season.
- Rows with missing coordinates, coordinates outside the 94 x 50 ft court, a null
  period clock or no make/miss outcome are excluded. `filter_valid` reports the count for
  each reason.
- Model fits and bootstraps use nba_data (shufinskiy shotdetail) as the primary source.
  NBA_Shots_04_25 is a cross-check only, because its 2020-21 file gives the first five
  games one GAME_ID.
- Late shot clock is not available in these sources, so no shot-clock stratum is used.

## Strata

- Period-end: 3 s or less left in the period. Sensitivity runs use 2 s and 5 s.
- Normal play: every other shot. All rates and supports below use normal play only.

## Splits

- Train: 2020-21 to 2023-24.
- Hold-out: 2024-25.
- 2025-26 is used only for the heave-attribution audit.
- Descriptive charts use 2020-21 to 2024-25.

## Bins and smoothing

- Bins are 1 ft wide from 0 ft, with one open-ended overflow bin starting at 50 ft.
- Each bin's rate is smoothed with a beta prior worth kappa = 20 pseudo-attempts. The
  prior mean is the pooled make rate of the bin and its neighbours within 2 bins on each
  side (a window of 5 bins), adjusted as (makes + 0.5) / (attempts + 1) so it is never
  exactly 0 or 1.
- Credible bounds are the 2.5% and 97.5% quantiles of the resulting beta posterior.

## Support

- A bin is supported when it has at least `min_support` = 200 normal-play training
  attempts. Sensitivity runs use 100 and 400.
- The support limit is the upper edge of the last supported bin in the unbroken run
  starting at the bin containing `start_ft` = 24. `max_supported_line_ft` is that limit
  minus one bin width.

## Uncertainty

- Bootstrap: 1,000 draws that resample whole games, with 95% percentile intervals.

## Calibration (Plan 2)

- The calibration parameter alpha takes the values 0.7, 0.8, 0.9 and 1.0.
- The primary case is alpha = 0.9 for the 3PA-weighted median shooter.
  The reference expected points e_ref come from the same adjusted model.

## Line placements

- R1: if the bootstrap shows a supported crossing, R1 is the bootstrap-median crossing.
  Otherwise R1 is `max_supported_line_ft`, reported as "at least this far".
- R2 and R3: points on the central what-if curve where 5 * p = 0.83 * e_ref and
  6 * p = 0.67 * e_ref, with p the make rate at that distance. They sit at least 3 ft
  apart. The fixed lines at 32, 36 and 40 ft are a reference case.

## Disclosure

During reconnaissance the author saw per-bin attempt counts for the training seasons and
band-level make rates for 28-31, 32-35, 36-39 and 40+ ft in 2020-21 to 2024-25. The
expected support limit is therefore already known: 34 ft at 200 attempts. The rules above
were not changed after seeing those numbers. `experiments/multi_point/recon_check.py`
reproduces them from the pinned files.

## Amendment 1, 2026-12-18: calibration details

Written before any model is fit on real make/miss outcomes. Where this section and the text
above disagree, this section applies.

### What has already been seen

- The band-level counts and make rates in the Disclosure above, by season, including the
  hold-out season 2024-25. Part 1 of the blog series published the pooled ones.
- Those rates make the likely answer predictable. At alpha = 0.9 and a three worth about
  1.08 points, a four-point shot meets the target at a make rate near 24%. The pooled
  normal-play rate from 32 to 35 ft is 31.2% (495 of 1,586). I expect no supported line at
  alpha = 0.9, so I expect R1 to be the fallback: 33 ft, "at least this far".
- The planned model was run on synthetic shots only, to check speed and recovery.

### Clock

The source records whole seconds and drops the fraction. Matching shots to the NBA's live
play-by-play (nba_data `cdnnba` files) for 2020-21 to 2024-25 gave 87,907 shots with a
fractional clock, and 87,905 were rounded down. "3 s or less" therefore means under 4.0 s.
The rule and every count stay the same. Only the wording changes.

### Shots used

- Normal-play three-point attempts (official points = 3) closer than the support limit
  (34 ft), training seasons 2020-21 to 2023-24.
- The design said "from 22 ft out". Between 22 and 23.75 ft that mixes long twos with corner
  threes, so this amendment keeps threes only.

### Model

- logit P(make) = intercept + s(distance) + corner + player.
- s is a natural cubic spline with knots at 23.75, 25.5, 27.5, 30 and 34 ft. Distances under
  23.75 ft (corner threes) enter the spline as 23.75.
- corner is 1 for a three taken at or below the point where the corner line meets the arc
  (y <= 8.9477 ft).
- player is one intercept per player, shrunk toward zero with a normal penalty of standard
  deviation sd. The other terms are not penalized.
- sd is the value in {0.05, 0.1, 0.15, 0.2, 0.3, 0.5} with the lowest pooled held-out log loss
  in 5-fold cross-validation on the training seasons. Folds are whole games. A player with no
  shots in the fitting folds gets an intercept of 0. Ties go to the smaller sd. The bootstrap
  keeps the chosen sd.

### Reference shooters and benchmark

- The median shooter is the 50th percentile of the player intercepts weighted by each
  player's attempts in the fitted shots: the smallest intercept whose cumulative share
  reaches one half. The 90th percentile is defined the same way.
- e_ref is 3 times the average modeled make rate of that shooter over the locations of all
  fitted shots, corners included.

### Line rule

- The value of a line at radius r is 4 times the shooter's average modeled make rate from r
  to r + 1 ft, above the break.
- Radii from 25 to 33 ft are searched in 0.05 ft steps. 33 ft is `max_supported_line_ft`.
- The line is the smallest radius whose value is at most alpha * e_ref and stays so at every
  larger radius searched. With several crossings this picks the last one, so no supported
  shot beyond the line is worth more than the target.
- If no radius qualifies, the result is "beyond 33 ft". If 25 ft qualifies, it is "25 ft or
  closer".

### Bootstrap and R1

- 1,000 draws resample whole games. Each draw refits the spline, the corner term and the
  player intercepts, then recomputes the reference shooters and e_ref.
- A "beyond 33 ft" draw counts as larger than every radius. Percentiles are order statistics
  over all 1,000 draws, so an interval can end at "beyond 33 ft".
- R1 is the median over all draws at alpha = 0.9 for the median shooter. If that median is
  "beyond 33 ft", R1 is 33 ft, reported as "at least this far". The share of draws with no
  supported line is always reported. This replaces "if the bootstrap shows a supported
  crossing".

### Accuracy margin

For each radius, the required make rate is alpha * e_ref / 4. The margin is the modeled make
rate just beyond the line minus the required rate, in percentage points, with a 95% bootstrap
interval. The headline margin is at R1 for the median shooter, at alpha = 0.9 and alpha = 1.0.
It says how much worse than the model new shooters could be before the line meets the target.

### Five and six points (replaces R2 and R3)

- The five-point line is fixed at 36 ft and the six-point line at 40 ft. Both are what-if
  cases, and so is every make rate beyond 34 ft.
- Reason: extending the published band rates on the log-odds scale puts the old targets at
  about 59 and 76 ft. Half court is 41.75 ft from the rim. The 3 ft spacing rule is dropped
  because the lines no longer move.
- Beyond 33.5 ft the what-if make rate is p(33.5) * (33.5 / d)^m, with p(33.5) the shooter's
  modeled rate and m = 1 (optimistic), 2 (central) or 4 (pessimistic). m = 2 is the rate at
  which a fixed-size target gets harder to hit when the spread of shots grows in proportion
  to distance.
- For each line, the make rate needed to match alpha * e_ref is reported next to the three
  what-if rates, at alpha = 0.9 and 1.0.

### Hold-out check

- 2024-25 normal-play threes closer than 34 ft, scored once with the model fit on all
  training shots.
- Log loss and Brier score against the binned model of this file fit to the same training
  shots, with a 95% interval on each difference from resampling hold-out games.
- Reliability in three bands: under 28 ft, 28 to 32 ft, and 32 to 34 ft. Each band compares
  observed makes with a 95% predictive interval that covers both the bootstrap draws and
  make/miss chance.
- The hold-out does not choose or change the model. If the adjusted model has the higher log
  loss, or observed makes from 32 to 34 ft fall outside the interval, the write-up says so
  next to the main result.

### Sensitivity runs

None of these can change R1. Each reports its line and its margin at the farthest supported
radius.

1. Bootstrap that resamples players.
2. A distance slope per player, shrunk toward zero, with its standard deviation chosen from
   {0, 0.01, 0.02, 0.03, 0.05} per ft by the same cross-validation. Here the reference
   shooter's rate at each radius, and e_ref, are attempt-weighted medians over players.
3. Period-end cut at a recorded clock of 2 s and 5 s.
4. Minimum support of 100 and 400 attempts. The support limit, the last knot and the farthest
   line move with it.
5. e_ref from the raw make rate of the fitted shots.
6. The binned model in place of the adjusted curve.
7. alpha = 0.7, 0.8 and 1.0, and the 90th percentile shooter.

### Seed

Folds and bootstraps use seed 20261218.

### Recovery check (added 2026-12-18, after Amendment 1 and before any fit to real shots)

On synthetic shots where better shooters take the deep attempts, the adjusted rate at 30 to
33 ft came out about 0.6 points too high on average over six seeds (0.0 to 0.9). Shrinkage
pulls each player's intercept toward zero, so part of the skill difference stays in the
distance curve. The error favors "beyond 33 ft", so it is measured on the real design:

- Keep the fitted shots' locations, players and games. Treat the fitted spline and corner
  terms as true. Each player's true intercept is the fitted one plus a normal draw with
  variance 1 / (sum of p(1 - p) over the player's shots + 1 / sd^2), which restores the spread
  that shrinkage removes.
- Draw new makes and misses from that model, refit with the same sd, and recompute the median
  shooter and e_ref. Repeat 200 times with seed 20261218.
- The bias is the mean of the refit value minus the true value. It is reported for the make
  rate just beyond the line and for the margin at R1, at alpha = 0.9 and 1.0.
- It cannot change R1 and is not subtracted from any result. If the margin bias at alpha = 0.9
  is larger than 1 point in size, the write-up gives it next to the headline margin. Otherwise
  it goes with the limitations.

### Correction (added 2026-12-18, after the part 2 run)

Lines 3 and 77 and the heading of the recovery check say that no model had been fit to real
shots. That is too broad. The binned model under "Bins and smoothing" had already been fit to real
makes and misses:

- `recon_check.py`, added in the same commit as this file (0120c0b, 2026-12-17), fits it to the
  normal-play shots of the training seasons. The script uses only the attempt counts and the
  support limit from that fit.
- `part1_figures.py` (282d8be, 2026-12-17, about two hours after the first version of this file
  and before Amendment 1) fits it to the training seasons. It also fits it to all five seasons from
  2020-21 to 2024-25, which include the hold-out season, once for normal play and once for
  period-end shots. The first figure of part 1 plots the smoothed make rate of each 1 ft bin from
  22 to 50 ft. "What has already been seen" lists only band-level rates, so it leaves this out.

All three places should read "before the player-adjusted model was fit". That model was first fit
to real shots in the part 2 run on 2026-12-18.

The rules, the run and the numbers do not change. The binned model in the hold-out check and in
sensitivity run 6 is fit to the training threes only.

## Amendment 2: late-game solver (2026-12-18)

Written before any late-game make, point or winner was tabulated from the possession files. It
fixes the solver's inputs, what may be tuned, the test against real games, and what is reported.

### What has already been seen

- Part 1's rates by distance for all five seasons, with period-end shots (recorded clock of 3 s
  or less) shown separately, and everything in part 2's calibration, including its 2024-25 check.
- Of the possession files: column names, the layout of one game's first-quarter rows, and counts
  of possessions. In 2022-23, 11,051 fourth-quarter possessions start with 120 s or less left,
  and half of them start within 8 points. A margin-by-time cell holds about 100.
- Published work on other seasons: inpredictable (2016) has teams trailing by 3 late making 15 to
  30% of their threes and winning 7 to 17% of games in the last 30 s.
- I expect a four at 33 ft to raise the win chance of teams trailing by 4 or more and to change
  little for deficits of 1 to 3.

### Data

- Regular-season games in `pbpstats` (possessions) and `nbastats` (shots, free throws, score) from
  the nba_data commit already pinned. Training: 2020-21 to 2023-24. Test: 2024-25.
- A late possession is a fourth-quarter possession that starts with 120 s or less on the clock.
  Clocks are whole seconds, rounded down. Overtime possessions are not used.
- The offense wins if it has more points when the game ends, overtime included.

### The solver

- State: seconds left (0 to 120), the offense's margin (-20 to 20; a larger lead counts as
  decided), and the shot clock (24 after a change of possession, 14 after an offensive rebound).
  A tie at the end is worth 0.5.
- Each second the defense defends or fouls on purpose, whichever is better for it. A foul takes
  k seconds and gives two free throws.
- If it defends, the offense loses the ball with probability h. Otherwise a look in each zone
  appears with a fixed probability (a2 for a two, a3 for a three), and the offense takes the best
  look or waits, whichever is better for it.
- In the last second of the shot clock or the game the offense can always shoot from any zone, at
  the end-of-clock rate.
- A shot takes one second. A two can draw a shooting foul worth two free throws. A miss goes to the
  offense with the rebound rate of its type. After a make the other team has the ball and the clock
  has stopped, as it does in the last two minutes.
- Left out: timeouts, three-point shooting fouls, and-ones, team fouls before the bonus, lineups
  and team strength.

### Rates from the training seasons

All are pooled frequencies over the fourth quarter's last 120 s:

| Rate | Definition |
|---|---|
| p2 | two-point make rate, recorded clock over 3 s |
| p3 | three-point make rate inside 34 ft, recorded clock over 3 s, excluding p3_must shots |
| p3_must | the same when the offense trails by 3 or more with 24 s or less left |
| p2_end, p3_end | make rates at a recorded clock of 3 s or less, threes inside 34 ft |
| s2 | share of two-point trips that end in a shooting foul with two free throws |
| ft | free-throw make rate |
| r2, r3, r_ft | offensive rebound rate after a missed two, three and last free throw |
| h | turnovers per second of possession |

Four-, five- and six-point looks start from the calibration's median shooter: 29.0% for a four at
33 ft, and the what-if rates at 36 and 40 ft. Each is then moved on the log-odds scale by the same
amount as late threes: p3, p3_must or p3_end against that shooter's average three (36.7%). A
second run leaves this move out. Deep misses rebound at r3.

### Tuning

- Three values have no direct measurement: a2 and a3 from {0.02, 0.04, 0.06, 0.08, 0.12} per second,
  and k from {2, 3, 5} s. The combination with the lowest log loss of the offense winning, over
  the training seasons' late possessions within 20 points, is used. Ties go to the smaller values.
- Nothing else is tuned. Deep looks appear at a3, with runs at half and at twice a3.

### Test against real games

- Scored once on 2024-25 late possessions with a margin of -8 to 8, under today's rules.
- Cells: each margin by time left at the start (0-24, 25-60, 61-120 s), 51 in all. A cell's gap is
  the mean predicted win chance minus the share of possessions whose offense won.
- The solver passes if the average size of the gaps, weighted by possessions, is at most 5
  points, and the weighted mean gap for teams trailing by 1 to 6 is at most 5 points in size.
- With about 100 possessions in a cell, chance alone gives an average gap near 3 points. The same
  figure for each training season is reported next to the test.
- If it fails, the write-up says so and reports differences between rule sets only.

### Rule sets and results

- A: today's rules. B: A plus a four at 33 ft. C: B plus a five at 36 ft. D: C plus a six at 40 ft.
  C and D run at the optimistic, central and pessimistic rates.
- Main result: the change in win chance from A to B for a team with the ball, trailing by 4 with
  24 s left.
- Also reported, whatever they show: A to D for deficits of 1 to 12 at 24, 60 and 120 s, and which
  shot the solver takes.
- Intervals: 200 draws that resample training games for the rates and take the four-point rate from
  the calibration's bootstrap. a2, a3 and k stay fixed.
- Checks that must hold before any result is read: the hand-computed last shot (trailing by 4 with
  make rates of 24, 18 and 12% for four, five and six points gives 12, 18 and 12%), the exact
  solver inside the 99% interval of a simulation of the same model, and no change when no line is
  added.
- Seed 20261218.
