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

- Part 1's rates by distance for all five seasons, with period-end shots (recorded clock of 3 s or
  less) shown separately, and everything in part 2's calibration, including its 2024-25 check.
- Of the new files, 2022-23 only: column names, event codes, first-quarter rows, and counts of
  possessions by margin and time. 11,051 fourth-quarter possessions start with 120 s or less left,
  and half of them start within 8 points. A margin-by-time cell holds 67 to 151. A layout check
  also printed the raw text of three late possessions from one game (22200001).
- Published work on other seasons: inpredictable (2016) has teams trailing by 3 late making 15 to
  30% of their threes and winning 7 to 17% of games in the last 30 s.
- A prototype solver with made-up rates, coded twice to check these rules. Trailing by 4 with 24 s
  left, a four at 33 ft raised the win chance from 4.4 to 9.0%. The gain of 4.6 points fell to 3.6
  when a leading defense could also foul. I expect real gains of about that size.

### Data

- Regular-season games in `pbpstats` (possessions), `nbastats` (events and score) and `shotdetail`
  (shot coordinates, matched on game and event number) from the nba_data commit already pinned.
  Training: 2020-21 to 2023-24. Test: 2024-25. Each season's layout is checked on first-quarter
  rows before any late result is read from it.
- A possession is one combination of game, period, `OPPONENT` (the defense), start and end time.
  Its starting margin is `STARTSCOREDIFFERENTIAL`, from the offense's side.
- A late possession is a fourth-quarter possession that starts with 1 to 120 s on the recorded
  clock (whole seconds, rounded down). It is close if it starts within 8 points. Overtime
  possessions are not used.
- Events are read in file order. The score before an event is the last one on an earlier row. The
  offense wins if it leads in the game's last recorded score, overtime included.

### The solver

- State: seconds left (0 to 120), the offense's margin, and the shot clock (24 after a change of
  possession, 14 after any offensive rebound). A margin beyond 20 counts as decided. A tie at 0 s
  is worth 0.5. Each side does what is best for its own win chance.
- Each second runs in this order:
  1. If the defending team is behind and more than k seconds are left, it may foul on purpose. The
     foul takes k seconds and gives two free throws.
  2. With no foul, the offense loses the ball with probability h.
  3. If it keeps the ball, a look at a two appears with probability a2 and a look at a three with
     probability a3, independently. The offense takes one or waits.
- In the last second of the shot clock or the game, every zone has a look. An offense that still
  waits loses the ball, or the game ends.
- A turnover, a wait and a shot each take one second. Free throws take none. After a make, a
  turnover or a defensive rebound the other team has the ball.
- A two draws a shooting foul with probability s2, worth two free throws. The offense rebounds a
  miss, or a missed last free throw, at the rate of its type.
- When choices are equal, the defense defends and the offense waits.
- Leading defenses do not foul in the main run, because the solver leaves out the main risk of
  doing so: fouling a three-point shooter. This favors the four, so the other case is always
  shown.
- Left out: timeouts, three-point shooting fouls, and-ones, team fouls before the bonus, free
  throws missed on purpose, lineups and team strength. The offense always gets a last shot off,
  which favors trailing teams under every rule set.

### Rates from the training seasons

All are pooled over fourth-quarter events at a recorded clock of 120 s or less, with the score
within 8 points before the event. Threes are those inside 34 ft by their coordinates.

| Rate | Definition |
|---|---|
| p2, p3 | make rates at a recorded clock over 3 s; p3 leaves out p3_must shots |
| p3_must | three-point make rate, trailing by 3 or more, recorded clock 4 to 24 s |
| p2_end, p3_end | make rates at a recorded clock of 3 s or less |
| s2 | shooting fouls that give free throw "1 of 2", over those fouls plus two-point attempts |
| ft | free-throw make rate, without technical, flagrant and clear-path free throws |
| r2, r3, r_ft | share of missed twos, threes and last free throws rebounded by the offense |
| h | turnovers except shot-clock violations, per second, in close possessions |
| k | median seconds from the start of a close possession to an intentional foul, halves go up |

- A miss's rebound is the next rebound row. Misses with none before the next shot, and rebounds at
  a recorded 0 s, are left out.
- An intentional foul is the first personal foul (codes 1 and 28) in a possession by a trailing
  defense that gives free throw "1 of 2".
- The solver uses the end rates with 3 s or less left and in the last second of the shot clock.
  The files do not record the shot clock, so using end-of-game rates there is an assumption.
  Otherwise p3_must applies when trailing by 3 or more with 4 to 24 s left, and p2 and p3 the rest
  of the time.

Deep looks start from the calibration's median shooter: 29.0% for a four at 33 ft, and the what-if
rates at 36 and 40 ft. Each is then moved on the log-odds scale. For each group of late threes
(p3, p3_must, p3_end), the move is the constant that, added to the calibration model's log-odds
for the same shooters and locations, makes expected makes equal actual makes. A shooter the
calibration did not see has an intercept of 0. A deep shot takes the move that applies to a three
in the same state. A second run leaves the move out and is an optimistic case. Deep misses rebound
at r3.

### Tuning

- a2 and a3 have no direct measurement. Each is one of {0.02, 0.04, 0.06, 0.08, 0.12} per second.
  The pair with the lowest log loss of the offense winning, over the training seasons' close
  possessions, is used, with predictions held between 0.001 and 0.999. Ties go to the smaller a3,
  then the smaller a2. Nothing else is tuned.
- Winners say little about these values. On simulated games this method found the true a2 17% of
  the time, where a random pick gives 20%, and the true a3 41% of the time. The main result is
  therefore also given as a range over all 25 pairs.
- Deep looks appear at a3, with runs at half and at twice a3. Apart from the 25 pairs and the
  interval draws, every run keeps the main run's a2 and a3.

### Test against real games

- Scored once on 2024-25 close possessions, under today's rules, at the recorded second.
- Cells: each margin by time left at the start (1-24, 25-60, 61-120 s), 51 in all. A cell's gap is
  the mean predicted win chance minus the share of possessions whose offense won.
- The solver passes if the average size of the gaps, weighted by possessions, is at most 5 points,
  and the weighted mean gap for teams trailing by 1 to 6 is at most 5 points in size.
- Chance alone gives an average gap near 2 points, and a perfect solver passed in all 2,400
  seasons simulated from the prototype. Solvers with the wrong foul rule passed too, and a plain
  normal curve with no solver passed about nine times in ten. A pass means the win chances are
  roughly right. It cannot confirm the solver's rules.
- Reported next to it: the same figures for each training season, for the solver in which any
  defense may foul, and with each cell's training win share as the prediction; and predicted and
  actual win shares for deficits of 3 to 6 with 1 to 24 s left, where 5 points can exceed the
  whole win chance.
- If it fails, the write-up says so and reports differences between rule sets only.

### Rule sets and results

- A: today's rules. B: A plus a four at 33 ft. C: B plus a five at 36 ft. D: C plus a six at 40
  ft. C and D run at the optimistic, central and pessimistic rates.
- Main result: the change in win chance from A to B for a team that has just gained the ball,
  trailing by 4 with 24 s left, with the log-odds move and deep looks at a3.
- Always given with it: the same change when any defense may foul, since a leading team can answer
  a four that way; and the same change when the new look is worth three, which shows how much
  comes from having one more look.
- Also reported, whatever they show: A to D for deficits of 1 to 12 at 24, 60 and 120 s, and the
  share of possessions that end in each kind of shot.
- Intervals: 95% percentiles over the first 200 draws of the calibration's bootstrap. Each draw's
  resampled games set the rates, the moves and the tuning, and its model sets the deep rates.
- Checks that must hold before any result is read: the hand-computed last shot (1 s left, trailing
  by 4, with no fouls, turnovers or other shots: make rates of 24, 18 and 12% for four, five and
  six points give 12, 18 and 12%); the exact solver within 0.5 points of 100,000 simulated games
  from the main result's state, under A and B; and no change when no line is added.
- Seed 20261218.

### Settled after the layout check (added 2026-12-18)

Still before any late-game make, point or winner was tabulated. The check used first-quarter rows
of all five seasons and counts of rows, games and possessions. No line above changes.

- **Five possession keys hold two records.** All five have the same start and end second: two in
  2021-22, one in 2022-23 and two in 2023-24, one of them late. Each stays one possession, as
  defined above, and the first record listed is used. A longer possession with two records would
  stop the run.
- **Two 2023-24 games have no possessions in the source:** 0022301177 and 0022301195. Their shots,
  free throws and rebounds still count in the pooled rates. They add nothing to h, k, the tuning or
  the training season's check.
- **The possession file is not in time order.** Where a foul fits two possessions that touch the
  same second, it belongs to the one that came first in the game.
- **A few recorded scores are wrong.** In the first quarters, 31 of 171,526 made shots and free
  throws do not raise the recorded score by their own points, and 68 of 328,071 attempts have a
  wrong score on the row before them. Most come from replay rows, from makes listed out of order and
  from one scrambled game (0022201076). The rule for the score before an event stays as written. The
  write-up gives the number of late makes with a wrong step.
- **Three training games start with points that have no event:** 0022100016, 0022100467 and
  0022200466, with 1, 1 and 2 points. Their first-quarter possessions leave those points out of
  `STARTSCOREDIFFERENTIAL`. It is used as given.
- **A game whose last recorded score is tied has no winner,** because the record is incomplete. Its
  possessions are left out of the tuning and the test, and the write-up gives the number of such
  games. Their shots, free throws, rebounds, turnovers and foul waits still count in the rates.
  Nobody has looked for one.
- **k is at least 1 s.** A foul that took no time would let the two teams trade fouls on a stopped
  clock without end.
- **Foul codes.** On first-quarter rows of all five seasons, every shooting foul has code 2. The
  block-foul codes 27 and 29 never occur. Code 33, a bench technical, occurs twice, both in 2024-25,
  and is skipped like the other technical fouls. The script lists the late "1 of 2" trips by the
  code of the foul behind them, so that a code nobody expected would show.
- The builder's readings of smaller points, such as the event codes, are in
  `docs/superpowers/plans/2026-12-18-plan-3-late-game-solver.md`.

### What made-up games showed (added 2026-12-18)

Still before any late-game make, point or winner was tabulated. The finished script ran on made-up
seasons whose true answers are known, and a second set of code recomputed its numbers. No rule
changes. These points say how to read the real result.

- **The method runs slightly low.** On 12 made-up data sets of the real size, whose teams follow the
  solver's rules exactly, the change from A to B came out at 4.17 points on average against a true
  4.53, with a standard error of 0.10. The 95% interval held the true value in 10 of the 12.
- **Two causes are known, and both work against the four.** A shot in the last second of the shot
  clock counts in p2, p3 or p3_must if more than 3 s are left, and the solver then gives that second
  the end rates as well. In a separate set of 750,000 such games this alone lowered the change from
  4.52 to 4.34. Also, late threes are among the shots the calibration was fit to, and they are then
  moved to late-game accuracy a second time. In the real fit, 4.6% of the threes (14,700 of 321,967)
  and 9.7% of those from 32 to 34 ft (89 of 915) came in the last 120 s of the fourth quarter. In
  the made-up sets a third of the 32 to 34 ft shots did, so this effect should be smaller on real
  data.
- **The any-defense result depends on k.** k is measured on trailing defenses and then used for
  every defense, and it can include time the defense spends deciding. In the made-up games 39% of
  fouls came later than the true 3 s, though the median stayed at 3. With the prototype's made-up
  rates, trailing by 4 with 24 s left, the change from A to B is, in points:

  | k (s) | Only a trailing defense may foul | Any defense may foul |
  |---|---|---|
  | 1 | 4.7 | 4.3 |
  | 3 | 4.6 | 3.6 |
  | 5 | 4.5 | 3.3 |
  | 8 | 4.5 | 2.6 |
  | 10 | 4.7 | 1.9 |

  The main result hardly moves. If k comes out long because defenses wait before they foul, the
  any-defense change is too small, by about a point at k = 8 and more beyond that.
- **The test against real games covers today's rules only.** No game has been played under rule set
  B, so nothing here tests the solver's answer with a four-point line.
- **The test against real games has no bias of its own** when teams play as the solver assumes: over
  750,000 such games the average gap was 0.07 points. Teams that hold the ball for the last shot
  break that. They make the solver's win chance about 6 points too high for a tied team with 1 to
  24 s left and 7 points too high for a team trailing by 1. Real teams do hold, so gaps of that kind
  would point to the solver's rules and not to an error in the code.
