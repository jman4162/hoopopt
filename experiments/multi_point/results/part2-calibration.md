# Part 2: calibrating the four-point line

The rule gives a four-point line at **at least 33 ft**. It looks for the smallest radius from 25
to 33 ft where a four is worth at most 90% of a three (alpha = 0.9), there and at every larger
radius searched. No radius met it in 99.6% of 1,000 bootstrap draws, so the rule falls back to
33 ft, the farthest the data supports. The line's 95% interval is beyond 33 ft at both ends.

At alpha = 1.0 it is also at least 33 ft, but 18.8% of draws place a line inside the range, and
the interval starts at 32.2 ft.

The fit uses 321,967 threes by 830 players in 4,770 games (2020-21 to 2023-24, player sd 0.15).
The [rules](../preregistration.md) came first, but part 1 had already fit a simpler binned model
to all five seasons, hold-out included. Brackets are 95% intervals and margins are percentage
points. [All numbers](../part2_numbers.json).

## Margin at 33 ft

The median shooter's modeled make rate just beyond 33 ft is 29.0% [25.9, 32.4].

| Target | Rate needed | Margin |
|---|---|---|
| 90% of a three | 24.8% | 4.3 [1.1, 7.5] |
| 100% of a three | 27.5% | 1.5 [-1.7, 4.7] |

Accuracy could fall 4.3 percentage points before a four is worth 90% of a three. At 100% the
interval includes zero.

Amendment 1 expected this fallback, but its figures implied a larger margin: a raw 31.2% from 32
to 35 ft and a three worth about 1.08 points. The modeled 29.0% and 1.100 points both shrink it.

## Hold-out, 2024-25

The hold-out meets neither failure condition. Log loss is below the binned model's by 0.0011
[0.0007, 0.0014], and the Brier score by 0.0005 [0.0003, 0.0006]. Makes are inside all three
intervals, though the last is wide (25% to 36%).

| Band, ft | Attempts | Makes | Predicted |
|---|---|---|---|
| under 28 | 82,539 | 30,417 | 29,998-30,622 |
| 28-32 | 6,888 | 2,277 | 2,233-2,396 |
| 32-34 | 316 | 102 | 78-114 |

## Sensitivity runs

At alpha 0.9, only support 100 (attempts per bin) has a margin interval that includes zero, and
its line's interval starts at 33.85 ft. Cross-validation chose a nonzero sd for player slopes,
0.02 per ft, and that margin is about 0.5 percentage points lower.

"33+" means at least 33 ft. "Draws beyond" is the share with no line up to that distance, and
each margin is measured there.

| Run | Line, ft | Draws beyond | Margin |
|---|---|---|---|
| Players resampled | 33+ | 99.5% | 4.3 [1.1, 7.5] |
| Player slopes | 33+ | 99.0% | 3.7 [0.5, 7.0] |
| Period-end 2 s | 33+ | 99.4% | 4.2 [1.0, 7.4] |
| Period-end 5 s | 33+ | 99.6% | 4.4 [1.2, 7.6] |
| Support 100 | 34+ | 96.2% | 3.5 [-0.3, 7.5] |
| Support 400 | 32+ | 100% | 4.5 [1.8, 7.4] |
| Raw three value | 33+ | 99.6% | 4.3 [1.1, 7.6] |
| Binned model | 33+ | 99.4% | 6.3 [1.7, 11.0] |
| alpha 0.7 | 33+ | 100% | 9.8 [6.6, 13.0] |
| alpha 0.8 | 33+ | 100% | 7.0 [3.8, 10.3] |
| alpha 1.0 | 33+ | 81.2% | 1.5 [-1.7, 4.7] |
| 90th percentile | 33+ | 99.8% | 5.0 [1.6, 8.4] |

## What-if lines

Rates are assumed, for the median shooter. At alpha 0.9 only the pessimistic six-point rate
falls short. At alpha 1.0 both pessimistic rates do.

| What-if line | Needed, alpha 0.9 / 1.0 | Optimistic | Central | Pessimistic |
|---|---|---|---|---|
| 5 points, 36 ft | 19.8% / 22.0% | 26.6% | 24.5% | 20.6% |
| 6 points, 40 ft | 16.5% / 18.3% | 24.0% | 19.9% | 13.6% |

## Limits

- Players chose these shots. A four-point line could change who shoots. The model adjusts for who
  shot and omits shot quality.
- In the recovery check, the rate just beyond 33 ft came out 0.17 percentage points too high, and
  the margin 0.29 at alpha 0.9 and 0.30 at 1.0 (standard errors 0.13). This favors "at least
  33 ft" and is not subtracted.

## Deviations

None. Commit b533ac4 fixed these choices, open in Amendment 1, before the run:

- Alpha runs use their own alpha for the margin.
- Slope, period-end and support runs keep the main sd. Period-end runs keep the 34 ft limit.
- Support runs stop if the last knots are under 1.75 ft apart. A failed fit stops any run.
- The binned curve replaces the shooter for the rate and the value of a three, weighted by each
  draw's attempts.
- A player drawn twice keeps one intercept, fit to doubled shots.
- The 90th percentile shooter's rates and value of a three have no interval, because resampling
  pushes them up.
- Reference intercepts, coefficients and what-if rates have no interval.
- New hold-out shooters get an intercept of 0. Bins without training threes get the prior mean.
- Support counts include twos, fits only threes.
