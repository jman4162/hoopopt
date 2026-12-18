# Part 2: calibrating the four-point line

The rule gives a four-point line at **at least 33 ft**, the farthest line the data supports.
In 99.6% of 1,000 bootstrap draws, no line from 25 to 33 ft brought a four down to 90% of the
value of a three (alpha = 0.9).

Rules: Amendment 1 of `../preregistration.md`. Numbers: `../part2_numbers.json`. Brackets are
95% intervals. Margins are percentage points.

## Margin at 33 ft

The median shooter's modeled make rate just beyond 33 ft is 29.0% [25.9, 32.4].

| Target | Rate needed | Margin |
|---|---|---|
| 90% of a three | 24.8% | 4.3 [1.1, 7.5] |
| 100% of a three | 27.5% | 1.5 [-1.7, 4.7] |

Accuracy could fall 4.3 percentage points before a four is worth 90% of a three, and 1.5
before it is worth the same as a three. The second interval includes zero, so the sign of that
margin is uncertain.

## Hold-out, 2024-25

The hold-out meets neither failure condition. Log loss is 0.6549, against 0.6559 for the binned
model (difference -0.0011 [-0.0014, -0.0007]). All three bands are inside their predictive
intervals. The one for 32 to 34 ft is wide, 25% to 36% as a make rate.

| Band | Attempts | Makes | Predicted |
|---|---|---|---|
| under 28 ft | 82,539 | 30,417 | 29,998 to 30,622 |
| 28 to 32 ft | 6,888 | 2,277 | 2,233 to 2,396 |
| 32 to 34 ft | 316 | 102 | 78 to 114 |

## Sensitivity runs

Every run gives its farthest line as "at least". Margins are at that line, for the run's
alpha (0.9 unless named).

| Run | Line, ft | Draws beyond | Margin |
|---|---|---|---|
| Players resampled | 33+ | 99.5% | 4.3 [1.1, 7.5] |
| Distance slope per player | 33+ | 99.0% | 3.7 [0.5, 7.0] |
| Period-end cut 2 s | 33+ | 99.4% | 4.2 [1.0, 7.4] |
| Period-end cut 5 s | 33+ | 99.6% | 4.4 [1.2, 7.6] |
| Minimum support 100 | 34+ | 96.2% | 3.5 [-0.3, 7.5] |
| Minimum support 400 | 32+ | 100% | 4.5 [1.8, 7.4] |
| Raw value of a three | 33+ | 99.6% | 4.3 [1.1, 7.6] |
| Binned model | 33+ | 99.4% | 6.3 [1.7, 11.0] |
| alpha 0.7 | 33+ | 100% | 9.8 [6.6, 13.0] |
| alpha 0.8 | 33+ | 100% | 7.0 [3.8, 10.3] |
| alpha 1.0 | 33+ | 81.2% | 1.5 [-1.7, 4.7] |
| 90th percentile shooter | 33+ | 99.8% | 5.0 [1.6, 8.4] |

With players resampled, one drawn twice keeps one intercept, fit to doubled shots.

## What-if lines

Make rates here are assumed, for the median shooter. At alpha 0.9, only the pessimistic
six-point rate falls short.

| What-if line | Needed, alpha 0.9 / 1.0 | Optimistic | Central | Pessimistic |
|---|---|---|---|---|
| 5 points, 36 ft | 19.8% / 22.0% | 26.6% | 24.5% | 20.6% |
| 6 points, 40 ft | 16.5% / 18.3% | 24.0% | 19.9% | 13.6% |

## Against the expectation

Amendment 1 expected this fallback at alpha = 0.9, and the result matched. A three came out at
1.100 points, above the roughly 1.08 expected, so the rate needed is 24.8%, above the roughly
24% expected.

## Limits

- Players chose these shots under a three-point rule. A four-point line would change who shoots
  from there. The adjustment handles who shot. It does not handle shot quality.
- In the recovery check the margin came out 0.3 points too high at alpha 0.9 (standard error
  0.1). It is not subtracted.

## Deviations

None. Seven gaps in the amendment were filled before the run:

1. The alpha rows use their own alpha for the margin.
2. The period-end runs keep the 34 ft support limit.
3. A hold-out bin without training threes gets the prior mean.
4. The support runs stop if the last two knots are too close.
5. The binned run weights a three's value by each draw's attempts.
6. The reference intercepts, curve coefficients and what-if table have no intervals.
7. Support counts include twos. Fits use threes only.
