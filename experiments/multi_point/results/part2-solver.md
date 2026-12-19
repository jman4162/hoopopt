# Part 2: win chances with a four-point line

A team has just gained the ball, trailing by 4 with 24 s left. In the solver, a four-point line at
33 ft raises its win chance by 4.62 percentage points [3.71, 5.93], from 4.23% to 8.84%, if only a
trailing defense fouls on purpose. If any defense may foul, a leading team can give up two free
throws before the trailing team gets a shot off, and the change is 3.52 [2.81, 4.42], from 4.05% to
7.57%.

The [rules](../preregistration.md) (Amendment 2) fixed this comparison before any late-game result
was read, and [the numbers file](../part2_solver_numbers.json) has every value. The rates come from
the last 120 s of 4,770 games (2020-21 to 2023-24). The make rate of the four is modeled, because no
NBA game has had one. Changes and gaps are percentage points. Brackets are 95% intervals over 200
bootstrap draws. Each draw resamples games and refits the rates, the late-game moves, the look rates
and the calibration's model. The intervals do not cover errors in the solver's rules.

## Test on 2024-25

The solver passed. The test compares predicted and actual win shares under today's rules in 51
cells of margin and time. The average size of the gaps may be at most 5 points, and so may the size
of the mean gap (predicted minus actual) for teams trailing by 1 to 6.

| Prediction for 4,910 possessions | Average size | Trailing by 1 to 6 |
|---|---|---|
| Solver | 1.68 | -0.65 |
| Solver, any defense may foul | 1.82 | -1.33 |
| Win shares of the training seasons | 1.97 | -1.56 |

On the four training seasons, which set the rates, the average size runs from 1.62 to 2.62 and the
mean gap from 0.20 to 2.36. The numbers file has each season's figures. A pass is a low bar: the
training seasons' win shares pass without any solver. It means that win chances under today's rules
are roughly right. It does not test the four.

| With 1 to 24 s left | Tied | Down 1 | Down 3 | Down 4 | Down 5 | Down 6 |
|---|---|---|---|---|---|---|
| Possessions | 79 | 68 | 114 | 110 | 107 | 92 |
| Predicted wins | 68.54% | 41.36% | 10.37% | 2.09% | 0.50% | 0.12% |
| Actual wins | 60.76% | 35.29% | 7.89% | 4.55% | 1.87% | 0.00% |

Teams trailing by 4 won 5 of 110, more than the solver predicts. The main result has the same
deficit, so its 4.23% may be too low, though five wins are few. At down 3 the solver ran high,
10.37% against 7.89%. It also ran high for teams tied or down 1. Before the run the rules said it
would run high in those two cases if teams hold the ball for the last shot. These cells do not show
the cause.

The checks fixed in advance held. The solver matches a last shot worked out by hand. Its exact win
chances differ from 100,000 simulated games by 0.01 points under today's rules and 0.10 with the
four, where the limit was 0.5. With no line added, no win chance changes.

## Where the gain comes from

These runs start from the same state. Only a trailing defense fouls unless the text says otherwise:

- **One more look.** If the new look is worth three, the change is 0.54 [0.23, 0.95].
- **Late-game accuracy.** Late threes go in less often than the calibration's model expects, so the
  main run moves the four by the same log-odds. Without it the change is 9.55, an optimistic case.
- **Deep looks.** At half and at twice the look rate of a three, the change is 4.12 and 5.51.
- **Look rates.** Tuned, with no direct measurement: 0.06 per second for twos and for threes. Over
  all 25 pairs tried, the change runs from 4.54 to 5.40, or 2.60 to 3.65 when any defense may foul.
  The tuned pair is near the low end of the first range and the high end of the second.

In 100,000 simulated games under today's rules, the first possession ends in a two 42.2% of the
time, a three 44.2%, a turnover 8.6% and none of these 4.9%: the game clock ran out with no shot.
With the four the shares are two 31.0%, three 21.6%, four 40.3% and turnover 7.1%. The last event
counts. A shot counts whether it was made, missed or fouled, and a miss that the offense rebounds
and then loses is a turnover.

## Change by deficit and time

| Deficit | 24 s | Any | 60 s | Any | 120 s | Any |
|---|---|---|---|---|---|---|
| 1 | 0.77 [0.25, 2.00] | 0.81 | 1.16 [0.54, 2.08] | 1.02 | 1.02 [0.47, 1.54] | 0.95 |
| 2 | 5.32 [3.68, 6.98] | 4.56 | 3.62 [2.39, 4.92] | 3.05 | 2.88 [1.66, 4.06] | 2.57 |
| 3 | 5.06 [3.65, 7.34] | 4.00 | 4.90 [3.34, 6.64] | 4.17 | 4.32 [2.73, 5.82] | 3.82 |
| 4 | 4.62 [3.71, 5.93] | 3.52 | 5.53 [4.14, 7.13] | 4.48 | 5.25 [3.45, 6.98] | 4.58 |
| 5 | 3.11 [2.33, 4.46] | 1.97 | 4.98 [3.62, 6.68] | 3.77 | 5.53 [3.74, 7.36] | 4.69 |
| 6 | 1.82 [1.28, 2.84] | 0.83 | 4.00 [3.05, 5.70] | 2.83 | 5.25 [3.63, 7.22] | 4.35 |
| 7 | 0.74 [0.47, 1.37] | 0.24 | 2.80 [2.03, 4.17] | 1.47 | 4.56 [3.12, 6.44] | 3.60 |
| 8 | 0.29 [0.14, 0.69] | 0.05 | 1.75 [1.19, 2.94] | 0.70 | 3.68 [2.52, 5.40] | 2.77 |

"Any" is the change when any defense may foul. The change is largest at a deficit of 2 with 24 s
left, 4 with 60 s and 5 with 120 s. The numbers file has the other intervals and deficits 9 to 12.

## Five and six points

These are what-ifs with assumed make rates, and the changes have no intervals. The central rates
before the late-game drop, with the assumed range in parentheses, are 24.5% for a five at 36 ft
(20.6% to 26.6%) and 19.9% for a six at 40 ft (13.6% to 24.0%). C adds the four and the five to
today's rules, and D adds the six as well. From the main result's state, with only a trailing
defense fouling, C raises the win chance by 9.30 (7.37 to 10.55) and D by 12.82 (8.88 to 15.35). At
the central rates:

| Deficit | 24 s, C | D | 60 s, C | D | 120 s, C | D |
|---|---|---|---|---|---|---|
| 1 | 0.93 | 1.37 | 1.88 | 2.16 | 1.71 | 2.09 |
| 2 | 8.24 | 9.37 | 6.06 | 7.33 | 4.87 | 6.08 |
| 3 | 9.65 | 11.90 | 8.48 | 10.81 | 7.42 | 9.36 |
| 4 | 9.30 | 12.82 | 9.84 | 12.97 | 9.18 | 11.77 |
| 5 | 6.43 | 9.78 | 9.66 | 13.20 | 10.01 | 13.08 |
| 6 | 4.28 | 6.49 | 8.38 | 11.97 | 9.91 | 13.34 |
| 7 | 2.69 | 4.42 | 6.58 | 9.90 | 9.12 | 12.74 |
| 8 | 1.46 | 2.93 | 4.67 | 7.68 | 7.88 | 11.49 |

From the main result's state at the central rates, the first possession ends in a five 86.9% of the
time and a turnover 13.1% under C, and in a five 51.0%, a six 39.7%, a turnover 9.2% and a four 0.1%
under D. The numbers file has deficits 9 to 12 and the optimistic and pessimistic values. It holds
them as win chances, so a change is the value minus A.

## Rates

Fourth quarter, 120 s or less left, within 8 points. "Must" is trailing by 3 or more with 4 to 24 s
left, and "end" is 3 s or less.

| Make rate | Value | Shots | Other rate | Value | Based on |
|---|---|---|---|---|---|
| Twos | 0.5360 [0.5242, 0.5468] | 8,923 | Free throws made | 0.7894 [0.7806, 0.7963] | 11,069 free throws |
| Twos, end | 0.3825 [0.3417, 0.4203] | 570 | Shooting foul on a two | 0.1222 [0.1167, 0.1283] | 10,814 twos and fouls |
| Threes | 0.3296 [0.3185, 0.3418] | 5,130 | Own rebound, two | 0.3596 [0.3431, 0.3764] | 4,238 misses |
| Threes, must | 0.2455 [0.2232, 0.2686] | 1,226 | Own rebound, three | 0.3022 [0.2853, 0.3146] | 4,577 misses |
| Threes, end | 0.2204 [0.1936, 0.2464] | 785 | Own rebound, free throw | 0.1312 [0.1122, 0.1546] | 1,105 misses |

Turnovers come at 0.0097 per second [0.0093, 0.0100] (2,246 in 232,666 s). The median time to an
intentional foul is 3 s [2, 3] (2,976 fouls). The four starts at the calibration's 29.0% for the
median shooter. The late-game drop makes that 25.6%, or 18.9% in "must" and 17.2% in "end" states.

Of 10,618 late misses, the rebound rates leave out 680 rebounded at a recorded 0 s and 18 with no
rebound by a known team. The recorded score is wrong after 15 of 30,314 late makes. Every game has a
recorded winner.

## Limits

- The method runs slightly low. The rules report 4.17 on average against a true 4.53 (standard error
  0.10) on made-up seasons of the real size.
- The rules warned that a long foul time would make the any-defense change too small. The measured
  time is 3 s [2, 3], so a long time is not the concern here. It comes from trailing defenses only
  and is applied to every defense, so the any-defense change still depends on it.
- The bars in the solver-check figure, which the script draws into `runs/part2`, are too short,
  because possessions of one game share a winner.
- The solver has no timeouts, lineups or fouls on threes. Its defense does not adjust to the four,
  and its offense always gets a last shot off. Players chose the deep shots behind the four's rate.

## Deviations

None. The rules and the code were public as commit d16b5fd before the run. The numbers went in as
2604ca7 before a rerun, which matched all 1,473 values. Two additions were in that code: intervals
on more results than Amendment 2 asks for, and the 1 to 24 s results for teams tied and down 1.
