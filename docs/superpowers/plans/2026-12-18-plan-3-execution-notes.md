# Plan 3 execution notes: rulings, deferred minors and how the run went

Plan: 2026-12-18-plan-3-late-game-solver.md. Copied from the execution ledger after the solver
merged to main (7fe42ac..1f39000, fast-forward). T1 to T8 are the plan's tasks. The export for the
comeback explorer came after it (1f39000..6a3e0e7) and has its own section below.

## How the run went

- Every rule commit was on public main before the script ran on late-game data. Main moved to
  d16b5fd at 2026-12-19T03:27:39Z, and the one real run went from 03:27:43Z to 03:28:50Z.
- The first numbers file was pushed at 03:29:03Z as 2604ca7, before the rerun. The rerun gave the
  same 1,473 values and the same figures.
- The test on 2024-25 passed and was scored once. The main change is +4.62 points (3.71 to 5.93).
- No deviations from Amendment 2. The known biases are listed in the preregistration, and they were
  written there before the run.

## Rulings

- Ruling 1: the test season goes through close_possessions() only — none of its late shots is collected — cost: none.
- Ruling 2: the monotone property is claimed only for foul="none" with one three-point rate — cost: a weaker property test.
- Ruling 3: the tuning test weights each state by the solver's exact chance — cost: none.
- Ruling 4: no worktree; branch in the main checkout, because data/raw lives only here — cost: none.
- Ruling 5: the trailing-only foul rule is the main run and the any-defense case is always printed beside it, as the amendment fixes. Closed by Ruling 43 — cost if wrong: swap which number leads the post.
- Ruling 6 (T1 concern 1): a zero-length key with two records is one possession, first record, counted — the amendment defines a possession by its key; 5 keys in five seasons, one late — cost if wrong: one possession.
- Ruling 7 (T1 concern 2): the two 2023-24 games without possessions keep their events in the pooled rates; game codes index the event file; layout test expects 1,228 and names both — cost if wrong: 2 of 4,770 games.
- Ruling 8: Reading 9's tie goes to the earlier possession in game time, since file order is not time order — cost: none.
- Ruling 9: replay rows keep the literal score rule; T2 counts late makes whose score did not change and T8 reports it — cost if wrong: a few events in the wrong margin group.
- Ruling 10: README's download size change (33 to 150 MB) is accepted, since fetch_data now downloads more — cost: none.
- Ruling 11 (amends 9): the score rule stays as written, because it is binding and the reviewer found 224 of 328,071 first-quarter actions affected (0.07%). The count becomes "makes whose recorded score step is wrong", in first_quarter_layout, in T2's dropped and in the write-up. The preregistration sentence gets corrected with the implementer's recount — cost if wrong: a count.
- Ruling 12: STARTSCOREDIFFERENTIAL is used as given in the three games that start with 1, 1 and 2 unlisted points — the amendment names that column; 3 of 4,770 training games — cost if wrong: a margin off by 1 or 2 in those games. Disclosed in the preregistration.
- Ruling 13 (T2 concern 1): technical code 32 is skipped too; Reading 5 changed — cost: none.
- Ruling 14 (T2 concern 2): a foul that fits two possessions goes to the first in the game even if that one is not counted, as the preregistration says — cost if wrong: a rare foul.
- Ruling 15 (T2 concern 3): "1 of 2" free throws with no foul behind them get a dropped count — cost: none.
- Ruling 16 (T2 concern 4): k is at least 1 s, written into the preregistration — a foul that takes no time makes the solver circular — cost if wrong: none unless the median is under 0.5 s.
- Ruling 17 (T2 concern 5): dropped counts may cover different margins, if the docstring says which — cost: none.
- Ruling 18 (reviewer warning 1): all technical foul codes are skipped when linking a foul to its free throw (adds 12, 13, 19, 25, 30) — a technical never gives "1 of 2" — cost: none.
- Ruling 19 (reviewer warning 2): a game with a tied last score is left out of close possessions and counted, not an error; written into the preregistration before any late read — cost if wrong: a handful of possessions.
- Ruling 20 (T3 concern 1): the "no line added" check uses a zone with look 0, rate 0 and rebound 0, because a zone that can be rebounded is a usable deliberate miss at the shot-clock buzzer — cost: none, A itself has no such zone.
- Ruling 21 (T3 concern 2): win_chance keeps raising for a margin beyond 20 — no caller needs one — cost: none.
- Ruling 22 (T3 concern 3): the existing data tests read whole files but tabulate first quarters and calibration shots only; no breach.
- Ruling 23 (T4 concern 1): the wrong-value test runs under B — the plan named no rule set, and the threshold, state and seed stand — cost: none.
- Ruling 24 (T4 concern 2): the extra limit of 4 standard errors stays — stricter than the amendment's 0.5 points, which still governs Task 8 — cost: none.
- Ruling 25 (T4 concerns 3, 4): the simulation checks the policy's value only. The rules themselves rest on Task 3's brute-force test and four separately written solvers — cost: none.
- Ruling 26: a possession's kind is its last event, so a rebounded miss followed by a turnover is a turnover; Reading 13 reworded, post must say it — cost if wrong: about 1 point between "turnover" and the shots.
- Ruling 27 (T6 concern 1): the gain figure's y label is "change in win chance (percentage points)", since the x axis counts score points — cost: none. Label change sent back to the implementer.
- Ruling 28 (T6 concerns 2, 3, 5): shared helper changes accepted; four curves at most; plots.py (1,145 lines) is not split now — cost: a long file. For the final review.
- Ruling 29: the script also needs 19e3add and c994e11 on origin/main, so it cannot run on real data before main has the settled rules — cost: none.
- Ruling 30: intervals also go on the any-defense and worth-three changes and on rates and moves, since the amendment gives those results "always" and limits no interval — cost: a few more numbers.
- Ruling 31: a failed real-game test is a result and not a failed check: the run goes on, and only changes between rule sets print — the amendment says so under "If it fails".
- Ruling 32: the no-line check runs on the measured rates as well (from Task 3's deferred list).
- Ruling 33 (T7 concern 1): comeback_gain_figure accepts a band that misses its curve; the text and file count such rows — a percentile interval need not hold the estimate, and stopping would hide the figure after the numbers are out — cost: none. Replaces the plan's Task 6 line "a curve outside its band raises" for this figure only.
- Ruling 34 (T7 concern 3): after a failed real-game test the endings print as changes from A, no levels — satisfies both sentences of the amendment — cost: less detail in that case.
- Ruling 35 (T7 concern 2): the script stays in one file (1,250 lines; the calibration script has 1,272) — cost: a long file.
- Ruling 36 (T7 conflicts): intervals in `bootstrap`, failure messages without values — accepted.
- Ruling 37 (T7 concern 5): unexplained gaps of up to 6 points between made-up games and the solver go to the separate recomputation: games played exactly by the solver's policy must give cell gaps no larger than chance.
- Ruling 38: the known biases (shot-clock shots counted twice, late threes moved twice, k with waiting time, holding) are recorded in preregistration.md before the real run and change no rule — fixing them now would be a new rule after the rules were public, and both main ones work against the four — cost: the main change is likely 0.2 to 0.5 points low.
- Ruling 39 (final 1): s2 stays at code 2; 33 joins the technical codes that are skipped; late "1 of 2" trips are listed by foul code — cost: none.
- Ruling 40 (final 2): the effect of k is in preregistration.md before the run — changes no rule.
- Ruling 41 (final 4): main moves by fast-forward only; RULE_COMMITS also gets 3ebd4d9 and the commit of Rulings 39 and 40 — cost: none.
- Ruling 42 (final 5): the numbers file is committed and pushed right after the first run, before the rerun — cost: none.
- Ruling 43 (final 6): the main result is trailing-only, as the amendment fixes, and the post leads with it, with any-defense beside it.
- Ruling 44: the write-up gives the change in points first and does not lead with "doubles" — the solver's level at trailing by 4 with 1 to 24 s left is 2.1% against 4.5% in real games (5 of 110 possessions), so the ratio leans on the weakest number — cost: a less catchy line.
- Ruling 45: the plan's "one-more-look share" is given as the worth-three change, 0.54 [0.23, 0.95], with no ratio, since the JSON holds no share — cost: none. Two decimals, 116 lines and "Planned for 0.1: a command-line tool" accepted.

## Deferred minors

The final fix wave (a144364..d16b5fd) closed most of them before the real run. Still open:

- T1: `chain_breaks` does not test the quarter's edges. The last possession ends above 0 s in about
  400 games a season.
- T1: a malformed game ID, or a team ID with two abbreviations, raises a polars error that names no
  game.
- T1: the score and chain counts are not pinned on real files.
- T2: `late_sample` is one long function.
- T3: `early` in `endgame.py` is a misleading name for the make rates.
- T4: the limits of 3 s, 24 s and 3 points are bare numbers in `monte_carlo.py`, and
  `first_possession` has two meanings there.
- T5: `_MAX_START_S` repeats the end of `TIME_BINS_S`.
- T6: the smallest figure text is about 7.3 px at 350 px wide. A fourth curve's X reads as a small
  square at that size, and the post uses three curves. `plots.py` has more than 1,100 lines.

## The explorer's table

`part2_export.py` solves the same rule sets from the pinned numbers files and writes
`part2_explorer.json`. It changed no rule and no pinned number.

- The table has 43 time stops and one foul rule, to stay under 150 KB, so it has no any-defense case.
- The fours worth 90% and 100% of a three were computed after the run and are labeled so wherever
  they appear.
- Values have three decimals in percentage points. With two, rounding again to one decimal gave
  24.7% for a chance of 24.6%. The 119 values that sat on a tie are stored one thousandth lower.
- Separate code written from the post's equations gave the solver's value in all 118,080 states.
