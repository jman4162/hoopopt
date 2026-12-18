# Plan 2 execution notes: rulings, deferred minors and how the run went

Plan: 2026-12-18-plan-2-calibration.md. Copied from the execution ledger after the calibration
merged to main (461f699..1eba2ea, fast-forward). T1 to T8 are the plan's tasks.

## How the run went

- Both rule commits (461f699, 83b9eb3) were on public main before the script ran, and the script
  (b533ac4) was on a public branch by 2026-12-18T21:22:35Z. The run started at 21:22:43Z.
- Two runs of 610 s gave the same 633 values. No deviations from Amendment 1.
- The whole-branch review found no error in the analysis code. It found that "before any model was
  fit" was too broad, because part 1 had fit the binned model. The correction is at the end of
  Amendment 1.

## Rulings

- Ruling 1: in sensitivity 6 e_ref = 3 x the mean smoothed binned rate over the fitted shots, because e_ref is always "from the same model" — cost if wrong: one sensitivity row.
- Ruling 2: no worktree; branch in the main checkout, because data/raw lives only here and Task 8 needs it — cost: none.
- Ruling 3: Tasks 1-7 start while CI on the rules branch waits for a macOS runner; they use synthetic data only, and Task 8 checks the amendment is on origin/main first — cost: none.
- Ruling 4 (T2 concern 2, small upward bias left by shrinkage, about +0.006 at 30-33 ft on synthetic data): add a preregistered bias check before Task 8 (simulate outcomes on the real design from the fitted model, refit, report the bias in the margin). It cannot change R1. Goes in the preregistration and on public main before any real fit — cost if wrong: one extra run.
- Ruling 5 (T2 concern 4): the ValueError for terms the weighted shots cannot determine stands; silent singular solves are worse — cost: none.
- Ruling 6: a bootstrap draw whose fit raises stops the run. No draw is dropped or retried silently, because dropping draws would bias the share "beyond" — cost if wrong: a rerun with a documented rule.
- Ruling 7 (T4 concern 1): accuracy_margin returns percentage points, as Amendment 1 says; rates stay probabilities. Carry to T5, T7, T8: no second x100 — cost if wrong: a visible factor of 100.
- Ruling 8 (T4 concern 2): with exactly half the draws beyond, the order-statistic median is the last finite draw and the line is placed there. Amendment 1 defines percentiles as order statistics, so this stands; T8 prints share_beyond next to R1 — cost if wrong: one tie case.
- Ruling 9 (T4 concern 3): T8 reports "25 ft or closer" when the result equals the first radius — cost: none.
- Ruling 10: main moves to this branch once Tasks 1-7 are reviewed and CI is green, then Task 8 runs — the recovery check must be public first — cost if wrong: main carries tested library code before the result.
- Ruling 11 (T5 concern 2): player resampling keeps multinomial weights, so a player drawn twice has one intercept fit to doubled shots. Amendment 1 does not specify; this is a sensitivity run that cannot move R1. T8 states the choice in the results file — cost if wrong: one rerun of sensitivity 1.
- Ruling 12 (T5 concern 1): hold-out predictive intervals use the main run, which has no slopes, so CalibrationDraws needs no slope field — cost: none.
- Ruling 13: player-resampled runs report the median shooter only; weights stay. Amendment 1 asks sensitivity 1 for its line and margin, and the 90th percentile is its own run (sensitivity 7) on game resampling — cost if wrong: one extra sensitivity run with separate copies.
- Ruling 13 corrected: the claim that the game-resampled run is unaffected was FALSE. The implementer measured +0.016 to +0.022 in the 90th percentile e_ref under game resampling too. Median shooter shift under 0.002, so R1 stands.
- Ruling 14 (replaces the 90th percentile part of 13): for the 90th percentile shooter, e_ref and make rates come from the full-data fit; bootstrap intervals are given only for that shooter's line and margin (moved by at most 0.05 ft and 0.07 points). Amendment 1 asks sensitivity 7 for line and margin, so nothing preregistered changes. Player-resampled runs still report the median only. Carry to T7 (no band on a 90th percentile rate curve) and T8 — cost if wrong: one reporting change.
- Ruling 15 (T6): RecoveryBias gains rate_se, because the plan's own test needs it — cost: none.
- Ruling 16 (T6 concern 1): fix the flaky Hypothesis test test_points_monotone_along_a_ray in its own commit on this branch, after the Task 6 review — it can turn CI red at random and CI gates main — cost: one small commit.
- Ruling 17 (T7): raw 1 ft bins are drawn at their left edge, because the modeled value at radius r averages r to r + 1 ft — cost if wrong: markers shift by half a foot.
- Ruling 18 (T7/T8): the line-value figure in T8 shows the median shooter only. The "a three" and "target" lines belong to one shooter's e_ref, and ruling 14 gives the 90th percentile no rate band. The function still accepts several curves — cost if wrong: one more figure call.
- Ruling 19 (T7 concern 3): when placed_ft equals the first radius, the text reads "25 ft or closer"; the function can tell from radii_ft, so no signature change. Goes in fix round 1 — cost: none.
- Ruling 20 (T7 follow-up concern): T8 draws the full-data curve with the bootstrap band. If the band misses the curve at any radius, the figure raises and T8 reports it; nobody widens or clips the band to make it fit — cost if wrong: a decision at T8.
- Ruling 21 (T8): sensitivity runs 3 and 4 keep the main run's sd, since Amendment 1 chooses sd once on the training seasons and says the bootstrap keeps it — cost if wrong: two reruns that cannot move R1.
- Ruling 22 (T8): in sensitivity 6 the binned curve, fit to the same threes, replaces the shooter for both the rate beyond the line and e_ref — cost if wrong: one rerun that cannot move R1.
- Ruling 23 (T8): the work is split. Phase 1 writes and tests the script on synthetic data. Phase 2, the real run, starts only after the controller confirms the recovery check is on public main.
- Ruling 24 (T8, all before any real fit): (1) the alpha 0.7/0.8/1.0 rows give the margin at their own alpha; (2) sensitivity 3 keeps the 34 ft limit and reports the limit its counts would give; (3) a hold-out three in a bin with no training threes gets the bin's prior mean, with the count reported; (4) sensitivity 4 raises if the last knot is under 1.75 ft past 30 ft; (5) sensitivity 6 uses each draw's attempts in e_ref; (6) the reference intercept, beta and what-if table carry no interval; (7) support counts include all normal-play training attempts, as in part 1. Each follows Amendment 1 or fills a gap it leaves, and none can move R1 — cost if wrong: a reported deviation.
- Ruling 25: the public-rules check keeps printing a note and continuing when origin/main is missing, so a reader with an archive copy can reproduce the run; only the docstring changes — cost: none.
- Ruling 26: the final script is pushed before phase 2 starts, so the code is public before the result.
- Ruling 27: src/, tests/, the script and the numbers stay frozen at b533ac4/d3d5d4d. The fix wave is prose only. The median-shift docstring (calibration.py:328) and the private import are fixed after the merge, in Stage B — cost if wrong: a slightly stale docstring in the meantime.
- Ruling 28: main moves by fast-forward only. Squash or rebase would take b533ac4 off main's history and with it the evidence that the script came first — cost: none.

## Deferred minors

Nine were logged. Five are fixed on main or no longer apply: the two input guards and the docstring
in `calibration.py` (6613294), the shared tolerance constant, and the renamed bootstrap test.
Still open:

- T1: the synthetic `is_three` test restates the code, and `test_normalize.py` has no dtype check for it.
- T6: the multinomial steps and the log-loss formula appear in more than one module.
- T7: `_REQUIRED_STYLES` repeats from a fourth required line.
- Final review: the `bootstrap_calibration` docstring quotes a median shift under 0.002, and two more
  data sets gave up to 0.0026. `calibration.py` imports the private `_SHARE_TOL`.
- Final review: the v0.1 design says "before any real-data fit" at line 271.
