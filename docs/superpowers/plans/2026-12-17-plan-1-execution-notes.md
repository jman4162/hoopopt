# Plan 1 execution notes: rulings and deferred minors

Plan: 2026-12-17-plan-1-foundation-and-shot-data.md. This file keeps the decisions the controller made during subagent-driven execution and the minor review findings left open, copied from the execution ledger before it was deleted. Items marked in the final section were fixed by the final review's fix wave (main 69e353a..2a893cf).

## Rulings

- Ruling 1: no git worktree; work on branches in the main checkout; data/raw is gitignored and lives only here; data tests need it; cost if wrong: none (branches isolate commits).
- Ruling 2: implementers commit only; controller pushes, watches CI and fast-forwards main per the approved design (standing approval, private repo); cost if wrong: one extra push.
- Ruling 3: Task 1 skips `git checkout -b`; branch slice-0-foundation exists; cost: none.
- Ruling 4: Task 5 fixture copies every ID/name/period/time field from Task 4 fixture rows 1, 2, 4; cost: fixture rewrite.
- Ruling 5: tests/integration/test_recon.py loads recon_check.py with importlib.util.spec_from_file_location; cost: minor refactor.
- Ruling 6: amended the wording of the plan's Global Constraints before the first push; no effect on the code.
- Ruling 7 (T1 concern 1): ruff extend-exclude docs/.superpowers accepted pending review; markdown code blocks are not package code.
- Ruling 8: subagent commits may carry their own model name in Co-Authored-By (e.g. Sonnet 5.5) instead of the plan's Opus line; accurate attribution, branch already pushed, no history rewrite; cost if wrong: cosmetic trailer text.
- Ruling 9: accept the data test pinning that single known discrepancy (equal heights + anti-join == that row) in place of the brief's exact equality; observed data overrides the plan's assumption; both points are < 28 ft so recon deep bands are unaffected; cost if wrong: one test to loosen. Carry to Task 9: note cross-source discrepancies in DATA_SOURCES.md; recon check may meet more in 2020-21..2023-24.
- Ruling 10 (Task 6, plan-mandated): add the spec's "missingness by season and distance" and "coordinate quality" to ValidationReport as additive fields (null_counts_by_season, null_counts_by_distance_band with edges 0/24/28/32/36/40/inf ft, coordinate_quality {past_midcourt, near_boundary}); the design spec is binding and the plan's interface omitted them; additive so later tasks are unaffected; cost if wrong: a few unused report fields.
- Ruling 11 (Task 8, plan-mandated): use a Jeffreys-adjusted prior mean, m = (pooled_makes + 0.5)/(pooled_attempts + 1), which is never 0 or 1, and keep NaN only for an empty window. Docstring: "pooled neighbour rate, Jeffreys-adjusted". The brief's recipe yields NaN intervals on all-miss windows (backcourt/overflow, synthetic), and the spec wants intervals everywhere there is data; the shift is < 0.5/pooled_attempts (< 0.0003 at ~1,700 pooled attempts). Cost if wrong: tiny prior shift, documented.
- Ruling 12: send this fix to the Task 9 implementer before review, then review the whole Task 9 diff. The fix is: sign of x for the /10 files; a data test that checks coordinate equivalence against nba_data for every overlapping season (2020-21..2024-25) with known differences pinned; the 2 extra 2022-23 rows identified and recorded in DATA_SOURCES.md. Reason: confirmed defect in code under change; reviewing a known-wrong diff wastes a round. Cost if wrong: none, since the review still covers the final diff.
- Ruling 13: nba_data (shufinskiy) stays the primary source for all model fits and bootstraps (Plans 1-2). NBA_Shots_04_25 is a cross-check only, because its 2020-21 GAME_ID collapses five games into one cluster. Cost if wrong: nothing, since the design already names nba_data as primary.
- Ruling 14 (title): keep the implementer's f"Top {n}" title. The brief's literal "Top 10" with a default top_n=15 contradicts itself. Task 11's figure script must pass top_n=10, so the post's chart matches the recon's top-10 metric. Cost if wrong: one argument.
- Ruling 15 (period-end masking): each series follows its own table's flags. Supported bins get a solid line with a credible band. Unsupported bins with attempts > 0 get hollow markers. Zero-attempt bins get no mark. The caller chooses min_support per table; Task 11 should fit the period-end table with a smaller min_support, such as 50. Reject the reviewer's "no finite rate beyond support_limit_ft": the support limit belongs to normal-play training, and unsupported normal bins are intentionally shown hollow in the gray region. Cost if wrong: a caller-side threshold.
- Ruling 16 (center circle): draw the full 6 ft circle centered on midcourt, clipped to the axes. The figure extends past midcourt to y=50.
- Ruling 17 (Task 11): the five-season normal table in the data-cliff chart uses min_support=250 (the training rule's 50 attempts per season × 5 seasons), so solid and hollow markers agree with the shaded 34 ft training support limit. The period-end table uses min_support=50 (Ruling 15). The concentration chart pools 2020-21..2024-25 at 32-35 ft normal play with top_n=10 (Ruling 14), and its band_label names the seasons. Documented in the script docstring. Cost if wrong: chart rendering choices only.
- Ruling 18: send a pre-review fix to the Task 11 implementer, in two parts.
  - In hoopopt, on slice-1-shot-data, which equals main: change the legend to "Period-end (≤3 s left)" and the shading label to "normal play below minimum support". Make EDGE_EPS public and have recon_check use it.
  - In the script: band_label "32–35 ft", plus a `--hoopopt-repo` arg (edgefem pattern) in place of the hard-coded paths. Then review both diffs together.
  - Cost if wrong: small label changes.
- Ruling 19: the selection trap becomes "self-selection by volunteers". Every 32-35 ft shooter chose the shot, top 10 and others alike; give the 30.8% figure. The rate does not transfer to the players a 4-pt line would add. The Plan 2 player-adjusted curve addresses who shoots but not when. Try Wayback Machine copies of the PNA and Inquirer links for the PBA 30/138; include it only if verified. Cost if wrong: prose rework.
- Ruling 20: Important #5 (preregistration R1 details) is deferred to Plan 2 as its first task: a dated amendment before any real-data fit. It defines the crossing share, no-crossing draws, multiple crossings, "supported" = crossing <= max_supported_line_ft, the adjusted-model form, the 3PA-weighted median shooter, the spacing push, a shooter-cluster bootstrap sensitivity, and a check of clock rounding. Reason: no fit happens in Plan 1, and these choices belong with the adjusted-model design. Cost if wrong: none until a fit runs.
- Ruling 21, on the "declined to judge" lines:
  - Prior includes its own bin: keep (plan-specified).
  - pyarrow: keep (Plan 2 may write parquet).
  - Ruleset YAMLs in the wheel: release scope.
  - read_shots double-count guard: deferred.
  - Figure polish: Plan 1's post-finish task.
  - Shipping docs/superpowers publicly: John's call at release.
- Ruling 22: one fix wave (opus), covering Critical #1, Important #2/#3/#4/#6/#7 and the triaged minors:
  - Task 3 validation, including the missing-id mislabel
  - null SHOT_TYPE
  - stable excluded keys
  - fetch timeout
  - plot edge check and period-end label parameter
  - bootstrap sparse docstring
  - "X, not Y" phrasing
  - CI --locked, permissions and a core-only job
  - a post-numbers JSON pinned with explicit raises
  - draft sources, heave wording and draft minors

## Deferred minors (from task reviews)

- Task 1: minor (deferred): LICENSE keeps standard [yyyy] appendix boilerplate (harmless).
- Task 1: minor (deferred): test_package `except ImportError: pass` could hide a broken submodule import; narrow to extras by exc.name later.
- Task 1: minor (deferred): raw_dir/require_raw fixtures unused until Task 4.
- Task 1: minor (deferred): exact-patch setup-uv pin needs manual bumps.
- Task 2: minor (deferred): 3pt polyline/short-arc tests check few points; no tests at r=25 boundary, odd-n, r<5.25.
- Task 2: minor (deferred): geometry lacks input validation (corner_ft>radius, radius<=0); np.errstate likely dead; scalar in_bounds returns np.bool_.
- Task 2: minor (deferred): arc_points no far-baseline clip for r>88.75; 3pt arc re-derives sampling.
- Task 3: minor (deferred): NaN/inf radius_ft and boundary_tolerance_ft pass validation (rules.py:130,203,213); add isfinite checks.
- Task 3: minor (deferred): load_ruleset int(points) truncates 4.7/True; missing `id` with zones keeps control id "nba_2025_26" (mislabel risk).
- Task 3: minor (deferred): load_ruleset invalid-zone YAML paths untested; relative configs/ path in test; test_points_in_allowed_set weak (plan-mandated); Literal fields not enforced (plan-mandated).
- Task 4: minor (deferred): null SHOT_TYPE -> np.where on NaN scores 3 (adapters.py:140-142); use pl.when or fill_null(False).
- Task 4: minor (deferred): season derived via Python loop (vectorize); tar member match could hit macOS `._` files; misleading "no .csv member" msg when extractfile None.
- Task 4: minor (deferred): untested: SHOT_ATTEMPTED_FLAG=0, 2PT official_points, angle_rad, read_shots errors, empty tar, missing column.
- Task 4: minor (deferred): SchemaError message no longer prints expected order for reorder-only mismatch.
- Task 5: minor (deferred): anti-join ignores duplicate multiplicity; redundant Int8 cast (adapters.py:234); zipfile import inside test; zip size guard trusts header file_size; read_domsamangy has no regular-season filter.
- Task 6: minor (deferred): ShotArrays.select doesn't validate mask dtype/length; try/except AssertionError pattern instead of pytest.raises; _fixture() duplicated across test_normalize/test_validate; debug print in data test; null_counts on raw frame undocumented.
- Task 6: minor (deferred): excluded["missing_period_clock"] only present when nonzero (data-dependent schema); emit always with 0.
- Task 6: minor (deferred): null_counts_by_distance_band uses non-NaN rows incl. out-of-bounds, while coordinate_quality uses in-bounds rows; align or document.
- Task 7: minor (deferred): _sample_positions while-loop unbounded for d > ~92 ft (p~1e-22); clip d or cap iterations; logistic duplicated (reuse true_make_probability); no input validation (n_shooters<=0, skill_sd<0, period_end_share out of [0,1]).
- Task 7: minor (deferred): untested: game_sd, period_end_share, skill_sd main effect, mixture proportions; in-bounds test circular (uses in_bounds).
- Task 8: minor (deferred): no hand-computed numeric pin of prior_mean/smoothed (partly covered by the fix test); _n_regular divides before validating bin width (ZeroDivisionError); credible_level/level/n_boot/window_bins unvalidated; empty-input and with_bootstrap error paths untested; np.add.at slow at scale; support_limit last_regular logic uncommented.
- Task 9: minor (deferred): recon_check imports private _EDGE_EPS and re-implements floor rule; 1e-9 literal repeated (make EDGE_EPS public / shared helper).
- Task 9: minor (deferred): test_recon redundant assertions, duplicated tolerance + source-dir mapping x3, near-empty tests (signature / script exists).
- Task 9: minor (deferred): single-element loop and banker's rounding in recon_check; fetch_data no timeout/retry, stale .part on failure.
- Task 9: minor (deferred): cross-source test set-based (no per-season height pins); old 2024-25 test now redundant; null shooter names become "None" in shooter_concentration; cwd-relative fixture paths; private _read_csv_bytes import in tests.
- Task 9: minor (deferred): tie branch untested; tests import private _is_div10_scale.
- Task 10: minor (deferred): legend "Period-end heaves" should read "Period-end (≤3 s left)"; 3 pt arc unlabeled; lane/FT/rim constants not court fields; redundant "ft" label assertion; hatch branch support_limit<=25 and empty-keep LogNorm untested; overflow bin omitted silently; step=None / fmt: skip / _new_figure noise; center circle / text may exceed small y_max.
- Task 10: minor (deferred): the (ys < mid).any() assertion in the center-circle test is vacuous (the baseline satisfies it).
- Task 11: minor (deferred): band-floor logic duplicated across the script, render() and recon_check (needs a helper); rate check skipped when expected rate is None; disagreement counts printed but not asserted; bare asserts; docstring hyphen vs en-dash; legend hard-codes "≤3 s"; new legend and court hatch text untested.
- Task 11: minor (deferred), figure polish: hollow markers not in legend; the 40 ft dashed line crosses the shading label; step drop at 50 ft; court 36/40 labels on the center circle; 30/32 labels crowd; 3-pt arc unlabeled. Captions must carry the seasons, "normal play" and the 3-pt line.
- Task 12: minor (deferred): two support thresholds (200/4 seasons vs 250/5) not reconciled in text; "too little support to estimate anything" overstates; data sources not named or linked; "32-foot shots" heading for a 32-35 band; "calibrated line ... come next" implies a result; l.3 dense and comma-spliced; awkward l.17 phrasing; 1.24 PPS shown before its caveat.
- Task 12: minor (deferred): "on a play that starts in the backcourt" not listed among verified details (check against the NBA page); "does not by itself settle late-game accuracy" is a mild forward claim; "player-adjusted model coming next" vs "calibrated line and late-game solver" wording mismatch; PNA page date looks inconsistent (cited only for the 27 ft arc).

## Final review: fixed in the fix wave

- Shooter concentration grouped by player ID, with latest-season labels (was display name). Figure 3 and the draft numbers corrected.
- ShotArrays gained stable shooter_id and game_id; codes are valid only within one conversion.
- Zero-attempt bins now give NaN smoothed rates and bounds.
- sdist excludes .superpowers/.
- Ruleset validation: non-finite radius and tolerance, non-integral or bool points, zoned YAML without id (Task 3 minors).
- Null SHOT_TYPE gives null official_points (Task 4 minor). filter_valid always reports every exclusion key (Task 6 minor).
- fetch_data uses a timeout and removes a stale .part file (Task 9 minor). EDGE_EPS public (Task 9 minor).
- data_cliff_figure checks bin edges; period-end legend takes period_end_s (Task 11 minor).
- CI: uv sync --locked, read-only permissions, core-only job.
- Figure script pins every quoted number in hoopopt_post_numbers.json and checks with explicit raises (Task 11 minor).
- Draft: support wording (34 ft support, 33 ft farthest line), Figure 1 selection caveat, sources named and linked, heave definition, heading, 1.25 points per shot (Task 12 minors).

## Final review: still open

- Preregistration R1 details: Ruling 20, first task of Plan 2.
- Draft: the five-season 236 at 34 ft sits one paragraph above the 200-attempt training rule; both are labeled.
- Draft: "a stricter cut than the league's 36 ft" compares distance only; the league rule also limits quarters and backcourt starts.
- Figure 3 title rounds 44.6% to 45%.
- fetch_data main() has no repo-level test.
- Bootstrap: a shooter-cluster sensitivity run may be worth preregistering (game clusters roughly equal binomial bounds at 32-35 ft).
- Clock rounding: whether SECONDS_REMAINING is floored, which would make the 3 s cut mean under 4 s, is unverified.
- Whether docs/superpowers ships when the repo goes public is John's call at release.

## Source checks for the post

- PBA, 30 of 138 (21.7%) in the first week of the four-point era: the live Inquirer page did not load, so this was checked through the Wayback Machine copy of https://sports.inquirer.net/582203/pba-low-4-point-percentage-has-some-players-shy-away-from-change (dated July 10, 2022). That copy says "30 out of 138 attempts were made from beyond the 27-foot distance for 21.7 percent" in "the first week". Recheck the live page before publishing.
- PBA 27 ft arc: the Wayback copy of https://www.pna.gov.ph/articles/1229557 confirms the arc and gives no shot counts. Its title and start date look inconsistent with the Inquirer's 2022 date, so the post cites it for the arc only.
- NBA heave rule: the NBA.com article (updated September 13, 2025) states 36 ft or more, the last 3 s of the first three quarters, a play that starts in the backcourt, and a team attempt only. It names no season.
- BIG3 (28 of 102) and Berkeley Sports Analytics (0.95 and 1.26 points per shot) are quoted from their pages and were not re-fetched during the fix rounds.
