# Data sources

hoopopt reads two public mirrors of NBA.com data. Raw files are never
redistributed in this repository; `data/` is gitignored.

## nba_data (shufinskiy)

- Repository: https://github.com/shufinskiy/nba_data
- Pinned commit: `46488f0f8e1cab58fc1256511ea808166a443a15`
- License: Apache-2.0 for the repository.
- Files used: `shotdetail` (shots) for 2020-21 to 2025-26, and `pbpstats` (possessions) and
  `nbastats` (play-by-play events) for 2020-21 to 2024-25. The ten possession and event files
  total 115 MB.

### Possessions and events

`hoopopt.data.possessions` reads both kinds of file. `pbpstats` has one row per event of a
possession, with the possession's start and end clock, the defense (`OPPONENT`), the score
difference at the start, its turnovers and a text list of its events. Game, period, defense,
start and end identify a possession. `nbastats` has one row per play-by-play event, with its
type, clock, players, a description for the home or the visiting side, and the score after
each score change, written "visitor - home".

Two facts about the layout, measured on the first-quarter rows of all five seasons:

- `STARTSCOREDIFFERENTIAL` is the offense's score minus the defense's. It equals a score that
  stood during the possession's first second in at least 99.8% of possessions in every season.
- The file order of `nbastats` never runs the clock backward. `EVENTNUM` order does, 749 to 920
  times in a season's first quarters.

Irregularities in the files:

- `pbpstats_2023` has no rows for games 0022301177 and 0022301195. `nbastats_2023` and
  `shotdetail_2023` have both.
- Five possession keys hold two different records: two in 2021-22, one in 2022-23 and two in
  2023-24. Each of the five starts and ends in the same second. In game 0022100336, Q1, 488 s, the
  records are two possessions of one team, each ending in a turnover. `read_possessions` keeps one
  possession per key, takes the record listed first and gives the number of records in `records`.
  It raises an error if a possession longer than 0 s has two records; none does.
- `pbpstats` groups a period's possessions by defense and lists nearly all of them from the last to
  the first, so its file order is not time order.
- `nbastats` repeats 104 rows in full, event number included (74 of them in 2020-21).
  `read_events` keeps one of each.
- `nbastats` writes missing text as `""` in 2020-21 and 2021-22 and leaves it bare in later files.
- The score changes on 16 of the 1,603 first-quarter replay rows (type 18). In some of them the
  make is listed after the replay, so the score before that make already includes it.

## NBA_Shots_04_25 (DomSamangy)

- Repository: https://github.com/DomSamangy/NBA_Shots_04_25
- Pinned commit: `69e63559bc17393312ad258c11f93d78be002079`
- License: the repository has no license file.

## Terms

Both repositories mirror NBA.com stats data. NBA.com's terms of use are separate from
either repository's license and apply to the underlying data.

## Clock

Both sources record the game clock in whole seconds and drop the fraction. The `cdnnba`
play-by-play files in nba_data keep tenths of a second in the last minute of a period. Over
2020-21 to 2024-25, 87,905 of 87,907 matched shots with a fractional clock were rounded down
in the shot data. A recorded 3 s therefore means 3.0 to 3.9 s, and the `period_end` flag
(recorded clock of 3 s or less) means under 4.0 s. The two exceptions change no flag.

## Known cross-source differences

The two sources hold the same NBA.com rows, with these exceptions found while reproducing
the recon tabulation (`experiments/multi_point/recon_check.py`):

- Game 0022401194, Q4, 117 s left, player 1642285 (2024-25). nba_data has the shot at about
  27.0 ft as a 3PT. NBA_Shots_04_25 has it at about 22.9 ft as a 2PT. Both distances are
  under 28 ft, so no band from 28 ft out changes. No other season disagrees in the 28-31,
  32-35, 36-39 or 40+ ft bands.
- NBA_2021_Shots.csv.zip and NBA_2022_Shots.csv.zip store LOC_X as feet divided by 10,
  with the same sign as nba_data's LOC_X, and LOC_Y as baseline-feet divided by 10 plus
  5.25. The other three files store feet with x mirrored. The adapter picks the scale per file by which reading
  reproduces the SHOT_DISTANCE column. SHOT_DISTANCE cannot show the sign of x, so the
  cross-source test against nba_data fixes it.
- NBA_2021 gives the first five games of 2020-21 (873 rows) the same GAME_ID, 22000000.
  Their coordinates, times and shooters match nba_data once game_id is ignored. Clustering
  by game_id would put them in one cluster.
- 2022-23: NBA_Shots_04_25 has 217,220 rows and nba_data has 217,218. The two extra rows
  are in game 0022201222, Q1, at 49 s (player 1630225, 1.6 ft, Running Dunk Shot, miss) and
  106 s (player 1630224, 20.9 ft, Jump Shot, miss). nba_data has no row with those keys, and
  the two rows are not duplicates of each other. Both are under 28 ft, so no 28+ ft band
  changes.
- 2023-24: game 0022301118, Q1, 596 s, player 1630573. nba_data has the shot at (21.9, 5.0), 22.5
  ft out, and NBA_Shots_04_25 at (22.3, 0.2), 22.3 ft out. Both are under 28 ft.

Every other row in 2020-21 to 2024-25 agrees on game, period, time, shooter, outcome,
points and coordinates rounded to 0.1 ft. `test_sources_agree_for_every_overlapping_season`
pins this list and fails on any new difference.

## Checksums

SHA-256 checksums for every pinned file live in `hoopopt.data.provenance.PINNED_FILES`.
