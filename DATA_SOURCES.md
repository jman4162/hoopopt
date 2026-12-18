# Data sources

hoopopt reads two public mirrors of NBA.com shot-detail data. Raw files are never
redistributed in this repository; `data/` is gitignored.

## nba_data (shufinskiy)

- Repository: https://github.com/shufinskiy/nba_data
- Pinned commit: `46488f0f8e1cab58fc1256511ea808166a443a15`
- License: Apache-2.0 for the repository.

## NBA_Shots_04_25 (DomSamangy)

- Repository: https://github.com/DomSamangy/NBA_Shots_04_25
- Pinned commit: `69e63559bc17393312ad258c11f93d78be002079`
- License: the repository has no license file.

## Terms

Both repositories mirror NBA.com stats data. NBA.com's terms of use are separate from
either repository's license and apply to the underlying data.

## Known cross-source differences

The two sources hold the same NBA.com rows, with these exceptions found while reproducing
the recon tabulation (`experiments/multi_point/recon_check.py`):

- Game 0022401194, Q4, 117 s left, player 1642285 (2024-25). nba_data has the shot at about
  27.0 ft as a 3PT. NBA_Shots_04_25 has it at about 22.9 ft as a 2PT. Both distances are
  under 28 ft, so no band from 28 ft out changes. No other season disagrees in the 28-31,
  32-35, 36-39 or 40+ ft bands.
- NBA_2021_Shots.csv.zip and NBA_2022_Shots.csv.zip store LOC_X as feet divided by 10 and
  LOC_Y as baseline-feet divided by 10 plus 5.25. The other three files store feet. The
  adapter picks the scale per file by which reading reproduces the SHOT_DISTANCE column;
  after that every row in all five files matches SHOT_DISTANCE exactly.

## Checksums

SHA-256 checksums for every pinned file live in `hoopopt.data.provenance.PINNED_FILES`.
