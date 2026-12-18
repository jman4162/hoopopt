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
