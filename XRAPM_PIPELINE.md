# xRAPM Pipeline

## Scoring repair status (2026-11-08)

The old training target was corrupted. Historical model acceptance, RMSE,
correlations, player ranges, and game-prediction results have been withdrawn.
They do not establish model quality. No full retraining or rolling-model
validation has been completed with the repaired pipeline yet.

Scoring version `2` repairs older-source three-pointers and possession ownership
at fouls. Stint points now come directly from cumulative scoreboards, independent
of possession attribution and lineup validity. Event ordinals resolve same-clock
substitutions; older lineup caches use strict time boundaries. Period starts and
final-buzzer events are included exactly once. Source home/away labels are
checked against scoring-team IDs to detect reversed source sides.

Per-team parsed stint possession counts are scaled to actual advanced-box
possessions. Total RAPM targets and weights use **average team possessions**,
not combined possessions. Games whose targets do not reconcile to official
team-log scores are excluded from the corresponding matrix. Base metadata logs
exact-score match share, margin correlation, and mismatched game IDs. A build
fails below 99.6% exact matches or 0.98 margin correlation. Stale intermediate,
model-export, and rolling-prediction inputs are rejected by version guards.

Regression tests include complete NBA games from `nbastatsv3` (2005-06) and
`api_pbpv3` (2025-26). The complete historical scoreboard audit is recorded in
[the scoring audit](reports/xrapm_scoring_audit_20261108.json). This audit checks
target fidelity, not predictive model quality. The audit covered 31,257 games;
only `0020300778` (2003-04) and `0022500029` (2025-26) failed official score
reconciliation. Both seasons still pass the configured fidelity thresholds.
These source-score discrepancies remain quarantined rather than patched with
unsupported event points.

Verification: the focused scoring, pipeline, lineup, and data-path tests pass.
Three-game builds for each source, model training, one rolling snapshot, and
the validation command completed in `/tmp/gla_xrapm_scoring_fix_smoke`. That
small dataset tests integration only and supplies no model-quality claim.

Rebuild all base seasons with `--stage all --overwrite`, then train the range,
rebuild rolling snapshots, and validate. Use a new output root so old model
outputs remain clearly separate. Do not interpret historical files as corrected
merely because the code has changed. The lineup reconstruction repair is a
separate change.

## Code Locations

Main package:

```text
backend/admin/xrapm/
```

Files:

```text
__init__.py       package exports
paths.py          output path helpers
loaders.py        NBA_Data loaders
canonical.py      canonical games/players/PBP/box tables
lineups.py        lineup reconstruction from starters/substitution events
possessions.py    possession parser
stints.py         possession-to-stint aggregation
design_matrix.py  sparse RAPM matrices
features.py       player box/prior features
models.py         ridge, prior-centered ridge, box-prior model
validation.py     RMSE/correlation-style model comparison and acceptance gate
reporting.py      player-season output formatting
pipeline.py       build/train/validate/export orchestration
```

CLI integration:

```text
backend/admin/cli.py
```

Tests:

```text
backend/test_xrapm_pipeline.py
```

## CLI Commands

All commands are run from the GLA repo root. The canonical admin Python used during implementation was:

```text
/opt/miniconda3/envs/gla_admin/bin/python
```

Build one season:

```bash
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py \
  --repo-dir /Users/robschoen/Data/NBA_Data \
  build-xrapm-base \
  --season 2025-26 \
  --phase regular \
  --stage all \
  --overwrite
```

Build a range:

```bash
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py \
  --repo-dir /Users/robschoen/Data/NBA_Data \
  build-xrapm-range \
  --start-season 2000-01 \
  --end-season 2025-26 \
  --phase regular \
  --stage all \
  --overwrite
```

Train one season:

```bash
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py \
  --repo-dir /Users/robschoen/Data/NBA_Data \
  train-xrapm \
  --target-season 2025-26 \
  --phase regular \
  --overwrite
```

Train a range:

```bash
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py \
  --repo-dir /Users/robschoen/Data/NBA_Data \
  train-xrapm-range \
  --start-season 2000-01 \
  --end-season 2025-26 \
  --phase regular \
  --overwrite
```

Build rolling/as-of snapshots:

```bash
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py \
  --repo-dir /Users/robschoen/Data/NBA_Data \
  build-rolling-xrapm \
  --target-season 2025-26 \
  --phase regular \
  --as-of-date 2026-01-15 \
  --overwrite
```

Build weekly snapshots for a season:

```bash
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py \
  --repo-dir /Users/robschoen/Data/NBA_Data \
  build-rolling-xrapm \
  --target-season 2025-26 \
  --phase regular \
  --snapshot-frequency weekly \
  --overwrite
```

Available rolling cadences:

```text
weekly
game-days
month-start
```

Use `--max-snapshots N` for smoke runs.

Predict game margins from rolling snapshots:

```bash
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py \
  --repo-dir /Users/robschoen/Data/NBA_Data \
  predict-rolling-xrapm-games \
  --target-season 2025-26 \
  --phase regular \
  --min-prior-team-games 3 \
  --overwrite
```

Validate:

```bash
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py \
  --repo-dir /Users/robschoen/Data/NBA_Data \
  validate-xrapm \
  --start-season 2001-02 \
  --end-season 2025-26 \
  --phase regular \
  --overwrite
```

Export one season from a trained artifact:

```bash
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py \
  --repo-dir /Users/robschoen/Data/NBA_Data \
  export-xrapm \
  --season 2025-26 \
  --as-of-date 2026-02-07 \
  --overwrite
```

Use `--output-root /tmp/somewhere` for test/proof runs. Without `--output-root`, outputs go under:

```text
/Users/robschoen/Data/NBA_Data/models/xrapm/
```

## Output Layout

For an output root such as `/tmp/gla_xrapm_full_clean`:

```text
artifacts/
  base_metadata_YYYY-YY.json
  xrapm_model_YYYY-YY.json

intermediate/
  games/regular/YYYY-YY.parquet
  players/regular/YYYY-YY.parquet
  pbp_events/regular/YYYY-YY.parquet
  box_player_game/regular/YYYY-YY.parquet
  box_team_game/regular/YYYY-YY.parquet
  lineups/regular/YYYY-YY.parquet
  possessions/regular/YYYY-YY.parquet
  stints/regular/YYYY-YY.parquet

outputs/
  xrapm_player_seasons.parquet
  xrapm_rolling_player_snapshots.parquet
  xrapm_game_predictions_YYYY-YY.parquet

reports/
  range_build_summary.json
  range_train_summary.json
  rolling_snapshot_summary_YYYY-YY.json
  game_prediction_summary_YYYY-YY.json
  rolling_validation.csv
  rolling_predictions.parquet
  model_selection.json
```

The full proof output was about `328 MB`, with `rolling_predictions.parquet` about `27 MB`.

## Intermediate Tables

`games`

One row per game after phase filtering. Important columns:

```text
game_id, season, game_date, home_team_id, away_team_id,
home_team, away_team, is_playoffs, neutral_site_flag, game_type
```

`players`

Player bio table. Important columns:

```text
player_id, player_name, birthdate, height_inches, weight_lbs
```

`pbp_events`

Canonical play-by-play events. Important columns:

```text
game_id, event_number, period, clock, event_type, team_id,
player_id, player2_id, player3_id, points_scored,
score_home, score_away, description
```

Important scoring fix: do not trust `pointsTotal` as event points in NBA Stats V3 play-by-play. It can be player cumulative points. The pipeline orders events chronologically, derives `points_scored` from monotone scoreboard deltas, recognizes three-pointers from event type, description, shot value or a three-point scoreboard increment, and caps field goals at three and free throws at one.

`box_player_game`

Player game box-score table. Important columns:

```text
game_id, player_id, player_name, team_id, starter_flag, minutes,
points, fgm, fga, fg3m, fg3a, ftm, fta, orb, drb, trb,
ast, stl, blk, tov, pf, plus_minus, game_date, season
```

`box_team_game`

Team game box-score table plus available advanced possessions/minutes.

`lineups`

Continuous lineup segments reconstructed from starters and substitutions. Important columns:

```text
game_id, season, period, start_elapsed, end_elapsed,
home_team_id, away_team_id, home_players, away_players,
valid_lineup
```

`valid_lineup` is true when both sides have five players. Invalid segments are retained but excluded from RAPM matrix rows.

`possessions`

Parsed possessions with lineup context. Important columns:

```text
game_id, possession_id, season, period,
start_elapsed, end_elapsed,
offense_team_id, defense_team_id,
offense_players, defense_players,
points_scored,
turnover_flag, shooting_foul_flag, non_shooting_foul_flag,
offensive_rebound_flag, defensive_rebound_flag,
fta, fga2, fga3, fgm2, fgm3, orb, tov,
home_flag, score_margin_start_from_offense_pov, garbage_time_flag
```

`stints`

Aggregation of possessions over lineup segments. This is the main RAPM training table. Important columns:

```text
game_id, season, period, start_elapsed, end_elapsed,
home_players, away_players,
home_possessions, away_possessions,
points_home, points_away,
valid_lineup
```

The target for total RAPM is:

```text
(points_home - points_away) * 100 / ((home_possessions + away_possessions) / 2)
```

Weights are average team possessions in the stint. Invalid scoring games and invalid lineups are excluded during matrix construction.

## Model Definitions

`classic_rapm`

Classic ridge RAPM using only stint outcomes and lineup design matrix:

```text
sum(home player coefficients) - sum(away player coefficients)
```

In player-season output this is named:

```text
raw_RAPM
```

`previous_season_baseline`

Validation baseline using previous season classic RAPM coefficients to predict the target season. This is a persistence/stability baseline.

`box_only_prior`

Prior model trained from historical box/player features to historical classic RAPM targets. It uses only prior information when predicting the target season. In player-season output this is:

```text
prior_RAPM
```

`xrapm`

Prior-centered ridge RAPM. The current implementation estimates offensive and defensive player effects jointly from possession-level scoring residuals, then defines total xRAPM as their sum:

```text
actual_points_per_100 - expected_points_per_100
  = sum(offensive player effects)
  - sum(defensive player effects)
  + error

xRAPM = xORAPM + xDRAPM
```

Positive `xORAPM` means the offense scores more than expected. Positive `xDRAPM` means the defense allows fewer points than expected.

The possession target currently uses league-average points per possession as the fallback expectation. If a possession table contains `expected_points_per_100` or `expected_points_scored`, the off/def matrix uses that row-specific expectation instead.

The pipeline still fits one-column stint xRAPM as a comparison/reference model and writes it to the model artifact as:

```text
stint_xrapm_coefficients
```

The default base ridge penalty is:

```text
lambda = 10000.0
```

The offense/defense split is fit from possession-level offense/defense columns using a centered possession target and a stronger penalty:

```text
offdef_lambda = 10 * lambda
```

Older generated output from before this change used a reconciled split where `xORAPM + xDRAPM` was forced to equal a separately fitted total `xRAPM`. Regenerate model artifacts and player outputs before interpreting off/def correlations from historical files.

## Rolling/as-of xRAPM

Rolling xRAPM snapshots are designed for pregame-style use. A snapshot dated `YYYY-MM-DD` only uses:

```text
all prior seasons
+ current-season games before YYYY-MM-DD
```

It does not use games on the snapshot date or later.

The prior for current players uses current-season box features before the snapshot date when available, with previous-season features as a fallback. This gives useful ratings before a player has much current-season data, while still allowing current-season evidence to take over as it accumulates.

Output file:

```text
outputs/xrapm_rolling_player_snapshots.parquet
```

Summary file:

```text
reports/rolling_snapshot_summary_YYYY-YY.json
```

Current rolling snapshots fit the same joint possession-level off/def model used by season-end training when possession intermediates are available:

```text
split_method = joint_offdef_possession
```

If possession intermediates are missing, rolling snapshots fall back to total halves and mark rows with:

```text
split_method = total_halves_fallback
```

For game prediction, use total `xRAPM`, which is now the sum of joint offensive and defensive estimates when `split_method = joint_offdef_possession`.

Recommended first validation path for game prediction:

1. Build rolling snapshots for a recent season.
2. For each game, use the latest snapshot strictly before game date.
3. Start with ex-post game-margin prediction using actual players/minutes.
4. Then move to true pregame prediction with projected minutes, availability, home court, rest, travel, etc.

## Pregame-Style Game Predictions

Game predictions are generated by:

```text
predict-rolling-xrapm-games
```

Output file:

```text
outputs/xrapm_game_predictions_YYYY-YY.parquet
```

Summary file:

```text
reports/game_prediction_summary_YYYY-YY.json
```

The first implemented version is honest pregame data but not a full market-style forecast. For each game, it uses only:

```text
latest rolling xRAPM snapshot on or before game date
season-to-date team minutes before game date as projected rotation
season-to-date team possessions before game date as projected pace
optional fixed home-court adjustment
```

It skips games until both teams have at least `--min-prior-team-games` current-season games.

Prediction formula:

```text
team_strength_per100 =
  sum(player xRAPM * projected_minutes / 48)

predicted_margin =
  (home_strength_per100 - away_strength_per100)
  * projected_possessions / 100
  + home_court_points
```

The rotation projection is normalized to one regulation game, so season-to-date cumulative minutes do not inflate team strength.

## Player-Season Output Columns

`outputs/xrapm_player_seasons.parquet` includes one row per player-season. Important columns:

```text
season
as_of_date
player_id
xRAPM
xORAPM
xDRAPM
raw_RAPM
raw_ORAPM
raw_DRAPM
prior_RAPM
uncertainty_RAPM
xRAPM_low_95
xRAPM_high_95
reliability
minutes
possessions
percentile_xRAPM
percentile_xORAPM
percentile_xDRAPM
```

Reliability is a 0-1 sample-size score:

```text
reliability = possessions / (possessions + 2500)
```

Examples:

```text
500 possessions:   0.167
2500 possessions:  0.500
7500 possessions:  0.750
```

Intervals are first-pass approximate intervals:

```text
xRAPM_low_95  = xRAPM - 1.96 * uncertainty_RAPM
xRAPM_high_95 = xRAPM + 1.96 * uncertainty_RAPM
```

The current uncertainty estimate is possession/shrinkage based. It is useful for ranking and caution flags, but it is not yet a fully calibrated posterior interval.

## Validation

Validation writes:

```text
reports/rolling_validation.csv
reports/rolling_predictions.parquet
reports/model_selection.json
```

Acceptance rule:

1. Required baselines must be present:
   - `classic_rapm`
   - `box_only_prior`
   - `previous_season_baseline`
2. xRAPM must win at least half of validation seasons by weighted RMSE.
3. xRAPM must have the best average weighted RMSE.
4. xRAPM must beat every required baseline on average weighted RMSE.

Historical acceptance results are invalidated by the scoring corruption. Rerun validation after rebuilding every contributing season.

## Data Quality Notes

The full build succeeded with no failed seasons, but lineup validity varies by era.

Worst lineup validity seasons in the original proof run (unweighted segment-row shares, before the 2026-11-08 repair):

```text
2014-15: 88.045%
2013-14: 88.454%
2016-17: 89.528%
2017-18: 91.659%
2015-16: 91.989%
2018-19: 93.676%
2012-13: 93.815%
2011-12: 94.607%
```

Recent seasons are better:

```text
2021-22: 96.083%
2022-23: 95.663%
2023-24: 97.042%
2024-25: 98.462%
2025-26: 98.585%
```

Lineup reconstruction fixes already included:

- last-name aliases
- accent normalization
- first-initial aliases
- first two/three-letter aliases
- multi-token surname aliases
- `oe`/`o` alias variants
- period-start lineup inference
- split `SUB out:` / `SUB in:` row handling
- zero-duration temporary lineup-state suppression between same-clock split substitutions

The 2026-11-08 repair now resolves more than 99% of emitted game time in all 26 locally available regular seasons. It fixes historical aliases, uses event-constrained period reconstruction instead of arbitrary player selection, and preserves same-clock event ordering. See [repair results](reports/XRAPM_LINEUP_REPAIR_20261108.md). The old proof-run percentages above describe earlier generated outputs; they have not been relabeled as new results.

## Verification Commands

Focused test suite used after implementation:

```bash
/opt/miniconda3/envs/gla_admin/bin/python -m unittest \
  backend/test_xrapm_pipeline.py \
  backend/test_data_paths.py \
  -v
```

Add `backend/test_xrapm_scoring.py` and `backend/test_xrapm_lineups.py` to cover scoring and lineup regressions.

Compile check:

```bash
/opt/miniconda3/envs/gla_admin/bin/python -m compileall -q \
  backend/admin/xrapm \
  backend/test_xrapm_pipeline.py \
  backend/admin/cli.py
```

Last result: passed.

## Suggested Next Steps

1. Decide whether `models/xrapm/` should be committed to NBA_Data, generated in nightly admin jobs, or kept as local/cache output.
2. Use reconstruction version 2 when rebuilding existing xRAPM intermediates; the 2013-15 lineup repair is implemented and verified (see the repair report).
3. Add API endpoints if the frontend should display xRAPM.
4. Add a small model-card/report view that warns users about small predictive lift and high stint-level noise.
5. Consider alternative target aggregation to reduce one-possession stint noise, such as coarser stint merging or game/player-level validation.
