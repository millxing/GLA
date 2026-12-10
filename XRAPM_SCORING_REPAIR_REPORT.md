# xRAPM scoring findings and repair

Date: November 8, 2026

The xRAPM pipeline was training on incorrect scoring targets. The code now derives stint points directly from the scoreboard, fixes the identified event and possession errors, and checks training targets against official team scores. The repair passed regression tests and a historical scoreboard audit. **Full historical model retraining and rolling-snapshot regeneration remain outstanding.** Existing ratings and model-quality claims should not be treated as corrected results.

## What I found

### Older play-by-play lost points on made three-pointers

In `canonical.py`, older `nbastatsv3` field goals often have an action type of `made shot` without a usable shot value. The parser assumed two points and capped the scoreboard increment at two. A made three-pointer therefore lost one point.

A regression using the complete 2005–06 game `0020500001` reproduced this: the parser recorded 215 combined points against an official total of 225.

### Fouls could assign the offense to the defending team

In `possessions.py`, a foul could start a possession using the team that committed it. For a defensive foul, that assigned the possession to the defense. The subsequent free throws were then credited to the wrong offense. This affected both possession-level offense/defense training and the old possession-derived stint points.

A minimal regression reproduced a free throw for team 1 being credited to team 2 after team 2 committed the foul.

### Total RAPM used the wrong possession units

The total RAPM matrix divided point margin by combined home and away possessions. Standard points per 100 team possessions uses the average of those counts. Both the target and its weight needed to use that average. The old target was approximately half the intended scale.

### Event ordering and source scoreboard orientation also mattered

Some corrected actions have action numbers that do not follow game-clock order and carry stale scoreboard snapshots. Computing deltas in action-number order can count score changes incorrectly.

The historical audit also found games whose source scoreboard home/away labels were reversed relative to the official team logs. Scoring-team IDs provide evidence for correcting those labels. Swapping scores solely because the final score appears reversed would be too weak a check.

Integration testing exposed another boundary issue: a lineup event ordinal of `-1` means the start of that period. Treating it as the start of the game repeats earlier scoring in later periods.

## What I fixed

### Canonical event scoring

In [canonical.py](backend/admin/xrapm/canonical.py):

- Order events by elapsed game time and event number before deriving scoring deltas.
- Use cumulative maximum scoreboards to avoid treating stale lower snapshots as new scoring when the score returns to its prior level.
- Recognize three-pointers from shot value, event type, description, or a three-point scoreboard increment.
- Detect reversed source sides from scoring-team evidence. A swap requires at least 10 supporting scoring events and at least 90% agreement among identifiable scoring events.
- Carry official home and away final scores from team logs into the canonical games table.

### Possession ownership

In [possessions.py](backend/admin/xrapm/possessions.py), fouls no longer establish the offense. A field goal, free throw, or turnover establishes it. A new attacking team or a later-period attacking event closes a lingering possession. Pending defensive-foul information is preserved for the next possession without using the fouling team as the offense.

### Stint scoring and possession weights

In [stints.py](backend/admin/xrapm/stints.py), stint points now come from scoreboard differences rather than sums of parsed possession points.

When lineup event ordinals are available, they resolve scoring around substitutions at identical clock times. Older lineup caches use the score strictly before each time boundary. Period-start sentinels and final-buzzer scoring are handled explicitly.

Invalid-lineup segments retain their points for game-score reconciliation. The training matrix still excludes invalid lineups. This keeps lineup problems from silently erasing points before the scoring audit.

When positive official advanced-box possessions are available, parsed stint possession counts are scaled separately for each team to those totals. If a team has no parsed possessions, duration distributes its official total. No `0.44` possession approximation was introduced.

### Training units and safeguards

In [design_matrix.py](backend/admin/xrapm/design_matrix.py), the total RAPM target is now:

```text
team_possessions = (home_possessions + away_possessions) / 2
margin_per_100 = (points_home - points_away) * 100 / team_possessions
weight = team_possessions
```

In [pipeline.py](backend/admin/xrapm/pipeline.py), builds compare stint totals and possession-team totals separately with official scores. Each target gets a `scoring_valid` flag, and the corresponding matrix excludes games that fail reconciliation.

Build metadata records exact-score match share, margin correlation, and mismatched game IDs. A build fails below 99.6% exact matches or, when correlation is defined, below 0.98 margin correlation. Range-build summaries include the scoring-quality results.

Scoring version `2` guards reject stale stint and possession intermediates, old model artifacts at export, and old rolling snapshots at game prediction. Changing the source code does not repair previously generated files.

## What I verified

The focused scoring, pipeline, lineup, and data-path suite passed: **59 tests** at the end of the repair. Coverage includes complete real games from `nbastatsv3` in 2005–06 and `api_pbpv3` in 2025–26, three-pointers, foul ownership, same-clock substitutions, period boundaries, final-buzzer points, reversed scoreboard sides, stale-cache rejection, and exclusion of unreconciled targets.

```bash
/opt/miniconda3/envs/gla_admin/bin/python -m unittest \
  backend/test_xrapm_scoring.py \
  backend/test_xrapm_pipeline.py \
  backend/test_xrapm_lineups.py \
  backend/test_data_paths.py -q
```

Compilation checks passed. Three-game base builds for each source format, model training, one rolling snapshot, and the validation command completed under `/tmp/gla_xrapm_scoring_fix_smoke`. The tiny validation dataset did not accept xRAPM. These runs verify integration; they do not establish predictive performance.

The historical scoreboard audit covered **31,257 cached games across 26 seasons**, from 2000–01 through 2025–26. Applying the repaired scoreboard scorer matched both official team scores in 31,255 games. Every season passed the configured scoring-fidelity thresholds.

Two discrepancies remain:

- `0020300778`, 2003–04: scoreboard-derived home/away totals were 120–101; official totals were 120–98.
- `0022500029`, 2025–26: scoreboard-derived totals were 114–148; official totals were 115–148.

Their source-level causes remain unresolved. The new reconciliation checks exclude a discrepant game's affected target when rebuilding; the audit did not modify historical caches or fabricate missing scoring events.

The audit used existing cached events and stint boundaries. It was a full historical scoreboard check, **not** a full rebuild of possessions, lineups, models, or snapshots.

Evidence and reusable audit code:

- [Historical audit results](reports/xrapm_scoring_audit_20261108.json)
- [Audit command implementation](backend/admin/xrapm/audit_scoring.py)
- [Scoring regression tests](backend/test_xrapm_scoring.py)

## What I recommend

1. **Complete the separate lineup repair before the expensive historical rebuild.** Scoring is now independent of possession ownership, but player attribution still depends on correct lineups. Rebuilding twice would waste time.
2. **Regenerate every season in a new output root.** Rebuild canonical events, lineups, possessions, and stints with `--stage all --overwrite`. Check each season's scoring metadata before training. The shared scoring and unit changes affect all seasons.
3. **Retrain season models, regenerate rolling snapshots, and rerun validation.** Existing outputs trained on corrupted targets remain invalid. The command reference is in [XRAPM_PIPELINE.md](XRAPM_PIPELINE.md).
4. **Revisit regularization after regeneration.** Correcting both target scale and weights changes the meaning of the existing ridge settings. Treat the old penalties as starting values, not validated choices.
5. **Investigate the two source-score discrepancies separately.** Keep affected targets excluded until the underlying events or official-score inputs can be reconciled. A forced final-total adjustment would hide uncertainty about which stint should receive the points.
6. **Evaluate the joint offense/defense model separately.** The historical audit validates scoreboard-derived stint totals. Full-season possession reconciliation and renewed model validation are still needed before trusting offensive and defensive ratings. Matching game totals also does not prove every event or stint is attributed correctly.
7. **Commit the implementation, fixtures, and regression tests once the concurrent repairs are reconciled.** The xRAPM package was untracked when this work began. A local fix needs version control to become reproducible elsewhere.

The website was not changed. This repair did not add xRAPM to the nightly updater or publish new ratings. The prior historical acceptance, RMSE, correlations, player ranges, and game-prediction claims were withdrawn from the pipeline documentation pending regeneration and validation.
