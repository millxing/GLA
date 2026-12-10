> Update 2026-11-08: the code repair is implemented, with regression tests and
> a 26-season scoreboard audit. See `XRAPM_PIPELINE.md` and
> `reports/xrapm_scoring_audit_20261108.json`. Two source-score discrepancies
> remain excluded from training. Full historical model and rolling-snapshot
> regeneration is still outstanding. The report below describes the original
> failure; its “not fixed” statement is historical.

# xRAPM points corruption: two bugs in how stint points are built

Handoff for an agent to fix. Found 2026-11-08 while building the v2 prototype in `research/xrapm_v2/` (see its `README.md`). Read `XRAPM_PIPELINE.md` for pipeline context. Lineup reconstruction (`lineups.py`) is being fixed by a different agent, so keep your changes to `canonical.py`, `possessions.py`, `stints.py` and the training target code to avoid conflicts.

## Summary

Every xRAPM/RAPM model in `backend/admin/xrapm/` is trained on "points scored by each team during each stint". Those points are wrong:

- Parsed points per game are about 6-25 below the official total in every season before 2024-25.
- Even where the total is right (2024-25), about 19% of parsed points are credited to the wrong team.
- Parsed game margins correlate only 0.3-0.6 with the official margin. Rebuilt from the scoreboard they match 99.6-100% of games exactly.

Effect on results: a RAPM trained on the old points explains about 3-6% of true held-out game-margin variance. Trained on corrected points it explains about 19%. All validation numbers in `XRAPM_PIPELINE.md` (RMSE ties, "accepted: true", player ranges, correlations) were measured on the corrupted target and should be discarded.

## Is it fixed? Could it recur?

**Not fixed.** `backend/admin/xrapm/` is entirely untracked in git and nothing has been changed. Both bugs are still in the code.

**Scope today.** The xRAPM pipeline is not in the nightly update (`update_and_push.sh` doesn't call it) and no website page reads xRAPM output, so the site is not affected. Existing website "game runs" logic has its own, separate possession code and does not share these functions.

**It will recur** in any future xRAPM run until fixed:

- Bug 1 hits every season whose PBP comes from the `nbastatsv3` source (all seasons through 2023-24).
- Bug 2 hits every season, including 2024-25 and 2025-26.
- The synthetic unit tests in `backend/test_xrapm_pipeline.py` pass because they don't check scoring against real games. Nothing in the pipeline compares parsed points to official scores, which is why this went unnoticed.

## Bug 1: made three-pointers are recorded as 2 points

Where: `backend/admin/xrapm/canonical.py`, `build_pbp_events`, about lines 126-134.

```python
is_field_goal = event_type.isin(["2pt", "3pt", "made shot"])
expected_points = ... shot_value.where(shot_value > 0, np.where(event_type.eq("3pt"), 3, 2))
...
points_scored = np.minimum(points_scored, expected_points)
```

In the `nbastatsv3` source, made field goals have `actionType = "made shot"` and no usable `shotValue`. The code then assumes 2 points for every made shot and caps the scoreboard change at 2. Every three-pointer therefore loses a point.

Evidence (rows of "made shot" events: scoreboard change vs recorded `points_scored`):

| Season | Made FG with scoreboard +3 | Recorded as 3 | Recorded as 2 |
|---|---|---|---|
| 2005-06 | 14,077 | 0 | 14,077 |
| 2022-23 | 30,318 | 0 | 30,318 |
| 2024-25 (different source) | 33,293 | 33,253 | 40 |

That accounts for the per-game shortfall: event-level points per game versus true total were 182.5 vs 194.0 (2005-06) and 204.5 vs 229.4 (2022-23), roughly twice the number of made threes. 2024-25 is exact (227.4 vs 227.6).

## Bug 2: possessions are credited to the wrong team

Where: `backend/admin/xrapm/possessions.py`, `parse_game_possessions`, about lines 210-213 and 257-262 (the foul branch), with the team taken at line 148 (`offense = _team_id(row)`).

A new possession is started by the first field goal, free throw, turnover or **foul** event, and the offense is set to the team on that event. A foul event is logged against the team that committed the foul, which is the **defense**. The free throws that follow (taken by the other team) then add their points to a possession labelled as the fouling team's offense.

Evidence from 2024-25, where event-level points are exact: over the first 60 games, 19.0% of parsed points were on possessions whose offense team did not score in the possession's time window. 76% of those possessions began with a foul event (1,079 of 1,419). The rest were not diagnosed (some may be an artefact of the check, which used time windows with ties at identical clock seconds).

`stints.py` then assigns points to home or away using `offense_team_id`, so the error flows straight into the stint target. The joint offense/defense model, which fits possession rows directly, inherits the same error.

## Related finding (separate from the bugs): target units

`design_matrix.py` and `build_total_rapm_matrix` divide the margin by combined possessions of both teams: `(home_poss + away_poss)`. Standard RAPM is per 100 team possessions (divide by the average of the two). Ratings therefore come out about half the usual scale. Weights should use the same team-possession measure.

## Recommended fix

Simplest and most robust: stop deriving points from parsed possessions. Compute stint points directly from the scoreboard.

1. For each game, sort PBP events by elapsed time then event number. Take the cumulative maximum of `score_home` and `score_away`.
2. A stint's `points_home` / `points_away` is the scoreboard at its end minus the scoreboard at its start (score after all events with elapsed time strictly before the boundary; use the final score for the last stint).
3. For weights, scale parsed possession counts per team-game to the official possessions in `box_score_advanced` (parsed counts run about 5% high), or use stint seconds times the game's official pace. Both gave nearly the same results.
4. Keep `points_scored` on possession rows only if the offense/defense model still needs it. If so, also fix Bug 2 (do not let a foul event set the offense; set it from the next field goal, free throw or turnover, or from the team that has the ball) and Bug 1 (assign 3 points when the description or scoreboard shows a three).

A working reference implementation of steps 1-3 is `research/xrapm_v2/rescore.py` (it also prints the verification table below).

## Checks to add so this can't silently recur

1. For every game, assert that the sum of stint points per team equals the official final score from `team_game_logs` or the box score. Fail the build, or at least log loudly, above a small tolerance. The reference implementation matched exactly in 99.6-100% of games per season.
2. Add a regression test on one real game from the older source (with threes) and one from `api_pbpv3`.
3. Report in the run summary: share of games matching official totals, and correlation of stint-derived margin with official margin.

## Verification of the fix (what good looks like)

`research/xrapm_v2/rescore.py` prints, for each season, the share of games where scoreboard-derived stint points exactly match official points, and the correlation of margins before and after. Targets: exact-match share at or above 0.996, margin correlation at or above 0.98 in every season (it was 0.3-0.64 with the old parser).

After the fix, regenerate stints, training and rolling snapshots for all seasons, rerun validation, and update the numbers in `XRAPM_PIPELINE.md`.
