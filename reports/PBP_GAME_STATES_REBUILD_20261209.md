# PBP game-state rebuild for past seasons (2026-12-08 to 2026-12-09)

**Status on 2026-12-09, 15:30 EST: installed and pushed.** Run 2 (with the fix) finished at 13:23. The user approved the install. The staged files and a new 2026-27 rebuild were copied into `NBA_Data` and pushed (`NBA_Data` commit `961932b`). See section 11. Open problems: `reports/OUTSTANDING_ISSUES_20261209.md`.

(The sections below were written at 07:30 EST, before run 2.)

## 1. Objective

The state builder fix of 2026-11-08 (commit `ac985c78`) puts late-numbered events back in their correct period. Example: before the fix, a Q3 turnover could move into the Q4 clutch window. Only 2025-26 regular season and later games were built with the fix. This work rebuilds all older game states and their downstream files with the fixed code:

- Game states (states, pack, index, timeline metrics): regular 2000-01 to 2024-25, playoffs 2000-01 to 2025-26.
- Situational game logs (garbage_filtered, clutch, q1-q4, ot, h1, h2): 2000-01 to 2025-26.
- Garbage-filtered and clutch contributions: 2000-01 to 2025-26.

2026-27 is not included. Rebuild its game states and contributions when the staged files are installed.

## 2. Decisions and reasons

| Decision | Reason |
|---|---|
| Build into a staging folder, not into `NBA_Data`. The user reviews before install. | The nightly `commit-and-push` runs `git add .`, so any changed file in `NBA_Data` is pushed. A review step prevents a bad rebuild from going live. |
| Game states are built with `--repo-dir` = real `NBA_Data` (read only), into a temporary folder, then copied to the staging folder. | The `pbp_source_file` paths inside the payloads stay the real `NBA_Data` paths. |
| Situational logs and contributions use `--repo-dir` = staging folder. | They must read the new game states. |
| All situational seasons first, then all contributions. | Each season's contribution model trains on the 7 seasons before it. |
| The script holds the nightly updater lock and stops at 05:30. | The 6am nightly update must not run at the same time. |
| Run 2 is a full rebuild, not only the affected seasons. | Contributions of later seasons depend on earlier seasons, so a partial rebuild is easy to get wrong. A full run takes about 90 minutes. |

## 3. Files

Outside the GLA repo (`/Users/robschoen/gla_rebuild/`):
- `run_rebuild.py`: the rebuild script. It writes `status.json`, `logs/main.log` and one log for each step.
- `compare.py`: compares the staging folder with `NBA_Data` and writes `REPORT.md` and `compare.json`.
- `NBA_Data_stage/`: the staged files (about 1.7 GB). Run 2 deletes it and builds it again.
- `run1_20261208/`: the report, status and logs of run 1.

Changed in the GLA repo (not committed):
- `backend/admin/pbp_game_states.py`: new function `_is_buzzer_player_free_throw()`, used in the "event after period end" quarantine rule.
- `backend/test_pbp_event_ordering.py`: new test `test_buzzer_technical_free_throw_after_period_end_is_counted`.
- `AGENTS.md`: status updated.
- This report.

## 4. Run 1 (2026-12-08, 23:00 to 00:25)

Run 1 used the code at commit `ac985c78`, without the free-throw fix below.

- Run time: 86 minutes, 283 steps, state "done". The lock was released. `NBA_Data` was not changed (HEAD `9130c97`, clean).
- Warnings: 25 season sets report box-score mismatches (rc=2). The old files have mismatches in the same seasons. This is a known problem.
- Game states: the same games in every season. No final score changed. 4,697 games changed their timeline. This is the expected effect of the fix.
- **Problem 1:** validation matches went from 31,996 (old) to 31,990 (new), of 32,219 games. No season improved. 6 games became worse: 0020000384, 0020200295, 0020200752, 0020400726, 0020600661, 0021300422. All 6 lose 1 or 2 free throws.
- **Problem 2:** games whose quarter totals do not add up to the full game: 354 old, 368 new. Worse in 2000-01, 2002-03, 2004-05, 2006-07, 2013-14, 2017-18, 2019-20, 2020-21 and 2021-22.
- Contributions: no non-finite values and no added or removed games. Garbage-filtered: 1,610 of 33,450 games changed. Clutch: 13,798 of 15,620 games changed, mostly by small amounts, because the training data changed.
- Situational logs: no added or removed rows.

## 5. Cause of problem 1 (verified)

In all 6 games, a player shot a free throw at 0:00 after the buzzer at the end of a quarter (usually a technical; in 0021300422 a technical and a flagrant). The play-by-play feed lists these rows after the "End of Period" row, with the correct period and clock 0:00.

Example, 0020200295 (PHX @ NJN), actionNumber order:

| actionNumber | actionId | period | clock | description |
|---|---|---|---|---|
| 116 | 126 | 1 | 0:00 | End of 1st Period |
| 117 | 127 | 2 | 12:00 | Start of 2nd Period |
| 118 | 124 | 1 | 0:00 | Kidd T.FOUL |
| 119 | 125 | 1 | 0:00 | Marbury Free Throw Technical (7 PTS) |

- **Old code:** it moved rows 118-119 into period 2. The period was wrong, but the free throw was counted.
- **New code:** the actionId neighbors (123 and 126) are both period 1, so it correctly keeps period 1. The rows sort after "End of 1st Period" (same clock, higher actionNumber). Then the quarantine rule "event_after_period_end" removes them. The free throw is not counted.
- Points stay correct, because they come from the score columns. Only FTM/FTA are low.

The quarantine rule is necessary. Most rows that it removes are junk: team rebounds after a missed buzzer shot (about 350-450 for each season in older seasons) and instant-replay rows.

## 6. Scope (verified)

A scan of all game states from 2000-01 to 2025-26 found 13 games that lose a player's free throw at 0:00 to this rule:

- 6 games new in run 1 (listed above).
- 7 games that had this problem in the old files too: 0020000972, 0020200291, 0021700377, 0022100924, 0022300195, 0022301195, and 0020500121.
- 0020500121 already matches the box score. Its removed row is "PACERS Free Throw", a team row (personId = team id) with no score. It is junk and must stay removed.

## 7. Fix (applied, not committed)

In `backend/admin/pbp_game_states.py`, the "event after period end" rule now skips a row when all of these are true:
- the action type is "free throw";
- the clock is 0:00;
- `personId` is a player (above 0, and not a team id 16106xxxxx).

All other rows after the period-end row are still quarantined.

## 8. Verification

| Check | Result |
|---|---|
| The 13 games rebuilt with the fix (scratch copy, 2026-12-09) | All 13 match the box score. Final scores are unchanged. The "PACERS Free Throw" row stays quarantined. |
| Other games touched by the fix | None. The scan in section 6 found only these 13 games, so no game that matches now can break. |
| Expected match total after run 2 | About 32,002 (old files: 31,996; run 1: 31,990). Not verified until run 2 finishes. |
| New unit test | Passes with the fix, fails without it. |
| Full backend test suite | 107 tests: 106 pass. The 1 error is `test_nba_endpoints` (a known script, not a unit test). |

## 9. Open risks

- **Problem 2 is only partly explained.** The 6 games probably cause some of the 14 extra games whose quarters do not add up. The cause of the others (in 2017-18, 2019-20 and 2021-22) is not known. Check again after run 2. (Assumption, not verified.)
- 25 season sets still have box-score mismatches that are older than this work.
- The code fix is not committed. Commit it before or with the install.
- 2026-27 game states and contributions must be rebuilt at install time.
- LLM interpretations are not regenerated by this rebuild.

## 10. Next steps

1. 12:00 EST: scheduled task starts run 2 (`run_rebuild.py`).
2. 14:00 EST: scheduled task reports the result. It checks that the 13 games match and compares with run 1.
3. The user reviews `REPORT.md`.
4. Only with the user's approval: copy the staged files into `NBA_Data`, rebuild 2026-27, commit the code fix, push `NBA_Data`, and clear the site cache.

## 11. Run 2 and install (2026-12-09)

Run 2 ran 12:00 to 13:23 (84 minutes, state "done"), with the fix of section 7.

| Check | Old files | Run 1 | Run 2 |
|---|---|---|---|
| Games that match the box score (2000-01 to 2025-26, 32,219 games) | 31,996 | 31,990 | **32,002** |
| Seasons with fewer matches than the old files | – | 5 | **0** |
| Games whose quarters do not add up to the full game | 354 | 368 | **356** |
| Season sets with mismatch warnings | – | 25 | 23 |

- All 13 buzzer free-throw games match. No game count, game list or final score changed.
- Contributions: no non-finite values, no added or removed games.

Install (15:10 EST, approved by the user):
1. Backup of the old game states: `/Users/robschoen/gla_rebuild/backup_game_states_pre_install_20261209/` (the old files are also in the `NBA_Data` git history).
2. 724 files copied from the staging folder into `NBA_Data`: game states (regular 2000-01 to 2024-25, playoffs 2000-01 to 2025-26), situational logs (9 scopes, 2000-01 to 2025-26) and garbage/clutch contributions (2000-01 to 2025-26).
3. 2026-27 rebuilt with the same script (`run_rebuild.py --root /Users/robschoen/gla_rebuild/run_2026-27 --regular 2026-27 --playoffs "" --downstream 2026-27`) and installed. Result: 342 games, the same games, no final score changed, 67 timelines changed. Matches: 339 → 338. The lost match is `0022600131`: a made dunk at the end of Q3 is quarantined (same cause as the free throws, but the fix covers only free throws). See `OUTSTANDING_ISSUES_20261209.md`, item A1.
4. `NBA_Data` commit `961932b`, pushed. Site cache cleared after the files were on GitHub raw.
