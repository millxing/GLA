# Open problems after the game-state rebuild (2026-12-09)

This list is from 2026-12-09, after the rebuilt game states, situational logs and contributions for 2000-01 to 2026-27 were pushed to `NBA_Data` (commit `961932b`). The background is in `reports/PBP_GAME_STATES_REBUILD_20261209.md`.

Labels: **[verified]** = checked in the data or code. **[assumption]** = not checked yet.

**Update 2026-12-10:** the plan and the decisions for these items are in `reports/PLAN_OUTSTANDING_ISSUES_20261210.md`. Status changes are marked **Update 2026-12-10** below.

## A. Data quality (game states and contributions)

### A1. Made shots at the buzzer can be removed (4 games)
- **[verified]** Same cause as the buzzer free throws: a play at 0:00 that the feed lists after the "End of Period" row is quarantined. The free-throw fix does not cover made shots.
- Games: `0021001101` (2010-11), `0021600871` (2016-17), `0022100707` (2021-22), `0022600131` (2026-27, POR @ LAL, dunk by Williams III at the end of Q3). None of these games match the box score.
- `0022600131` matched in the old file. After the 2026-27 rebuild, the road FGM is 1 too low. The points are correct.
- **Be careful:** in `0021001101` and `0021600871` the shot comes with an "Overturn Ruling" replay row, so the basket was possibly cancelled. A fix must not count overturned shots. A possible check: count the shot only when the score on the "End of Period" row includes its points.
- Do not use actionId order to keep plays before the end row. That would also keep about 7,300 junk team rebounds and 2,200 replay rows, and many games that match now would break **[verified]**.
- After a fix, only these 4 seasons need new game states. Situational logs and contributions are small, so all seasons can be rebuilt.
- **Update 2026-12-10:** do this fix after the game-state files have left git (B1), so that the rebuild does not add to the repo history.

### A2. Very large changes in some clutch contributions
- **[verified]** Compared with the old files, one 2016-17 clutch game changed by 109.4 points. Other large changes: 77.3 (2014-15), 71.0 (2018-19), 55.0 (2019-20), 44.6 (2001-02). In total, 13,798 of 15,620 clutch games changed.
- **[assumption]** Clutch periods have only a few possessions, so a small change in the events can give a large change in the per-100 values, and each season's model is trained on the seasons before it. Not checked. Find the games with the largest changes and check that the new values are correct.

### A3. Quarter totals do not always add up to the full game
- **[verified]** In 356 games (2000-01 to 2025-26), Q1+Q2+Q3+Q4+OT does not equal the full-game box score for points, FGA, TOV, FTA or OREB. Before the rebuild: 354.
- More than before in 2017-18 (3 → 4), 2019-20 (6 → 9), 2020-21 (2 → 3), 2021-22 (6 → 7) and 2026-27 (3 → 4). Fewer than before in 2000-01, 2002-03 and 2023-24.
- Most failures are in 2000-01 (58), 2002-03 (65) and 2003-04 (135). The cause is not known.

### A4. Game states that do not match the box score
- **[verified]** 217 of 32,219 games (2000-01 to 2025-26) and 4 of 342 games in 2026-27 do not match the box score. 23 season sets report mismatches. The old files had the same problem.
- Two 2026-27 games have very large gaps, possibly missing PBP rows: `0022600265` (ATL @ OKC, about 40 rebounds and 30 assists missing for each team) and `0022601206` (MIL @ UTA, road team about 37 rebounds and 25 assists missing). **[assumption]** A new PBP fetch can repair them.

### A5. Contribution baseline drift (offense/defense split)
- See `reports/CONTRIBUTION_BASELINE_DRIFT_20261209.md`. The league average used to split each factor into offense and defense comes from the 7-season training window, not from the current season. In 2026-27 this makes, for example, Boston's Ball Handling look worse than its rank.
- Recommended first step in that report: re-center the CA and League Top Contributors values on the current season's league averages (`services/calculations.py`, no data rebuild). Not started.
- **Update 2026-12-28:** first step done in code for CA and League Top Contributors (tests: `backend/test_contribution_baseline.py`). Clutch contributions (LS top contributors) fixed on the same day (totals, not per-game averages). Still open: Game Analysis and the LLM interpretations (see `AGENTS.md`, Contributions).

### A6. LLM interpretations not regenerated
- **Closed (2026-12-10) [verified]:** `generate_interpretations()` in `backend/admin/cli.py` reads only `team_game_logs`, `box_score_advanced` and the standard `contributions_XXXX-XX.json`. The rebuild did not change these files. No regeneration is necessary.
- **[verified]** The garbage-filtered and clutch contributions changed for all seasons (and the 2025-26 game states on 2026-12-08), but the LLM post-game interpretations were not regenerated.
- **[assumption]** The interpretations use the standard contributions, which did not change, so the effect is probably small. Check which data the interpretations use before you regenerate.

## B. Data repo and pipeline

### B1. Size of the NBA_Data git repo
- **[verified]** `NBA_Data/.git` was 3.8 GB before this push. This push adds about 1.3 GB, because 52 game-state parquet files (up to 53 MB each) changed and git stores each one again.
- **[verified]** `AGENTS.md` says that `NBA_Data/PBPdata/` must stay git-ignored. This is not true: git tracks the game states and the raw `nbastatsv3` files. Correct the text, or change the setup.
- GitHub recommends repos smaller than about 5 GB, and each full rebuild adds about 1.3 GB more. Before the next full rebuild, decide if the game states must stay in git (for example: Git LFS, a separate storage location, or no full rebuilds).
- **Update 2026-12-10 [verified]:** `.git` is now 5.0 GB (also on GitHub). Old game-state versions are 2.9 GB of it, and most came from the first PBP import (Feb 2026). Nightly updates add almost nothing. The `AGENTS.md` text is corrected. `NBA_Data` moved out of Dropbox to `/Users/robschoen/Data/NBA_Data`.
- **Decided:** move the game-state files to GitHub Release files and stop tracking them in git (Phase A). Then rewrite the history to remove all game-state files and the old raw PBP versions (Phase B), with a backup on the OWC drive first. No full rebuilds until then.
- **Update 2026-12-10: Phase A done.** Game states are GitHub Release files (tag `game-states`), not git files. The git history stops growing from game states. Phase B (history rewrite) is next. Details: `reports/PLAN_OUTSTANDING_ISSUES_20261210.md`.
- **Closed 2026-12-10: Phase B done.** `NBA_Data` history rewritten and the GitHub repo created again: 0.4 GB (was 5.0 GB), locally and on GitHub. Backup of the old repo on the OWC drive.

### B2. The nightly push includes every changed file
- **[verified]** The nightly `commit-and-push` runs `git add .`. Do not leave unfinished files in `NBA_Data`.
- **Update 2026-12-10 [verified]:** this already happened. 8 backup files (`*_pre_*.parquet` in `PBPdata/nbastatsv3/`) are tracked and pushed. Planned with Phase A: stop tracking them, ignore `*_pre_*`, and replace `git add .` with a list of known folders.
- **Fixed 2026-12-10:** `commit-and-push` adds only the pipeline folders (`NBA_DATA_COMMIT_PATHS` in `backend/admin/cli.py`) and lists other changes without committing them. The 8 backups and `.DS_Store` are no longer tracked; `PBPdata/**/*_pre_*.parquet` is git-ignored (NBA_Data `4c4a207`).

### B2a. Nightly update reorders rows (small)
- **[verified 2026-12-10]** On a night with no games, the 6am run committed 20 changed CSV files (`team_game_logs`, `box_score_advanced` and their situational versions for 2026-27). The values did not change. Only the order of games on the same date changed, so the sort is not stable. Git stores this in a few bytes, but it makes commits with no real change. Fix: sort by `game_date` and then `game_id` before writing.

### B3. Smaller 2025-26 PBP problems (from 2026-12-07)
- 53 standard-format 2025-26 games have `actionType` = null (not `''`) on steal and block rows.
- `PBPdata/api_pbpv3/regular/api_pbpv3_2025.csv` still has 796 CDN-format games (fallback source only).
- `gameId` is int64 in the 2000-2022 PBP files and a string in 2023 and later.

### B4. 2012-13 date format
- See `Issues.md`: `team_game_logs_2012-13.csv` uses `MM/DD/YY` dates. Other files use ISO dates. The site works now, but strict date parsing would break.

## C. Code and other work

### C1. GLA changes that are not committed
- **[verified]** These GLA files have changes that are not committed: `backend/admin/cli.py` (includes the CDN-format repair of 2026-12-07 that the nightly update uses), `backend/config.py`, `backend/services/llm.py`, `backend/test_data_paths.py`, `README.md` and `GLA Data Inventory.md`. Many new files are also not committed: xRAPM, player bios, their tests, `test_pbp_cdn_repair.py`, research scripts and reports.
- The nightly update runs from the working folder, so it uses these changes now. They are not on GitHub, so they are not backed up there.
- **Update 2026-12-10: done.** Committed and pushed in `d043adc5` to `42d4d028` (CDN repair, player bios, `NBA_Data` move and rebuild scripts, LLM prompt, xRAPM, reports and research). Render deployed without errors. Left out on purpose (public repo): `promo/`, `outputs/`, `reports/REDDIT_POST_IDEAS_20261209.md`, the two Celtics reports. (2026-12-11: these 4 drafts moved to the git-ignored `drafts/` folder; `outputs/` and `promo/` are git-ignored.)

### C2. xRAPM
- No valid outputs exist. The ratings are spread about 18% too wide (cause unknown). 8 games are excluded from training. See `AGENTS.md`.
- **Update 2026-12-10:** `backend/admin/xrapm/`, its tests and `research/xrapm_v2/` are now committed (`1eeedbf6`).

### C3. Celtics turnovers report
- On 2026-12-07, the fact-check found 3 number errors in `drafts/celtics_defensive_turnovers_2026-12-05.html`. A newer file `drafts/celtics_defensive_turnovers_2026-12-08.html` exists. **[assumption]** It possibly contains the corrections. Not checked.

## D. Cleanup

- `/Users/robschoen/gla_rebuild/` contains the staging folders (`NBA_Data_stage`, `run_2026-27/NBA_Data_stage`), the run 1 report (`run1_20261208/`) and a backup of the old game states (`backup_game_states_pre_install_20261209/`). The old game states are also in the `NBA_Data` git history, so the backup is not necessary. The folders are APFS clones, so they use less disk space than `du` shows. Delete them when you no longer need them.
- **Update 2026-12-10:** `run_rebuild.py` and `compare.py` are now in `backend/admin/scripts/rebuild/`. Delete the folder after the A1 fix.
- **Update 2026-12-10, more local folders (not in git):** `PBPdata/nbastatsv3_csv_archive` (2.2 GB, old CSV copies of the raw PBP): check against the parquet files, then delete. `PBPdata/cdnnba` (1.0 GB): move to the OWC drive. `PBPdata/winprob_base` (1.0 GB, can be rebuilt): delete. Do this after a successful nightly run with the new path.
- **Done 2026-12-10:** all 3 folders removed; `cdnnba` is on the OWC drive (`NBA_Data_archive/PBPdata/cdnnba`). Details: `reports/PLAN_OUTSTANDING_ISSUES_20261210.md`.
