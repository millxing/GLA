# Plan for the open problems (2026-12-10)

Source: `reports/OUTSTANDING_ISSUES_20261209.md`. Item IDs (A1, B1, ...) are the same as in that file.

Labels: **[verified]** = checked on 2026-12-10 in the data or code. **[assumption]** = not checked.

## Status and decisions (2026-12-10, after discussion with the user)

- **Fact 2 below is wrong.** Measured in the git history **[verified]**: after git packs the files, each nightly version of the 2026-27 game-state file uses only about 300–900 bytes, because git stores the change. Jun – Dec 7 added about 20 MB in total. The repo growth came from the first PBP import (Feb 2026, about 2.95 GB), game-state rebuilds (Mar–May, about 0.78 GB) and the full rebuild of 2026-12-09 (about 1.33 GB).
- **Decided:** move the game-state files (parquet + timeline metrics JSON) out of git to GitHub Release files (Phase A), then rewrite the `NBA_Data` history to remove all game-state files and the old versions of the raw PBP files (Phase B). Backup on the OWC drive before the rewrite. This replaces Step 3 below.
- **Done:** `NBA_Data` moved out of Dropbox to `/Users/robschoen/Data/NBA_Data` (2026-12-10, 04:38). Paths updated in `update_and_push.sh`, `config.py` and docs. Dry run OK. The laptop does not use `NBA_Data`.
- **Done:** rebuild scripts copied to `backend/admin/scripts/rebuild/`.
- **Done (2026-12-10, after the 6am run succeeded with the new path):** local folder cleanup. `nbastatsv3_csv_archive` (2.2 GB) checked against the parquet files **[verified]**: no game is only in the CSVs, and shared games have the same row counts, except the old 2025-26 CSV, which is the broken CDN-format version (817 of 856 games). Deleted. `cdnnba` (1.0 GB) copied to `/Volumes/OWC Express 1M2 001/NBA_Data_archive/PBPdata/cdnnba` (SHA-256 checksums match), then deleted locally. `winprob_base` (1.0 GB) deleted. Internal drive free space: 49 → 53 GB.
- **Done (2026-12-10): Phase A.** All verified:
  - Release `game-states` in `millxing/NBA_Data` holds the 106 game-state files (53 `_states_*.parquet` + 53 `_timeline_metrics_*.json`, 1.37 GB). SHA-256 of every file matches the local file.
  - GLA `602e2b9a`: the website downloads these files from the release (`build_pbp_remote_url()` in `backend/config.py`). New command `publish-game-states` (`backend/admin/game_state_release.py`, tests in `test_game_state_release.py`). The nightly update publishes game states instead of the git check. `commit-and-push` adds only the pipeline folders. Render deploy OK.
  - NBA_Data `4c4a207`: git no longer tracks `PBPdata/game_states/`, the 8 `*_pre_*.parquet` backups and `.DS_Store` (they are git-ignored; the local files stay). GitHub raw now returns 404 for game-state files.
  - After a cache clear, live timelines work for 2000-01, 2012-13, 2025-26, 2026-27 and 2024-25 playoffs. `gh` works from launchd (tested with a temporary job). A dry run of the nightly script passed. Full backend tests: 115 ran, only the known `test_nba_endpoints` error.
  - Not yet tested: a real nightly run with new games (first one after the next game night).
- **Done (2026-12-10): Phase B.** All verified:
  - Backup: `git clone --mirror` of GitHub (13 refs: 6 branches, 1 tag, 6 pull-request refs) on the OWC drive: `/Volumes/OWC Express 1M2 001/NBA_Data_archive/NBA_Data_mirror_20261210.git` (4.8 GB, connectivity check OK).
  - Rewrite with `git filter-repo` 2.47.0 (installed in the session scratch folder only): removed `PBPdata/game_states/`, `.DS_Store`, and 247 old raw PBP file versions (`nbastatsv3`, `api_pbpv3`, includes the 8 `*_pre_*` backups). 3.75 GB of file data removed. Result 391 MB.
  - Checks: the newest tree is identical (same tree ID). All 568 kept commits have exactly the old files minus the removed ones. 5 commits became empty and were dropped. `git fsck` OK.
  - The 3 old Codex pull requests (March 2026) kept the old history on GitHub, and closing them would not remove them. So, with the user's decision, the user deleted the GitHub repo, and it was created again (same name, description, homepage, topics; it had no stars, forks, issues, webhooks, secrets or workflows). Pushed `main` and tag `game-states` only. The 2 `backup_2025*` branches and 3 `codex/*` branches were not pushed again (user decision; they are in the backup).
  - The release was uploaded again (106 files, SHA-256 verified). One GitHub HTTP 504 stopped the first upload; a second run finished it. `run_gh` now tries read-only GitHub requests again after a failure (3 more tries).
  - Local `NBA_Data/.git` replaced with a fresh clone: 392 MB (was 5 GB). `git status` clean. Internal drive free space: 59 GB.
  - Website after a cache clear: timelines and box scores OK for 2000-01, 2008-09, 2016-17, 2023-24, 2025-26, 2026-27, 2010-11 playoffs and 2024-25 playoffs. Scheduler paused during the work and resumed after it.
  - The NBA_Ratings GitHub Action checks out `millxing/NBA_Data` by name, so it works with the new repo.
- **Note for Phase B (done; kept for reference):** the release tag `game-states` points to an old `main` commit that contains game-state files. `git filter-repo` rewrites the tag locally. Push the rewritten tag too (`git push --force --tags`), or the old commit stays on GitHub. The release itself stays attached to the tag name. After the rewrite, check that the release files still download.
- **New order:** Step 1 (commit) → local folder cleanup → Phase A → Phase B → A1 fix and partial rebuild → A5 → investigations.

## New facts found while making this plan

1. **[verified]** `NBA_Data/.git` is now **5.0 GB** (3.73 GiB in packs + 1.23 GiB loose objects). It is at GitHub's recommended limit now, not "after the next rebuild".
2. **[verified]** The largest growth is the **nightly** update, not the full rebuilds. Each night the update writes a new `_states_2026-27_regular.parquet` (15 MB now) and `nbastatsv3_2026.parquet` (9 MB now). Git keeps a full new copy of each changed parquet file. 16 nightly commits since 2026-11-25 changed the game-state file.
   - **[assumption]** These files grow during the season to about 50 MB and 35 MB. If so, one season of nightly pushes adds roughly 5–10 GB to the repo.
3. **[verified]** The website reads game-state files from GitHub raw (`PBP_GITHUB_RAW_BASE_URL` in `backend/config.py`, used in `routers/api.py` and `services/pbp_boxscore.py`). If the game states leave git, the API needs a new place to download them from.
4. **[verified]** 8 backup parquet files are tracked in git, for example `nbastatsv3_2025_pre_cdn_refetch_20261207_114701.parquet` and `nbastatsv3_2012_pre_backfill_20260224_211540.parquet`. The nightly `git add .` pushed them (problem B2 already happened).
5. **[verified]** A6 is closed. The interpretations use only `team_game_logs`, `box_score_advanced` and the standard `contributions_XXXX-XX.json` (`generate_interpretations()` in `backend/admin/cli.py`). The rebuild did not change these files. **No regeneration is necessary.**
6. **[verified]** The rebuild scripts `run_rebuild.py` and `compare.py` are only in `/Users/robschoen/gla_rebuild/`. They are not in a repo. If you delete that folder (item D), you lose them. A1 needs them.

## Order of work

Rule for the order: first protect the code, then stop the repo growth, then fix data and do all data rebuilds in one batch, then investigate, then clean up.

### Step 1 – Protect the code (C1). Small, do first.
1. Move `run_rebuild.py` and `compare.py` from `/Users/robschoen/gla_rebuild/` into `backend/admin/scripts/rebuild/` (or similar). Remove hard-coded paths if possible.
2. Review the 6 changed files (`git diff`). Look for secrets before you commit.
3. Commit in separate commits: (a) CDN-format repair in `cli.py` + `test_pbp_cdn_repair.py`, (b) config/LLM/test changes, (c) player bios code and tests, (d) rebuild scripts, (e) docs and reports.
4. Run all tests before the commit: `python -m unittest discover -p "test_*.py"` (expect only the known `test_nba_endpoints.py` error).
5. **Decision for you:** commit `backend/admin/xrapm/` and `research/` now (as work in progress), or keep them out. I recommend that you commit them. They are not backed up anywhere now.
6. Push to GitHub.

### Step 2 – Quick fixes and checks (A6, C3, A4, B1 text). Small.
1. A6: close it (see fact 5). Update `OUTSTANDING_ISSUES` and `AGENTS.md`.
2. AGENTS.md: correct the `PBPdata` rule. Say which subfolders are tracked (`game_states`, `nbastatsv3`, `api_pbpv3`, `raw_backfill*`, `winprob_models`) and which are ignored (`cdnnba`, `nbastatsv3_csv_archive`, `winprob_base`).
3. C3: compare the two Celtics reports. Check that the 2026-12-08 file has the 3 corrections. If yes, delete or mark the 2026-12-05 file as old.
4. A4: refetch PBP for `0022600265` and `0022601206` from PlayByPlayV3. Check the new rows against the box score. If they match, rebuild the 2026-27 game state for these games. If the NBA feed is still incomplete, write this down and stop. Hold the push for Step 4.

### Step 3 – Stop the repo growth (B1, B2). Needs your decision. Do this before any more large pushes.
Options (my recommendation first):

| Option | What it does | Good | Bad |
|---|---|---|---|
| **A. Move parquet files out of git** to a file host (for example Cloudflare R2 or GitHub Release assets). Keep CSV/JSON in git. | The API downloads parquet from the new URL. Nightly update uploads the changed files. | Stops the growth completely. Small code change (`PBP_GITHUB_RAW_BASE_URL` already is a setting). | New service to set up. Needs an upload step and a key. Old history stays 5 GB unless you rewrite it. |
| B. Git LFS for `*.parquet` | Git stores only a pointer; the file goes to LFS storage. | Same workflow. | **[assumption]** GitHub raw URLs return the pointer, not the file, so the API URL must change. LFS storage and bandwidth have quotas; nightly copies use them up. |
| C. Do nothing now, squash history later | — | No work now. | Repo grows about 25–50 MB per night. GitHub can warn or block pushes. |

Also for B2 (any option):
1. Remove the 8 `*_pre_*` backup parquet files from git (`git rm --cached`) and add `*_pre_*.parquet` to `NBA_Data/.gitignore`. Keep the local files.
2. Change `commit-and-push` from `git add .` to a list of known folders. Then a work file cannot be pushed by mistake.
3. Optional, later: shrink the old history (a history rewrite with `git filter-repo`). **Be careful:** this rewrites the public repo. Make a full backup first. Only do it after the option above is in place.

### Step 4 – Fix made shots at the buzzer (A1), then one rebuild.
1. In `admin/pbp_game_states.py`, next to `_is_buzzer_player_free_throw()`: keep a made shot at 0:00 that comes after the "End of Period" row **only if** the score on the "End of Period" row already includes its points. Do not keep it if an "Overturn Ruling" row cancels it.
2. Do not use actionId order (see the warning in the issues file).
3. Write unit tests with the 4 games: `0021001101`, `0021600871`, `0022100707`, `0022600131`. Expected result: `0022600131` matches again. For the two "Overturn" games, check the official box score by hand to find the correct result.
4. Rebuild game states for the 4 seasons in the staging folder. Run `compare.py`. The number of matching games must go up and no game may change from match to no match.
5. Rebuild situational logs and garbage/clutch contributions for all seasons (small files).
6. Push together with the A4 games from Step 2, in one commit. Clear the site cache.

### Step 5 – Contribution baseline drift (A5). Code only, independent.
This can run at the same time as Steps 3–4.
1. Follow the first step in `reports/CONTRIBUTION_BASELINE_DRIFT_20261209.md`: re-center the offense/defense split on the current season's league averages for CA and League Top Contributors, in `services/calculations.py`.
2. Add unit tests: the team values for one factor must add up to about zero over the league for the date range.
3. Check Boston's Ball Handling in 2026-27: the sign must agree with its rank.
4. Commit, push GLA, check the Render deploy.

### Step 6 – Investigations (A2, A3, remaining A4). No fixed size. Set a time limit.
1. A2: take the 20 clutch games with the largest change. For each, compare old and new clutch box totals with the PBP. Find out if the new events are correct. Test the assumption that the change comes from few possessions (compare the change with the clutch possession count). Write a short report.
2. A3: list the 356 games by stat and season. Start with 2003-04 (135 games). Look for one shared cause (for example, events with a bad period number or clock). If a code fix is found, rebuild only the affected seasons, with the Step 4 checks.
3. A4 (the other 217 + 2 games): group by type of mismatch. Fix only groups with one clear cause. Accept the rest as source-data errors and list them.

### Step 7 – Small data items (B3, B4). Low priority.
1. B4: convert the dates in `team_game_logs_2012-13.csv` to ISO format. Check that LS, ST and CA still work for 2012-13.
2. B3: set `actionType` null to `''` in the 53 games of the 2025-26 file, or keep the filter rule in AGENTS.md. Low value. Leave the `api_pbpv3_2025.csv` fallback as it is.

### Step 8 – Clean up (D). Last.
1. Do only after Steps 1 (scripts moved) and 4 (A1 rebuild finished).
2. Delete `/Users/robschoen/gla_rebuild/`. It shows 4.7 GB in `du`, but it uses less real space because the folders are APFS clones.

## Not in this plan
- C2 xRAPM. It is a separate project with its own open problem (ratings spread about 18% too wide). Only step 1.5 (commit the code) touches it.

## Decisions needed from you
1. Commit xRAPM and research code now? (Step 1.5)
2. Which option for the repo size? (Step 3)
3. Rewrite the `NBA_Data` history to shrink it? (Step 3, optional)
