# AGENTS.md

Shared instructions for all coding agents in this project (Claude Code, Codex, and others).
`CLAUDE.md` imports this file, so there is only one copy of these instructions. Edit this file, not `CLAUDE.md`.

**Rule for agents:** put lasting project facts in this file or in a project doc, not only in private agent memory. Other agents (from other providers) cannot read your private memory.

## Project overview

NBA Game Log Analytics (GLA), published as **Extra Pass Analytics** (https://www.nbaextrapass.xyz/). It is a web app for analyzing NBA games with "Four Factors" and "Eight Factors" decomposition models. It shows how much each factor (shooting, ball handling, rebounding, free throws) contributed to a game's outcome. It covers 2000-01 through the current season.

Pages and abbreviations:
- **GA** – Game Analysis: factor contributions for one game, timelines, clutch/garbage time, AI post-game analysis
- **LS** – League Summary: sortable team rankings over any date range
- **ST** – Statistical Trends: time series of team stats
- **CA** – Contribution Analysis: a team's net rating split into the eight factors over a date range
- **FF** – Four-Factor decomposition; **EF** – Eight-Factor decomposition
- **BH** – Ball Handling = 100 − TOV%

## Repositories and paths

- This repo (app code): `/Users/robschoen/Dropbox/CC/GLA`. **The GitHub repo (`millxing/GLA`) is public.**
- **Public vs private folders.** `reports/` is in git, so it is public: put only technical reports there (data checks, rebuilds, plans). Article drafts, blog or Reddit post ideas, chart previews and other unpublished writing go in `drafts/`. `drafts/`, `outputs/` and `promo/` are git-ignored: they stay on this Mac and in Dropbox only. Do not commit or push them, and do not put new drafts in `reports/`.
- Data repo: `/Users/robschoen/Data/NBA_Data` (GitHub: `millxing/NBA_Data`). It is **not** in Dropbox (moved out of `Dropbox/CC/` on 2026-12-10, so that Dropbox does not sync the large git history). `backend/config.py` uses a sibling `../NBA_Data` folder if one exists, otherwise `~/Data/NBA_Data`; set `NBA_DATA_REPO_DIR` to override. `update_and_push.sh` uses `/Users/robschoen/Data/NBA_Data` and exports `NBA_DATA_REPO_DIR`. Do not put it back in Dropbox.
- Admin Python environment: `/opt/miniconda3/envs/gla_admin/bin/python` (has `nba_api==1.11.4`, `scikit-learn==1.8.0`)
- `NBA_Data/PBPdata/`: git tracks `nbastatsv3/`, `api_pbpv3/`, `raw_backfill*/`, `winprob_models/` and `manifest.csv`. Git ignores `game_states/` (see the next item), `cdnnba/`, `nbastatsv3_csv_archive/` and `winprob_base/` (`NBA_Data/.gitignore`). On 2026-12-10 these 3 local folders were removed: `nbastatsv3_csv_archive/` was deleted (checked: every game in it is also in the parquet files), `winprob_base/` was deleted (it can be rebuilt with `build-pbp-winprob-base`), and `cdnnba/` was moved to the OWC drive (`/Volumes/OWC Express 1M2 001/NBA_Data_archive/PBPdata/cdnnba`). The nightly update does not use them. GitHub blocks files over 100 MB, which would block `commit-and-push`.
- **Game-state files are GitHub Release files, not git files (since 2026-12-10).** The website downloads `_states_<season>_<phase>.parquet` and `_timeline_metrics_<season>_<phase>.json` from the release `game-states` in `millxing/NBA_Data` (`https://github.com/millxing/NBA_Data/releases/download/game-states/<file name>`; `build_pbp_remote_url()` in `backend/config.py`). Other `PBPdata` files still come from GitHub raw. A release keeps one copy of each file, so updates do not make the git history larger. Upload with `python -m backend.admin.cli publish-game-states --season <season> --phase <phase>` (or `--all-seasons`). It needs the GitHub CLI (`gh`), logged in. It uploads only files whose SHA-256 differs, and it replaces a file with no gap longer than about 1 second (`backend/admin/game_state_release.py`). The nightly update runs it. The other files in `game_states/` (`_index_`, `_summary_`, build reports) are only local.
- **`commit-and-push` adds only the pipeline folders** (`NBA_DATA_COMMIT_PATHS` in `backend/admin/cli.py`: `team_game_logs`, `box_score_advanced`, `box_score_traditional`, `linescores`, `contributions`, `interpretations`, `models`, `player_bios`, `data_quality`, `PBPdata/manifest.csv`, `PBPdata/nbastatsv3`, `PBPdata/api_pbpv3`, `PBPdata/winprob_models`, `.gitignore`). It lists other changes but does not commit them. Backup files named `*_pre_*.parquet` in `PBPdata` are git-ignored. To commit something else, use git by hand.
- **`NBA_Data` repo size:** `.git` is about 0.4 GB (2026-12-10). Before that it was 5.0 GB, mostly old versions of game-state files. On 2026-12-10 the history was rewritten (`git filter-repo`): all game-state files, the `*_pre_*` backups and the old versions of the raw PBP files (`PBPdata/nbastatsv3`, `PBPdata/api_pbpv3`) were removed. The newest files did not change. The GitHub repo was deleted and created again with the new history, so commit IDs before 2026-12-10 are different from the old ones. A full backup of the old repo (all branches, tags and pull-request refs) is on the OWC drive: `/Volumes/OWC Express 1M2 001/NBA_Data_archive/NBA_Data_mirror_20261210.git`. Do not commit large generated files to `NBA_Data`; put them in a release (like the game states). Details: `reports/PLAN_OUTSTANDING_ISSUES_20261210.md`.

## Run the app

Backend (FastAPI):
```bash
cd backend
python -m venv venv && source venv/bin/activate   # setup only
pip install -r requirements.txt                    # setup only
python main.py                                     # http://localhost:8000, docs at /docs
```

Frontend (React + Vite):
```bash
cd frontend
npm install        # setup only
npm run dev        # http://localhost:5173
npm run build      # production build
npm run preview    # preview production build
```

Deployment: Render (`render.yaml`, `DEPLOYMENT.md`). The API is `https://extrapass-api.onrender.com`.

## Tests

Backend tests use `unittest` (pytest is not installed). Run them from `backend/`:
```bash
cd backend
/opt/miniconda3/envs/gla_admin/bin/python -m unittest test_data_paths    # one file
/opt/miniconda3/envs/gla_admin/bin/python -m unittest discover -p "test_*.py"   # all
```
`test_nba_endpoints.py` is not a unit test. It is a script that calls the live NBA stats API for a fixed date, so it always shows as 1 error in `discover`. On 2026-12-07: 106 tests ran, 105 passed, and that 1 error was the only failure.

There are no frontend tests or lint scripts.

## Architecture

Backend (`backend/`):
- `main.py` – FastAPI app entry point, CORS
- `routers/api.py` – all API endpoints, under `/api`
- `services/data_loader.py` – loads CSV data from GitHub (`millxing/NBA_Data`)
- `services/calculations.py` – four/eight factor math, league aggregates, trend series
- `services/cache.py` – in-memory TTL cache (`CACHE_TTL_SECONDS` in `config.py`, 30 minutes)
- `services/pbp_boxscore.py`, `services/game_runs.py`, `services/player_*.py`, `services/llm.py` – PBP box scores, game runs, player data, LLM interpretations
- `schemas/models.py` – Pydantic response models
- `config.py` – data paths and URLs, LLM config, season helpers (`get_current_season()`)
- `admin/` – data pipeline: `cli.py` (updates, PBP, commit-and-push), `generate_contributions.py`, `pbp_game_states.py`, `xrapm/`, `scripts/`

Frontend (`frontend/src/`):
- `App.jsx` – React Router routes: `/`, `four-factor` (GA), `league-summary`, `trends`, `contribution-analysis`, `blog`, `blog/:slug`
- `api.js` – API client functions
- `pages/` – page components; `components/` – shared UI (`Layout.jsx`, `GameTimeline.jsx`, ...)
- `../public/shot-attempts.html` – standalone page (https://nbaextrapass.xyz/shot-attempts.html), not part of the React app. It is a fixed snapshot (data through 2026-12-31) and does not update nightly. Keep it at that date: the 2027-01-01 blog post and the Reddit post quote its numbers. The live version is the League Summary view "Attempts vs. Accuracy" (see below). To update it, run `drafts/point_differential/make_table.py <date> --html` and copy the output over this file (the script is only on this Mac and in Dropbox).
- `pages/attemptsAccuracy.js` – the League Summary view "Attempts vs. Accuracy" (`/league-summary?view=attempts_accuracy`), the live version of `shot-attempts.html`. The math is in `compute_attempts_accuracy` (`services/calculations.py`; tests in `test_attempts_accuracy.py`). User rule: this view allows only "All data" and "Excl. garbage time", and at least 20 games for every team (smaller samples are mostly noise). The full season is always allowed, with a small-sample note.
- `hooks/usePersistedState.js` – state saved in localStorage
- Charts use Recharts.

Data flow:
1. The backend loads CSVs from GitHub (team_game_logs, box_score_advanced, linescores, ...) and caches them in memory.
2. GA decomposition comes from pre-generated contribution JSONs in `NBA_Data/contributions/`. The API does not retrain models on request.
3. LS, ST, and CA values are calculated on request.

## Data rules (important)

**Possessions**
- Every season (2000-01 onward) has actual possessions in `box_score_advanced_XXXX-XX.csv` (`possessions_home`, `possessions_road`, `minutes_home`, `minutes_road`).
- Always use actual possessions. Do not use possession estimate formulas (0.44*FTA or 0.32*FTA). They are obsolete.
- TOV% = TOV / actual possessions. Ball Handling = 100 − TOV%.

**Scales**
- `admin/cli.py` pipeline and model coefficients: 0–1 proportions (eFG% = 0.545).
- `services/calculations.py` and the GA page: 0–100 percentages (eFG% = 54.5).
- Model coefficients are trained on 0–1 differentials. Multiply by 100 for display.

**Net rating**
- Net rating = unrounded ORtg − unrounded DRtg, then rounded (since 2027-01-01, LS and CA). Shown values can look off by 0.1 (116.0 − 113.1 = 3.0). Do not subtract rounded ratings: that made NRtg wrong by 0.1 for some teams.

**Shooting efficiency**
- Report shooting efficiency as eFG% only, for teams and players. Never use true shooting (TS%), in analysis, reports, drafts or the app. (User rule, 2026-12-30.)

**Game IDs**
- Game IDs are 10-digit zero-padded strings, for example `"0022400062"`.
- The raw CSVs store them as integers, which removes the leading zeros. Always use `str(game_id).zfill(10)`.
- PBP parquet files are not consistent: 2000–2022 files store `gameId` as int64, and 2023 and later files store it as a string. Use `zfill(10)` before every join.
- All APIs, contribution JSONs, and interpretation lookups expect the 10-digit string.

**Contributions**
- Files: `NBA_Data/contributions/contributions_XXXX-XX.json` and `contributions_garbage_filtered_XXXX-XX.json`.
- All contributions use the home team's net-rating view. Road contributions are negated for display.
- **CA and League Top Contributors do not use the stored contribution values (since 2026-12-28).** For all data scopes, contribution = coefficient × (team value − league average). The team value and the league average come from summed totals over the selected games, the same as in LS (`services/calculations.py`: `_factor_values_from_totals`, `_compute_contribution_baselines`; tests in `test_contribution_baseline.py`). Only the coefficients come from the JSON files. Do not go back to averages of per-game values: clutch games have a median of about 7 possessions, and 0 of 0 is not 0%. Reasons: the stored values are measured from the multi-season training average, which gave wrong signs (example: NYK Opp Off Rebounding, last 15 games through 2026-12-25, -0.88 instead of about +1.1), and per-game averages gave wrong signs in about 22% of clutch values. (The CA page has no clutch option. Clutch contributions show only in the LS top contributors and in the API.)
  - Check over 27 seasons, 3 scopes, 3 windows: 0 clear sign disagreements with LS. Mean absolute prediction error for a season: all games 0.54 (no change), garbage_filtered 0.87 → 0.65, clutch 7.9 → 2.6.
  - `SmallSampleNote.jsx` shows a note on CA and the top contributors when the league average uses fewer than 50 games (`league_games` in the API).
- **GA and the LLM interpretations use the stored values.** In the 2026-27 files, the stored values are measured from a blended league average: (n × this season so far + 300 × last season) / (n + 300), where n is this season's team-games before the game date (`compute_baseline_averages` in `generate_contributions.py`; tests in `test_baseline_blend.py`). The coefficients and percentiles still use the multi-season window. Files for 2025-26 and earlier still use the multi-season average until they are regenerated.
  - Reason: the multi-season average lagged the league (OREB% 23.8 vs. 27.2 in 2026-27). Replay of 2007-08 to 2025-26, mean error per factor against the final season average, in points per 100: days 2-7, multi-season 0.91, this season only 1.25, blend 0.45; after day 60, 0.85, 0.17, 0.18. Do not use this season's average alone: it is worse than the old method in the first week.
  - GA values still do not average exactly to CA values, because CA uses the average of the selected games.
  - The garbage_filtered and clutch files measure from the full-game league average (`model_data_scope="all"`). For clutch this is far from clutch averages (eFG% about 47 vs. 54, FT rate about 45 vs. 21), so most clutch shooting contributions in GA are negative and most free-throw ones are positive. This is intended: on 2026-12-31 the user chose to compare clutch with the same league averages as all plays. Do not switch it to a clutch average.
  - A factor with no chances (0 shots or 0 rebound chances) has `value` null and contribution 0 in the 2026-27 files. Before, 0 of 0 counted as 0% (about 80 points for shooting). Clutch files for 2025-26 and earlier still have the old values until they are regenerated.
  - The LLM labels (poor to excellent) use fixed 2018-25 cutoffs (`QUINTILE_THRESHOLDS_2018_25`). Open.

## Known data problems

- **2025-26 regular-season PBP had two formats. The file is fixed (2026-12-07).** In `NBA_Data/PBPdata/nbastatsv3/regular/nbastatsv3_2025.parquet`, 818 of 1,231 games were stored in the NBA CDN liveData format (`actionType` values like `2pt`, `foul`, `turnover`; `shotValue` 0; no `location`). They were refetched from PlayByPlayV3, and now all 1,231 games use the standard format. Backup of the old file: `nbastatsv3_2025_pre_cdn_refetch_20261207_114701.parquet` (same folder). Details: `reports/PBP_2025-26_MIXED_FORMAT_20261207.md`.
  - **Downstream rebuild (2026-12-08):** 2025-26 regular game states (pack, index, timeline metrics), all situational game logs (garbage_filtered, clutch, q1–q4, ot, h1, h2) and the garbage_filtered and clutch contributions were rebuilt locally in `NBA_Data`. All 1,231 game states match the box score. Pushed to `NBA_Data` on 2026-12-08 (commit `9130c97`), and the site cache was cleared. LLM interpretations for 2025-26 were not regenerated.
  - **Note:** since 2026-12-10 the nightly `commit-and-push` adds only the pipeline folders (see "Repositories and paths"). Before that it ran `git add .` and pushed every changed file, including backups.
  - **All game states rebuilt with the current code (2026-12-09):** the state builder fix of 2026-11-08 (commit `ac985c78`) puts late-numbered events back in their correct period (example: a Q3 turnover had been moved into the Q4 clutch window). A second fix, `_is_buzzer_player_free_throw()` in `admin/pbp_game_states.py`, stops the "event after period end" rule from removing a player's free throw at 0:00. All game states (2000-01 to 2026-27, regular and playoffs), all situational logs, and the garbage/clutch contributions were rebuilt with both fixes and pushed to `NBA_Data` (commit `961932b`). Matches 2000-01 to 2025-26: 31,996 → 32,002 of 32,219 games. The rebuild scripts are in `backend/admin/scripts/rebuild/` (`run_rebuild.py` builds into a staging folder; `compare.py` writes `REPORT.md`). Details: `reports/PBP_GAME_STATES_REBUILD_20261209.md`. Open problems (for example, made shots at the buzzer are still quarantined in 4 games): `reports/OUTSTANDING_ISSUES_20261209.md`.
  - Until 2026-12-10, each full game-state rebuild added about 1.3 GB to the `NBA_Data` repo history. Now the game states are release files (see "Repositories and paths"), so a rebuild must end with `publish-game-states`.
  - **Prevention:** the nightly PBP update still uses the CDN feed as a fallback when PlayByPlayV3 fails. Now each run also finds stored CDN-format games and refetches them from PlayByPlayV3 (up to 100 games per run). It replaces their rows only when the highest score matches the game log (`_cdn_format_game_ids`, `_pbp_max_score_mismatch` in `admin/cli.py`; tests in `test_pbp_cdn_repair.py`).
  - **Small difference left:** in 53 older standard-format 2025-26 games, steal and block rows have `actionType` = null instead of `''`. Filter with `actionType.isna() | (actionType == '')`.
  - **Score check note:** the last scored row of a PBP game can show an old score, because corrected events are sometimes appended with stale scores. To check a game, compare the highest scores (`_pbp_max_score_mismatch`), not the last row. Example: on 2026-12-11 the feed for `0022601227` was complete (93-110) but ended with a Q3 "Instant Replay" row with the score 51-78. The recent-game check then used the last row, so the game was held back. Since 2026-12-11 all checks use the highest scores.
  - `PBPdata/api_pbpv3/regular/api_pbpv3_2025.csv` still has 796 CDN-format games. It is only a fallback source.
- **Shot distance breaks in regular-season PBP (checked 2026-12-26).** Use `hypot(xLegacy, yLegacy) / 10` in feet before grouping attempts. Keep the recorded shot value for twos vs. threes, falling back to the description when the value is missing or 0. Some descriptions omit 3PT (112 threes in games 0022600265 and 0022601206). Nonzero `shotDistance` on threes rounds to whole feet. Some corner threes have distance 0 despite usable coordinates (3,884 of 34,416 total threes through 2026-12-25).
  - Share of all threes at least 27 feet away in 2016-17, 2017-18, 2025-26 and 2026-27 through Dec 25 (only the last season is partial) was 8.5%, 12.5%, 17.4% and 13.5% by coordinates, versus 13.4%, 19.4%, 25.8% and 19.9% by rounded distance. Median non-corner distances were 25.36, 25.70, 26.03 and 25.74 feet. Median absolute lateral position on corner threes moved the other way (23.3, 22.9, 23.0 and 23.4 feet). Corner definition is `abs(xLegacy) >= 218 and yLegacy <= 95`. Treat 2017-18 and 2026-27 as possible measurement changes. The cause is unconfirmed. Avoid a uniform correction.
  - **Near-rim data** also have breaks. Exactly (0, 0) accounted for 31.9% of twos in 2009-10, 0% in 2010-11, 0.06% in 2019-20 and 4.38% in 2020-21. Avoid comparing narrow rim bands across these breaks or assuming all zeros are missing.
- **xRAPM (player ratings; not on the website or in the nightly update).** Status on 2026-12-07:
  - The scoring bugs (threes counted as 2, possessions given to the fouling team, half-scale units) and the lineup bugs were fixed in code on 2026-11-08. See `XRAPM_SCORING_REPAIR_REPORT.md` and `reports/XRAPM_LINEUP_REPAIR_20261108.md`.
  - `backend/admin/xrapm/`, its tests and `research/xrapm_v2/` are committed (2026-12-10, `1eeedbf6`).
  - **No valid outputs exist.** Outputs made before 2026-11-08 are invalid. A full 26-season rebuild on 2026-11-10 went to a temporary folder that is now deleted. The models and rolling snapshots were not retrained.
  - The improved v2 model in `research/xrapm_v2/` (see its `README.md`) is not in the pipeline. Its scripts point to the deleted temporary folder (`S` in `xr_lib.py`).
  - Open: ratings are spread about 18% too wide (cause unknown). 8 games do not match official scores and are excluded from training (`XRAPM_SCORING_MISMATCH_GAMES.md`).

## Nightly data update

The full pipeline is `backend/admin/scripts/update_and_push.sh`. It updates season CSVs, raw PBP, game-state/timeline files, situational game logs, contributions, and LLM interpretations, and it runs `commit-and-push` to `NBA_Data` between steps. It uses the admin Python environment and checks the `nba_api` and `scikit-learn` versions first. It writes a report to `reports/updateYYYYMMDD.txt`.

If the scheduled run was missed, run it from the GLA repo root:
```bash
cd /Users/robschoen/Dropbox/CC/GLA
bash backend/admin/scripts/update_and_push.sh                  # season = get_current_season()
SEASON=2026-27 bash backend/admin/scripts/update_and_push.sh   # or set the season
```

Variants:
```bash
# Early update (for example 10pm, while games are in progress). Uses the
# scheduler wrapper so it cannot overlap the 6am run.
FORCE_RUN=1 bash backend/admin/scripts/run_daily_update_if_due.sh

# Preview only, no writes or commits
DRY_RUN=1 bash backend/admin/scripts/update_and_push.sh

# Skip LLM interpretations
ENABLE_INTERPRETATIONS=0 bash backend/admin/scripts/update_and_push.sh

# Season CSV refresh only (not the full pipeline)
/opt/miniconda3/envs/gla_admin/bin/python -m backend.admin.cli update-data --season 2026-27
```

Behavior:
- It is safe to run at any time, also while games are in progress. `update-data` adds a game to `team_game_logs` only after the NBA scoreboard marks it Final and the game-log score matches the final score. Unfinished games are logged as `Game held back until final` and a later run adds them. Everything downstream uses `team_game_logs`, so unfinished games never reach box scores, PBP, contributions, or interpretations. Raw PBP for a recent game is saved only when its highest scores match the game log.
- A run that starts between midnight and 6am writes `Early update finished successfully` instead of the daily success marker, so the scheduled 6am run still happens.
- **Data checks and warnings (since 2026-12-31).** The NBA feed can be incomplete right after a game and corrected later. Real cases, repaired: `0022600265` and `0022601206` (descriptions blank or "Unknown", so rebounds, assists, steals, blocks, missed free throws and substitutions were lost), `0022600432` (no Q3 substitutions, and wrong player minutes in the official box score).
  - **User rule: do not hold a game back because its data is wrong. Publish it with a warning.** (Games that are not Final, or whose PBP score does not match, are still held back.)
  - `_pbp_feed_gaps` in `admin/cli.py` finds games with 3 or more plays without text, or a quarter with no substitutions. A new game with gaps is saved, and the update runs again until the feed is complete (see "Automatic retries"). A stored game with gaps is downloaded again in each run. After a repair, `_drop_derived_game_data` removes the game from the game states, situational logs and garbage/clutch contributions, so that the later steps build it again, and `refresh_games` downloads its player box score again.
  - `check-game-data` runs in the nightly update before the data commit. It compares halves with the full-game box score for all games, and player minutes with the official minutes for the last 7 days and for games that already have a warning. It writes `NBA_Data/data_quality/game_warnings_<season>.json`. `/api/games` returns this as `data_warning` and `data_under_review`, and Game Analysis shows it above the scope buttons. New problems also go to the report (`WARN | Game data problem`) and to a Mac notification, once per game (`reported_data_problems_<season>.txt` in the update state folder).
  - **Missing games.** `check-game-data` also compares `team_game_logs` with the NBA schedule (`_fetch_schedule_games`, `_compare_with_schedule`; tests in `test_missing_games.py`), for games before today. A final game that is not in the log goes to `missing_games` in the warnings file, and Game Analysis lists it with the final score and a "Data incomplete" message (`data_missing` in `/api/games`). It also reports past games that are not marked final (maybe postponed) and scores that differ from the schedule. The nightly update does not change stored game-log rows, so a wrong score needs a repair by hand.
  - **User rule: never let a game be missing silently.** Mac notifications: games missing, data problems, games fixed (once per game), the check or the schedule could not be read, the updater failed in 3 or more automatic runs in a day, automatic runs stopped for the day.
  - **User rule: one bad game must not stop the update for the other games.** A failed play-by-play download, timeline build or player box score is recorded for a retry, and the run goes on. In `update_and_push.sh`, the `ERR` trap also fires after `set +e`, so for a command that may fail use `command || VAR=$?`.
  - Known (2026-12-31): Q3 of `0022600142` and the overtime of `0022600186`, `0022600193`, `0022600293` and `0022600353` have no valid lineup. Game Analysis shows "-" for minutes and +/- there. In `0022601219` the official box score seems to be wrong by one overtime (5:00) for 4 players.
  - Overtime lineups in older seasons can also be missing ("-"), because a player can play all of overtime without appearing in a play. Warnings exist only for seasons where `check-game-data` was run (2026-27).
  - Lineups for period box scores come from play-by-play, because the website cannot reach the NBA rotation feed. When you test locally, turn the rotation feed off, or it hides lineup problems. Names in substitution text differ from `playerName` for teammates with the same last name ("K. Williams"); see `_add_description_aliases` and `_add_official_name_aliases` in `services/pbp_boxscore.py`.
- **Automatic retries (since 2026-12-11).** launchd starts `run_daily_update_if_due.sh` at 6:00, 6:20 and every 15 minutes (`StartInterval` 900 in `install_nba_update_launchagent.sh`; after a change, run that script again). From 6:00 to midnight, the wrapper starts the updater only when (a) today has no `Daily update finished successfully` yet, or (b) the last run left games not complete. Otherwise it exits without a log line. "Not complete" means: raw PBP is held back (`PENDING`), its fetch failed, a recent game was saved with an incomplete feed, a timeline or player box score failed, a final game of the last 3 days is not in the game log, or a game from an earlier day is held back from `team_game_logs`. The Python steps add these games to `~/Library/Application Support/GLA/nba-data-update/incomplete_games.tsv` (env `GLA_INCOMPLETE_GAMES_FILE`). At the end of the run, `update_and_push.sh` writes `retry_needed` (today's date) in the same folder and a `WARN | Data not complete yet` line in the report, or removes `retry_needed` when all games are complete. The wrapper starts at most 48 automatic runs a day (`auto_runs_YYYYMMDD`). After that it writes one `WARNING: stopped automatic runs` line and waits for the next 6:00 run. `FORCE_RUN=1` runs are not counted.
- After each successful `NBA_Data` push, the script waits until the new files appear on GitHub raw, then clears the Render API cache (`POST https://extrapass-api.onrender.com/api/admin/clear-cache`). This needs `CACHE_CLEAR_KEY` or `ADMIN_SECRET_KEY` in the updater environment.
- **Last website check (since 2027-01-02).** GitHub raw can serve an old copy of a file for up to 5 minutes, and each region has its own copies. So the script can see the new file while the Render server still gets the old one and keeps it for 30 minutes (on 2027-01-02 the site did not show the 6 games of Jan 1 after a "successful" update). At the end of each run, `confirm_live_site` in `update_and_push.sh` waits until 310 seconds after the last push, clears the cache again, and compares `/api/games` with `team_game_logs`. If games are missing on the site, it writes a `WARN` line, sends a Mac notification (once a day) and sets `retry_needed`. This makes each run about 5 minutes longer.
- **After an unplanned restart, the update cannot start until the user logs in.** FileVault is on, so the Mac stops at the password screen and the launchd job (a LaunchAgent) does not run. At login it starts immediately (`RunAtLoad`). On 2027-01-02 the Mac restarted at 2:19 and the update ran at 8:00, after the login. Check with `last reboot` and the first line of the daily report.
- Troubleshooting: if `update-data` starts to fail without a clear reason, check the `nba_api` version first. The known-good version is `1.11.4`.

## Contribution JSON generation

```bash
cd backend
/opt/miniconda3/envs/gla_admin/bin/python admin/generate_contributions.py --season 2026-27   # one season
/opt/miniconda3/envs/gla_admin/bin/python admin/generate_contributions.py                    # all seasons
```
(`--repo-dir` is optional. The default is the `NBA_Data` folder from `backend/config.py`, see "Repositories and paths".)

Training window:
- 2001-02 onward: current-season games before the game date, plus up to 7 prior seasons.
- 2000-01 only: in-sample exception (train on the full 2000-01 season), so that no game is missing.
- Possessions: actual possessions only (see Data rules).

When to regenerate:
- A fix that affects one season only: regenerate that season with `--season`.
- A change to the training window or to factor math used by all seasons: regenerate all seasons.

## Environment variables

Backend (`backend/.env`):
- `ALLOWED_ORIGINS` – CORS origins (default: localhost:5173, localhost:3000)
- `PORT` – server port (default: 8000)
- `NBA_DATA_REPO_DIR` – path to the data repo (default: sibling `../NBA_Data` if it exists, else `~/Data/NBA_Data`)
- `GITHUB_TOKEN`, `ADMIN_SECRET_KEY` – see `config.py`

Frontend (`frontend/.env`):
- `VITE_API_URL` – backend API URL (empty = relative URLs through the Vite proxy)
