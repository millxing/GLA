# Game-state rebuild scripts

Used for the full PBP game-state rebuild of 2026-12-08/09 (see `reports/PBP_GAME_STATES_REBUILD_20261209.md`).

- `run_rebuild.py` builds game states, situational logs and garbage/clutch contributions into a **staging folder** (`--root`, default `/Users/robschoen/gla_rebuild`). It reads `NBA_Data` but does not write to it. It holds the nightly-update lock and stops before 05:30 (unless `--no-deadline`).
- `compare.py` compares the staging folder with `NBA_Data` and writes `REPORT.md` and `compare.json` in `--root`.

`NBA_Data` location: `NBA_DATA_REPO_DIR`, default `/Users/robschoen/Data/NBA_Data`.

**Warning:** a full rebuild rewrites every season's game-state file. While game states are tracked in `NBA_Data` git, each full rebuild adds about 1.3 GB to the repo history. Rebuild only the seasons that a fix affects (`--regular`, `--playoffs`, `--downstream`).
