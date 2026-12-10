# Game-state rebuild scripts

Used for the full PBP game-state rebuild of 2026-12-08/09 (see `reports/PBP_GAME_STATES_REBUILD_20261209.md`).

- `run_rebuild.py` builds game states, situational logs and garbage/clutch contributions into a **staging folder** (`--root`, default `/Users/robschoen/gla_rebuild`). It reads `NBA_Data` but does not write to it. It holds the nightly-update lock and stops before 05:30 (unless `--no-deadline`).
- `compare.py` compares the staging folder with `NBA_Data` and writes `REPORT.md` and `compare.json` in `--root`.

`NBA_Data` location: `NBA_DATA_REPO_DIR`, default `/Users/robschoen/Data/NBA_Data`.

**After you copy rebuilt files into `NBA_Data`:** the game-state parquet and timeline-metrics files are GitHub Release files (tag `game-states`), not git files (since 2026-12-10). Upload them, or the website keeps the old versions:

```bash
cd /Users/robschoen/Dropbox/CC/GLA
/opt/miniconda3/envs/gla_admin/bin/python -m backend.admin.cli publish-game-states --all-seasons
```

It uploads only the files that changed. Then clear the Render cache (see `AGENTS.md`, "Nightly data update"). Situational logs and contributions are still git files: commit them with `commit-and-push`.

Rebuild only the seasons that a fix affects (`--regular`, `--playoffs`, `--downstream`). A full rebuild takes many hours.
