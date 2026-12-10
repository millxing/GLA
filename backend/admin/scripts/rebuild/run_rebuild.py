"""Rebuild PBP game states + situational logs + garbage/clutch contributions for all past seasons.

Writes ONLY to the staging folder. NBA_Data is read, never written.
  - Game states: built with --repo-dir NBA_Data (read-only) into a fresh temp root, then copied to STAGE.
  - Situational logs and contributions: --repo-dir STAGE (a partial copy of NBA_Data).
Holds the nightly-updater lock while it runs, and stops before 05:30 so the 6am update can run.

Usage:  python run_rebuild.py [--root DIR] [--regular 2000-01,...] [--playoffs ...] [--no-deadline]
"""
import argparse, datetime as dt, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

PY = "/opt/miniconda3/envs/gla_admin/bin/python"
GLA = Path(__file__).resolve().parents[4]  # GLA repo root
REPO = Path(os.getenv("NBA_DATA_REPO_DIR", "/Users/robschoen/Data/NBA_Data"))
LOCK = Path("/tmp/gla-nba-data-update.lock")

def seasons(a, b):
    return [f"{y}-{str(y + 1)[2:]}" for y in range(a, b + 1)]

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/Users/robschoen/gla_rebuild")
ap.add_argument("--regular", default=",".join(seasons(2000, 2024)))          # 2000-01 .. 2024-25
ap.add_argument("--playoffs", default=",".join(seasons(2000, 2025)))         # 2000-01 .. 2025-26
ap.add_argument("--downstream", default=",".join(seasons(2000, 2025)))       # situational + contributions
ap.add_argument("--no-deadline", action="store_true")
args = ap.parse_args()

ROOT = Path(args.root)
STAGE = ROOT / "NBA_Data_stage"
TMP_STATES = ROOT / "tmp_states"
LOGS = ROOT / "logs"
STATUS = ROOT / "status.json"
REGULAR = [s for s in args.regular.split(",") if s]
PLAYOFFS = [s for s in args.playoffs.split(",") if s]
DOWNSTREAM = [s for s in args.downstream.split(",") if s]

status = {"started": dt.datetime.now().isoformat(timespec="seconds"), "state": "running",
          "steps": [], "warnings": []}

def save_status():
    STATUS.write_text(json.dumps(status, indent=1))

def log(msg):
    line = f"{dt.datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOGS / "main.log", "a") as f:
        f.write(line + "\n")

def past_deadline():
    if args.no_deadline:
        return False
    now = dt.datetime.now()
    return 5 <= now.hour < 12 and (now.hour > 5 or now.minute >= 30)

def run(name, cmd, ok_codes=(0,)):
    t0 = time.time()
    logfile = LOGS / f"{name}.log"
    with open(logfile, "w") as f:
        rc = subprocess.run(cmd, cwd=GLA, stdout=f, stderr=subprocess.STDOUT).returncode
    secs = round(time.time() - t0)
    status["steps"].append({"step": name, "rc": rc, "seconds": secs})
    save_status()
    log(f"{name}: rc={rc} {secs}s")
    if rc not in ok_codes:
        raise RuntimeError(f"step {name} failed rc={rc}; see {logfile}")
    return rc

def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout
    return head, dirty

def acquire_lock():
    try:
        LOCK.mkdir()
    except FileExistsError:
        pid = (LOCK / "pid").read_text().strip() if (LOCK / "pid").exists() else ""
        alive = pid.isdigit() and subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0
        if alive:
            raise SystemExit(f"updater lock held by live pid {pid}; not starting")
        shutil.rmtree(LOCK, ignore_errors=True)
        LOCK.mkdir()
    (LOCK / "pid").write_text(str(os.getpid()))

def release_lock():
    try:
        if (LOCK / "pid").read_text().strip() == str(os.getpid()):
            shutil.rmtree(LOCK, ignore_errors=True)
    except Exception:
        pass

def prepare_stage():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    (STAGE / ".git").mkdir()  # ensure_data_repo() only checks that .git exists
    for d in ["team_game_logs", "box_score_advanced", "contributions", "linescores", "models"]:
        shutil.copytree(REPO / d, STAGE / d)
    for d in ["box_score_traditional", "interpretations", "player_bios", "player_shots"]:
        if (REPO / d).exists():
            (STAGE / d).symlink_to(REPO / d)
    (STAGE / "PBPdata").mkdir()
    for d in (REPO / "PBPdata").iterdir():
        if d.name == "game_states":
            shutil.copytree(d, STAGE / "PBPdata" / "game_states")
        else:
            (STAGE / "PBPdata" / d.name).symlink_to(d)

def build_states(season, phase):
    if TMP_STATES.exists():
        shutil.rmtree(TMP_STATES)
    TMP_STATES.mkdir()
    tag = f"{phase}_{season}"
    rc = run(f"states_{tag}", [PY, "-m", "backend.admin.cli", "--repo-dir", str(REPO), "build-pbp-game-states",
                               "--season", season, "--phase", phase, "--pbp-source", "nbastatsv3",
                               "--output-root", str(TMP_STATES), "--overwrite"], ok_codes=(0, 2))
    if rc == 2:
        status["warnings"].append(f"{tag}: build-pbp-game-states reported validation mismatches (rc=2)")
    run(f"pack_{tag}", [PY, "-m", "backend.admin.cli", "--repo-dir", str(REPO), "pack-pbp-game-states",
                        "--season", season, "--phase", phase, "--input-root", str(TMP_STATES),
                        "--compression", "zstd", "--overwrite", "--delete-json"])
    run(f"index_{tag}", [PY, str(GLA / "backend/admin/scripts/build_pbp_analyze_index.py"),
                         "--states-root", str(TMP_STATES), "--season", season, "--phase", phase])
    run(f"metrics_{tag}", [PY, "-m", "backend.admin.cli", "--repo-dir", str(REPO), "build-pbp-timeline-metrics",
                           "--season", season, "--phase", phase, "--input-root", str(TMP_STATES),
                           "--output-root", str(TMP_STATES), "--overwrite"])
    src = TMP_STATES / phase / season
    dst = STAGE / "PBPdata" / "game_states" / phase / season
    dst.mkdir(parents=True, exist_ok=True)
    real = str(REPO / "PBPdata" / "game_states" / phase / season)
    for f in src.iterdir():
        if f.suffix == ".json":
            (dst / f.name).write_text(f.read_text().replace(str(src), real))
        else:
            shutil.copy2(f, dst / f.name)
    shutil.rmtree(TMP_STATES)

def main():
    for p in (ROOT, LOGS):
        p.mkdir(parents=True, exist_ok=True)
    acquire_lock()
    try:
        head0, dirty0 = git_state()
        status.update({"nba_data_head_at_start": head0, "nba_data_dirty_at_start": dirty0,
                       "regular": REGULAR, "playoffs": PLAYOFFS, "downstream": DOWNSTREAM})
        save_status()
        log(f"start; NBA_Data HEAD {head0[:8]}; dirty={bool(dirty0.strip())}")
        prepare_stage()
        log("staging folder ready")
        jobs = [(s, "regular") for s in REGULAR] + [(s, "playoffs") for s in PLAYOFFS]
        for season, phase in jobs:
            if past_deadline():
                raise RuntimeError("stopped at the 05:30 deadline so the nightly update can run")
            build_states(season, phase)
        for season in DOWNSTREAM:
            if past_deadline():
                raise RuntimeError("stopped at the 05:30 deadline so the nightly update can run")
            run(f"situational_{season}", [PY, str(GLA / "backend/admin/build_situational_gamelogs.py"),
                                          "--season", season, "--repo-dir", str(STAGE), "--scope-state-mode", "pre"])
        for season in DOWNSTREAM:
            for scope in ("garbage_filtered", "clutch"):
                if past_deadline():
                    raise RuntimeError("stopped at the 05:30 deadline so the nightly update can run")
                run(f"contrib_{scope}_{season}", [PY, str(GLA / "backend/admin/generate_contributions.py"),
                                                  "--season", season, "--repo-dir", str(STAGE),
                                                  "--data-scope", scope])
        head1, dirty1 = git_state()
        if head1 != head0 or dirty1 != dirty0:
            status["warnings"].append("NBA_Data git state changed during the run (HEAD or working tree)")
        status["state"] = "built"
        save_status()
        log("build finished; running comparison")
        run("compare", [PY, str(Path(__file__).resolve().parent / "compare.py"), "--root", str(ROOT)])
        status["state"] = "done"
    except BaseException as exc:
        status["state"] = "failed"
        status["error"] = f"{exc}"
        status["traceback"] = traceback.format_exc()
        log(f"FAILED: {exc}")
    finally:
        status["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        save_status()
        if TMP_STATES.exists():
            shutil.rmtree(TMP_STATES, ignore_errors=True)
        release_lock()
        log(f"end state={status['state']}")

if __name__ == "__main__":
    main()
