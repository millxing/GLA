#!/usr/bin/env bash
set -euo pipefail

# --------- CONFIG ---------
PROJECT_DIR="/Users/robschoen/Dropbox/CC/GLA"
REPO_DIR="${NBA_DATA_REPO_DIR:-/Users/robschoen/Data/NBA_Data}"
# Python steps that use backend/config.py defaults must see the same folder.
export NBA_DATA_REPO_DIR="$REPO_DIR"
SEASON="${SEASON:-}"
ENV_NAME="gla_admin"
CONDA_PATH="/opt/miniconda3"
ENV_PYTHON="$CONDA_PATH/envs/$ENV_NAME/bin/python"
PBP_ANALYZE_STATES_REL="PBPdata/game_states"
PBP_ANALYZE_STATES_ROOT="$REPO_DIR/$PBP_ANALYZE_STATES_REL"
PBP_INDEX_SCRIPT="$PROJECT_DIR/backend/admin/scripts/build_pbp_analyze_index.py"
DRY_RUN="${DRY_RUN:-0}"
REPORTS_DIR="$PROJECT_DIR/reports"
PBP_TARGET_SOURCE="nbastatsv3"
PBP_SOURCE_FOR_STATES="nbastatsv3"
ENABLE_INTERPRETATIONS="${ENABLE_INTERPRETATIONS:-1}"
ENABLE_BOX_SCORE_TRADITIONAL_V3="${ENABLE_BOX_SCORE_TRADITIONAL_V3:-1}"
GITHUB_RAW_BASE_URL="${GITHUB_RAW_BASE_URL:-https://raw.githubusercontent.com/millxing/NBA_Data/main}"
RENDER_API_BASE_URL="${RENDER_API_BASE_URL:-https://extrapass-api.onrender.com}"
REMOTE_PUBLISH_WAIT_TIMEOUT_SECONDS="${REMOTE_PUBLISH_WAIT_TIMEOUT_SECONDS:-180}"
REMOTE_PUBLISH_WAIT_INTERVAL_SECONDS="${REMOTE_PUBLISH_WAIT_INTERVAL_SECONDS:-5}"
# GitHub raw can serve an old copy of a file for up to 5 minutes (max-age=300), and
# each region has its own copies. Our own check can see the new file while the
# website's server still gets the old one. See confirm_live_site.
GITHUB_RAW_MAX_AGE_SECONDS="${GITHUB_RAW_MAX_AGE_SECONDS:-310}"
MIN_PBP_STATE_FREE_GB="${MIN_PBP_STATE_FREE_GB:-8}"
# Scheduled run hour (keep in sync with run_daily_update_if_due.sh). A run that
# starts after midnight but before this hour is an "early" run: it must not mark
# the day as done, or the scheduled run would skip games still in progress.
RUN_HOUR="${RUN_HOUR:-6}"
START_HOUR="$(date +%H)"
# Automatic retries (see run_daily_update_if_due.sh). Python steps add games they
# could not finish to INCOMPLETE_GAMES_FILE. At the end of the run, the
# script writes RETRY_MARKER if any game is not complete, and removes it if all
# games are complete. Keep these paths and the interval in sync with the wrapper.
UPDATE_STATE_DIR="${GLA_UPDATE_STATE_DIR:-$HOME/Library/Application Support/GLA/nba-data-update}"
RETRY_MARKER="$UPDATE_STATE_DIR/retry_needed"
INCOMPLETE_GAMES_FILE="$UPDATE_STATE_DIR/incomplete_games.tsv"
RETRY_INTERVAL_MINUTES="${RETRY_INTERVAL_MINUTES:-15}"
# --------------------------

cd "$PROJECT_DIR"

mkdir -p "$REPORTS_DIR"
REPORT_DATE="$(date +%Y%m%d)"
REPORT_FILE="$REPORTS_DIR/update${REPORT_DATE}.txt"
CURRENT_STEP="startup"
PBP_EXIT=0
LAST_PUBLISH_EPOCH=""

if [ "$DRY_RUN" != "1" ]; then
    mkdir -p "$UPDATE_STATE_DIR"
    : > "$INCOMPLETE_GAMES_FILE"
    export GLA_INCOMPLETE_GAMES_FILE="$INCOMPLETE_GAMES_FILE"
fi

report_line() {
    local status="$1"
    local details="$2"
    printf "%s | %s | %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$status" "$details" >> "$REPORT_FILE"
}

notify() {
    osascript -e 'on run argv' -e 'display notification (item 2 of argv) with title (item 1 of argv)' -e 'end run' \
        "$1" "$2" >/dev/null 2>&1 || true
}

on_error() {
    local exit_code="$?"
    report_line "FAILED" "${CURRENT_STEP} failed (exit=${exit_code})"
    exit "$exit_code"
}

# This trap also fires after "set +e". For a command that may fail, use: command || VAR=$?
trap on_error ERR

# The ERR trap is not inherited by shell functions (and set -E misfires inside
# $(...) on macOS bash 3.2), so a failure inside run_step or another function
# exits without a report entry. Record it on exit unless one was just written.
on_exit() {
    local exit_code="$?"
    if [ "$exit_code" -ne 0 ] && ! tail -n 1 "$REPORT_FILE" 2>/dev/null | grep -q " | FAILED | "; then
        report_line "FAILED" "${CURRENT_STEP} failed (exit=${exit_code})"
    fi
}

trap on_exit EXIT

run_step() {
    local label="$1"
    shift
    CURRENT_STEP="$label"
    report_line "START" "$label"
    "$@"
    report_line "SUCCESS" "$label"
}

require_free_space_gb() {
    local path="$1"
    local min_gb="$2"
    local available_kb
    local min_kb

    available_kb="$(df -Pk "$path" | awk 'NR == 2 {print $4}')"
    min_kb=$(( min_gb * 1024 * 1024 ))

    if [ -z "$available_kb" ] || [ "$available_kb" -lt "$min_kb" ]; then
        report_line "FAILED" "Insufficient free disk before PBP state build (path=$path available_kb=${available_kb:-unknown} required_gb=$min_gb)"
        echo "[error] Insufficient free disk before PBP state build: $path requires at least ${min_gb}GB free"
        exit 1
    fi
}

list_missing_state_game_ids() {
    local phase="$1"
    "$ENV_PYTHON" - <<PY
from pathlib import Path

from backend.admin.pbp_game_states import (
    _build_output_dir,
    _build_states_parquet_path,
    _load_gamelogs,
    _load_states_parquet_df,
    _normalize_game_id,
)

repo_dir = Path(r"$REPO_DIR")
season = "$SEASON"
phase = "$phase"
states_root = r"$PBP_ANALYZE_STATES_ROOT"

game_logs = _load_gamelogs(repo_dir, season, phase)
expected_ids = list(dict.fromkeys(game_logs["game_id_norm"].astype(str)))

output_dir = _build_output_dir(repo_dir, season, phase, output_root=states_root)
parquet_path = _build_states_parquet_path(output_dir, season, phase)
existing_ids = set()
if parquet_path.exists():
    df = _load_states_parquet_df(parquet_path)
    if "game_id" in df.columns:
        existing_ids = {_normalize_game_id(value) for value in df["game_id"].dropna().tolist()}

for game_id in expected_ids:
    if game_id and game_id not in existing_ids:
        print(game_id)
PY
}

clear_stale_state_json() {
    local phase="$1"
    local phase_dir="$PBP_ANALYZE_STATES_ROOT/$phase/$SEASON"

    if [ -d "$phase_dir" ]; then
        find "$phase_dir" -maxdepth 1 -type f \( -name "${SEASON}_*.json" -o -name ".${SEASON}_*.json.tmp" \) -delete
    fi
}

wait_for_github_raw_match() {
    local label="$1"
    shift

    if [ "$DRY_RUN" = "1" ]; then
        report_line "SKIPPED" "Wait for GitHub raw publish skipped for $label due to dry run"
        return 0
    fi

    local timeout="$REMOTE_PUBLISH_WAIT_TIMEOUT_SECONDS"
    local interval="$REMOTE_PUBLISH_WAIT_INTERVAL_SECONDS"
    local deadline=$(( $(date +%s) + timeout ))
    local rel expected tmp_url tmp_file

    echo "[run] Waiting for GitHub raw publish: $label"
    report_line "START" "Wait for GitHub raw publish ($label)"

    while true; do
        local all_matched=1
        for rel in "$@"; do
            expected="$REPO_DIR/$rel"
            if [ ! -f "$expected" ]; then
                echo "[warn] Cannot verify GitHub raw publish; missing local file: $expected"
                report_line "WARN" "Wait for GitHub raw publish ($label) skipped; local file missing: $expected"
                return 1
            fi

            tmp_url="${GITHUB_RAW_BASE_URL%/}/$rel"
            tmp_file="$(mktemp)"
            if curl --fail --silent --show-error --location "$tmp_url" -o "$tmp_file"; then
                if cmp -s "$expected" "$tmp_file"; then
                    rm -f "$tmp_file"
                    continue
                fi
            fi
            rm -f "$tmp_file"
            all_matched=0
            break
        done

        if [ "$all_matched" -eq 1 ]; then
            echo "[ok] GitHub raw now reflects $label"
            report_line "SUCCESS" "Wait for GitHub raw publish completed ($label)"
            return 0
        fi

        if [ "$(date +%s)" -ge "$deadline" ]; then
            echo "[warn] Timed out waiting for GitHub raw to reflect $label"
            report_line "WARN" "Timed out waiting for GitHub raw publish ($label)"
            return 1
        fi

        sleep "$interval"
    done
}

clear_render_api_cache() {
    local label="$1"

    if [ "$DRY_RUN" = "1" ]; then
        report_line "SKIPPED" "Render API cache clear skipped for $label due to dry run"
        return 0
    fi

    local cache_clear_url="${CACHE_CLEAR_URL:-${RENDER_API_BASE_URL%/}/api/admin/clear-cache}"
    local cache_clear_key="${CACHE_CLEAR_KEY:-${ADMIN_SECRET_KEY:-}}"

    if [ -z "$cache_clear_url" ]; then
        echo "[run] No cache clear URL configured; skipping Render cache clear for $label"
        report_line "SKIPPED" "Render API cache clear skipped for $label; CACHE_CLEAR_URL/RENDER_API_BASE_URL not configured"
        return 0
    fi

    if [ -z "$cache_clear_key" ]; then
        echo "[run] No cache clear key configured; skipping Render cache clear for $label"
        report_line "SKIPPED" "Render API cache clear skipped for $label; CACHE_CLEAR_KEY/ADMIN_SECRET_KEY not configured"
        return 0
    fi

    echo "[run] Clearing Render API cache for $label"
    report_line "START" "Render API cache clear ($label)"

    local response
    set +e
    response="$(
        curl \
            --fail \
            --silent \
            --show-error \
            --location \
            --request POST \
            --get \
            --data-urlencode "key=$cache_clear_key" \
            "$cache_clear_url" 2>&1
    )"
    local rc=$?
    set -e

    if [ "$rc" -eq 0 ]; then
        echo "[ok] Render API cache cleared for $label"
        report_line "SUCCESS" "Render API cache clear completed ($label)"
        return 0
    fi

    echo "[warn] Failed to clear Render API cache for $label: $response"
    report_line "WARN" "Render API cache clear failed ($label): $response"
    return 1
}

refresh_render_cache_after_publish() {
    local label="$1"
    shift

    if wait_for_github_raw_match "$label" "$@"; then
        LAST_PUBLISH_EPOCH="$(date +%s)"
        clear_render_api_cache "$label" || true
    else
        echo "[warn] Skipping Render cache clear because GitHub raw is not updated yet for $label"
        report_line "WARN" "Render API cache clear skipped because GitHub raw was not yet updated ($label)"
    fi
}

# Print the games that are in the local game log but not on the live website.
# Exit code: 0 = none missing, 1 = some missing, 2 = the website could not be read.
list_games_not_on_site() {
    "$ENV_PYTHON" - "$REPO_DIR/team_game_logs/team_game_logs_${SEASON}.csv" \
        "${RENDER_API_BASE_URL%/}/api/games?season=${SEASON}" <<'PY'
import csv
import json
import sys
import urllib.request

log_path, url = sys.argv[1:3]
with open(log_path, newline="", encoding="utf-8") as f:
    expected = {row["game_id"].split(".")[0].zfill(10) for row in csv.DictReader(f)}
try:
    with urllib.request.urlopen(url, timeout=90) as response:
        games = json.load(response)["games"]
except Exception as exc:
    print(f"could not read the website: {exc}")
    sys.exit(2)
live = {str(g["game_id"]).zfill(10) for g in games if not g.get("data_missing")}
missing = sorted(expected - live)
print(" ".join(missing))
sys.exit(1 if missing else 0)
PY
}

# Wait until no old GitHub copy can be left, clear the website cache one last time,
# then check that the website shows every game. Returns 1 if it does not.
confirm_live_site() {
    local wait_seconds details rc=0

    if [ -n "$LAST_PUBLISH_EPOCH" ]; then
        wait_seconds=$(( LAST_PUBLISH_EPOCH + GITHUB_RAW_MAX_AGE_SECONDS - $(date +%s) ))
        if [ "$wait_seconds" -gt 0 ]; then
            report_line "INFO" "Waiting ${wait_seconds}s for old GitHub copies to expire before the last cache clear"
            sleep "$wait_seconds"
        fi
    fi
    clear_render_api_cache "final, after old GitHub copies expired" || true

    report_line "START" "Check that the website shows all games for $SEASON"
    details="$(list_games_not_on_site)" || rc=$?
    if [ "$rc" -eq 0 ]; then
        report_line "SUCCESS" "Check that the website shows all games for $SEASON"
        return 0
    fi
    report_line "WARN" "The website does not show all games for $SEASON: $details"
    return 1
}

if [ ! -x "$ENV_PYTHON" ]; then
    report_line "FAILED" "Python not found at $ENV_PYTHON"
    echo "[error] Python not found at $ENV_PYTHON"
    exit 1
fi

if [ -z "$SEASON" ]; then
    SEASON="$("$ENV_PYTHON" -c 'from backend.config import get_current_season; print(get_current_season())')"
fi
echo "[run] Target season: $SEASON"
if [ "$DRY_RUN" = "1" ]; then
    echo "[run] DRY RUN enabled (no writes/commits)"
fi
report_line "INFO" "Daily update started (season=$SEASON dry_run=$DRY_RUN)"
report_line "INFO" "PBP timeline states root: $PBP_ANALYZE_STATES_ROOT"

echo "[check] Verifying nba_api version"
NBA_API_VERSION="$("$ENV_PYTHON" -c 'from importlib.metadata import version; print(version("nba_api"))')"
if [ "$NBA_API_VERSION" != "1.11.4" ]; then
    report_line "FAILED" "nba_api version check failed (expected=1.11.4 found=$NBA_API_VERSION)"
    echo "[error] Expected nba_api==1.11.4, found $NBA_API_VERSION"
    exit 1
fi
report_line "SUCCESS" "nba_api version verified (1.11.4)"

echo "[check] Verifying scikit-learn version"
SKLEARN_VERSION="$("$ENV_PYTHON" -c 'from importlib.metadata import version; print(version("scikit-learn"))')"
if [ "$SKLEARN_VERSION" != "1.8.0" ]; then
    report_line "FAILED" "scikit-learn version check failed (expected=1.8.0 found=$SKLEARN_VERSION)"
    echo "[error] Expected scikit-learn==1.8.0, found $SKLEARN_VERSION"
    exit 1
fi
report_line "SUCCESS" "scikit-learn version verified (1.8.0)"

echo "[check] Verifying parquet engine (pyarrow/fastparquet)"
PARQUET_ENGINE="$("$ENV_PYTHON" -c 'import importlib.util as u; print("pyarrow" if u.find_spec("pyarrow") else ("fastparquet" if u.find_spec("fastparquet") else ""))')"
if [ -n "$PARQUET_ENGINE" ]; then
    report_line "SUCCESS" "Parquet engine available ($PARQUET_ENGINE)"
else
    report_line "FAILED" "Parquet engine missing (install pyarrow in $ENV_NAME)"
    echo "[error] No parquet engine in $ENV_NAME (pyarrow/fastparquet)."
    echo "[error] Game-state timeline now depends on packed parquet files; install pyarrow and rerun."
    exit 1
fi
report_line "INFO" "PBP source target for this run: $PBP_TARGET_SOURCE"

run_build_states() {
    local phase="$1"
    local rc=0
    local packed_parquet="$PBP_ANALYZE_STATES_ROOT/$phase/$SEASON/_states_${SEASON}_${phase}.parquet"
    local missing_ids_file
    local missing_count

    if [ "$DRY_RUN" = "1" ]; then
        echo "[dry-run] Would build missing PBP game states, pack parquet, verify schema, and refresh pbp_analyze index for phase=$phase"
        return 0
    fi

    require_free_space_gb "$PBP_ANALYZE_STATES_ROOT" "$MIN_PBP_STATE_FREE_GB"

    missing_ids_file="$(mktemp)"
    list_missing_state_game_ids "$phase" > "$missing_ids_file"
    missing_count="$(grep -cve '^[[:space:]]*$' "$missing_ids_file" || true)"

    if [ "$missing_count" -eq 0 ]; then
        rm -f "$missing_ids_file"
        clear_stale_state_json "$phase"
        echo "[run] PBP Analyze game states already packed for phase=$phase; no missing games"
        report_line "SKIPPED" "Build PBP Analyze game states ($phase) skipped; packed parquet already has all expected games"
    else
        echo "[run] Building PBP Analyze game states for phase=$phase missing_games=$missing_count"
        clear_stale_state_json "$phase"

        while IFS= read -r gid; do
            if [ -z "$gid" ]; then
                continue
            fi

            set +e
            "$ENV_PYTHON" -m backend.admin.cli \
                --repo-dir "$REPO_DIR" \
                build-pbp-game-states \
                --season "$SEASON" \
                --phase "$phase" \
                --pbp-source "$PBP_SOURCE_FOR_STATES" \
                --output-root "$PBP_ANALYZE_STATES_ROOT" \
                --game-id "$gid" \
                --overwrite
            rc=$?
            set -e

            if [ "$rc" -ne 0 ] && [ "$rc" -ne 2 ]; then
                # One bad game must not stop the update for the other games.
                echo "[error] build-pbp-game-states failed for phase=$phase game_id=$gid (exit $rc); continuing"
                report_line "WARN" "Game timeline could not be built for $gid (exit=$rc); continuing with the other games"
                printf "game_states\t%s\tbuild failed (exit=%s)\n" "$gid" "$rc" >> "$INCOMPLETE_GAMES_FILE"
            fi
            if [ "$rc" -eq 2 ]; then
                echo "[warn] build-pbp-game-states completed with validation mismatches for phase=$phase game_id=$gid"
            fi
        done < "$missing_ids_file"
        rm -f "$missing_ids_file"

        "$ENV_PYTHON" -m backend.admin.cli \
            --repo-dir "$REPO_DIR" \
            pack-pbp-game-states \
            --season "$SEASON" \
            --phase "$phase" \
            --input-root "$PBP_ANALYZE_STATES_ROOT" \
            --compression zstd \
            --overwrite \
            --delete-json
    fi

    # Daily guardrail: packed timeline parquet must include event-level WP cache column.
    "$ENV_PYTHON" - <<PY
from pathlib import Path
import pyarrow.parquet as pq

parquet_path = Path(r"$packed_parquet")
required_col = "home_win_prob_by_event_json"

if not parquet_path.exists():
    raise SystemExit(f"[error] Packed game-states parquet missing: {parquet_path}")

schema = pq.ParquetFile(parquet_path).schema_arrow
if required_col not in schema.names:
    raise SystemExit(f"[error] Missing required column '{required_col}' in {parquet_path}")

print(f"[ok] Verified {required_col} in {parquet_path}")
PY

    report_line "SUCCESS" "Verified packed game-states parquet includes home_win_prob_by_event_json (season=$SEASON phase=$phase)"

    "$ENV_PYTHON" "$PBP_INDEX_SCRIPT" \
        --states-root "$PBP_ANALYZE_STATES_ROOT" \
        --season "$SEASON" \
        --phase "$phase"
}

run_build_timeline_metrics() {
    local phase="$1"
    local metrics_json="$PBP_ANALYZE_STATES_ROOT/$phase/$SEASON/_timeline_metrics_${SEASON}_${phase}.json"

    if [ "$DRY_RUN" = "1" ]; then
        echo "[dry-run] Would build-pbp-timeline-metrics and verify output for phase=$phase"
        return 0
    fi

    "$ENV_PYTHON" -m backend.admin.cli \
        --repo-dir "$REPO_DIR" \
        build-pbp-timeline-metrics \
        --season "$SEASON" \
        --phase "$phase" \
        --input-root "$PBP_ANALYZE_STATES_ROOT" \
        --output-root "$PBP_ANALYZE_STATES_ROOT" \
        --overwrite

    "$ENV_PYTHON" - <<PY
from pathlib import Path
import json

metrics_path = Path(r"$metrics_json")

if not metrics_path.exists():
    raise SystemExit(f"[error] Timeline metrics output missing: {metrics_path}")

with metrics_path.open("r", encoding="utf-8") as src:
    payload = json.load(src)

games = payload.get("games")
if not isinstance(games, list):
    raise SystemExit(f"[error] Invalid timeline metrics payload (games missing/list) in {metrics_path}")

required_fields = {"game_id", "excitement_factor", "comeback_factor", "possession_changes"}
missing = required_fields.difference(payload["games"][0].keys()) if games else set()
if missing:
    raise SystemExit(
        f"[error] Timeline metrics payload missing required fields {sorted(missing)} in {metrics_path}"
    )

print(f"[ok] Verified timeline metrics: {metrics_path} games={len(games)}")
PY

    report_line "SUCCESS" "Verified timeline metrics JSON generated (season=$SEASON phase=$phase)"
}

# Load API keys from .env (for LLM interpretation generation)
if [ -f "$PROJECT_DIR/backend/.env" ]; then
    set -a
    source "$PROJECT_DIR/backend/.env"
    set +a
fi

echo "[run] Updating season data for $SEASON"
if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] Skipping update-data (no CLI dry-run mode available)"
    report_line "SKIPPED" "Season data update skipped due to dry run"
else
    UPDATE_DATA_LOG="$(mktemp)"
    run_update_data() {
        "$ENV_PYTHON" -m backend.admin.cli --repo-dir "$REPO_DIR" update-data --season "$SEASON" 2>&1 | tee "$UPDATE_DATA_LOG"
    }
    run_step \
        "Update season data (team_game_logs/linescores/box_score_advanced) for $SEASON" \
        run_update_data

    # Games not yet final (in progress, or stats not caught up) are held out of
    # team_game_logs, and so out of every downstream artifact, until a later run.
    PENDING_GAMES="$(sed -n 's/^\[pending\] Holding back //p' "$UPDATE_DATA_LOG")"
    rm -f "$UPDATE_DATA_LOG"
    if [ -n "$PENDING_GAMES" ]; then
        while IFS= read -r game_line; do
            report_line "INFO" "Game held back until final: $game_line"
        done <<< "$PENDING_GAMES"
    fi

    # Games whose advanced box score NBA hasn't published yet are kept out of
    # box_score_advanced (and so out of contributions) and retried next run.
    INCOMPLETE_GAMES="$(
"$ENV_PYTHON" - <<PY
from pathlib import Path
import pandas as pd
from backend.config import build_data_filename, get_canonical_data_relative_path

repo = Path(r"$REPO_DIR")
logs = pd.read_csv(repo / get_canonical_data_relative_path(build_data_filename("team_game_logs", "$SEASON")), dtype={"game_id": str})
adv_path = repo / get_canonical_data_relative_path(build_data_filename("box_score_advanced", "$SEASON"))
adv_ids = set(pd.read_csv(adv_path, dtype={"game_id": str})["game_id"].str.zfill(10)) if adv_path.exists() else set()
logs["game_id"] = logs["game_id"].str.zfill(10)
for _, r in logs[~logs["game_id"].isin(adv_ids)].iterrows():
    print(f"{r['game_id']} {r['game_date']} {r['team_abbreviation_road']} @ {r['team_abbreviation_home']}")
PY
    )" || INCOMPLETE_GAMES=""
    if [ -n "$INCOMPLETE_GAMES" ]; then
        while IFS= read -r game_line; do
            report_line "WARN" "Incomplete game data (advanced box score not yet published; will retry next run): $game_line"
        done <<< "$INCOMPLETE_GAMES"
    fi
fi

if [ "$ENABLE_BOX_SCORE_TRADITIONAL_V3" = "1" ]; then
    echo "[run] Updating BoxScoreTraditionalV3 data for $SEASON"
    if [ "$DRY_RUN" = "1" ]; then
        echo "[dry-run] Skipping BoxScoreTraditionalV3 update"
        report_line "SKIPPED" "BoxScoreTraditionalV3 update skipped due to dry run"
    else
        # Exit code 1 or 2: some games failed. The others are saved, and the next run
        # downloads the failed ones, so the rest of the update must go on.
        CURRENT_STEP="Update BoxScoreTraditionalV3 (players/teams/starter_bench) for $SEASON"
        report_line "START" "$CURRENT_STEP"
        BOX_EXIT=0
        "$ENV_PYTHON" "$PROJECT_DIR/backend/admin/download_boxscore_traditional_v3.py" --season "$SEASON" --repo-dir "$REPO_DIR" --include-today || BOX_EXIT=$?
        if [ "$BOX_EXIT" -eq 0 ]; then
            report_line "SUCCESS" "$CURRENT_STEP"
        else
            report_line "WARN" "Some player box scores could not be downloaded (exit=$BOX_EXIT); continuing with the other games"
            printf "box_score\tplayer-box-scores\tdownload failed (exit=%s)\n" "$BOX_EXIT" >> "$INCOMPLETE_GAMES_FILE"
        fi
    fi
else
    echo "[run] BoxScoreTraditionalV3 update disabled; skipping"
    report_line "SKIPPED" "BoxScoreTraditionalV3 update skipped (ENABLE_BOX_SCORE_TRADITIONAL_V3=$ENABLE_BOX_SCORE_TRADITIONAL_V3)"
fi

echo "[run] Updating raw PBP for $SEASON (regular + playoffs)"
CURRENT_STEP="Update raw PBP (regular + playoffs) for $SEASON"
report_line "START" "$CURRENT_STEP"
PBP_EXIT=0
"$ENV_PYTHON" -m backend.admin.cli \
    --repo-dir "$REPO_DIR" \
    update-pbp-raw \
    --season "$SEASON" \
    --phase both \
    --target-source "$PBP_TARGET_SOURCE" \
    --no-backup \
    $([ "$DRY_RUN" = "1" ] && echo "--dry-run") || PBP_EXIT=$?
if [ "$PBP_EXIT" -eq 0 ]; then
    report_line "SUCCESS" "$CURRENT_STEP"
else
    report_line "FAILED" "${CURRENT_STEP} failed (exit=${PBP_EXIT})"
    report_line "WARN" "Continuing despite raw PBP update failure so downstream contribution steps can run"
    echo "[warn] raw PBP update failed (exit $PBP_EXIT); continuing so contributions can still be updated"
fi

echo "[run] Rebuilding PBP game states for PBP Analyze (regular)"
if [ "$PBP_EXIT" -eq 0 ]; then
    CURRENT_STEP="Build PBP Analyze game states (regular) for $SEASON"
    report_line "START" "$CURRENT_STEP"
    run_build_states regular
    report_line "SUCCESS" "$CURRENT_STEP"

    CURRENT_STEP="Build PBP timeline metrics (regular) for $SEASON"
    report_line "START" "$CURRENT_STEP"
    run_build_timeline_metrics regular
    report_line "SUCCESS" "$CURRENT_STEP"
else
    report_line "SKIPPED" "Build PBP Analyze game states (regular) skipped because raw PBP update failed"
    report_line "SKIPPED" "Build PBP timeline metrics (regular) skipped because raw PBP update failed"
fi

# Build playoff game_states only when postseason games exist in team_game_logs.
HAS_POSTSEASON="$(
"$ENV_PYTHON" - <<PY
import pandas as pd
from pathlib import Path
from backend.config import build_data_filename, get_canonical_data_relative_path

csv_path = Path(r"$REPO_DIR") / get_canonical_data_relative_path(build_data_filename("team_game_logs", "$SEASON"))
if not csv_path.exists():
    print("0")
    raise SystemExit(0)

df = pd.read_csv(csv_path, usecols=["game_type"], low_memory=False)
game_type = df["game_type"].astype(str).str.strip().str.lower().str.replace(" ", "_", regex=False)
has_postseason = bool(game_type.isin(["playoffs", "play_in"]).any())
print("1" if has_postseason else "0")
PY
)"

if [ "$HAS_POSTSEASON" = "1" ] && [ "$PBP_EXIT" -eq 0 ]; then
    echo "[run] Rebuilding PBP game states for PBP Analyze (playoffs)"
    CURRENT_STEP="Build PBP Analyze game states (playoffs) for $SEASON"
    report_line "START" "$CURRENT_STEP"
    run_build_states playoffs
    report_line "SUCCESS" "$CURRENT_STEP"

    CURRENT_STEP="Build PBP timeline metrics (playoffs) for $SEASON"
    report_line "START" "$CURRENT_STEP"
    run_build_timeline_metrics playoffs
    report_line "SUCCESS" "$CURRENT_STEP"
elif [ "$HAS_POSTSEASON" = "1" ]; then
    report_line "SKIPPED" "Build PBP Analyze game states (playoffs) skipped because raw PBP update failed"
    report_line "SKIPPED" "Build PBP timeline metrics (playoffs) skipped because raw PBP update failed"
else
    echo "[run] No playoff/play-in games found for $SEASON yet; skipping playoff game-state build"
    report_line "SKIPPED" "Build PBP Analyze game states (playoffs) skipped; no playoff/play-in games for $SEASON"
    report_line "SKIPPED" "Build PBP timeline metrics (playoffs) skipped; no playoff/play-in games for $SEASON"
fi

# Game-state files are GitHub Release files, not git files (since 2026-12-10).
# Upload the changed ones before the data commit, so that the Render cache clear
# after the commit also makes the website load the new game states.
if [ "$PBP_EXIT" -eq 0 ]; then
    run_step \
        "Publish game states to GitHub release (regular) for $SEASON" \
        "$ENV_PYTHON" -m backend.admin.cli --repo-dir "$REPO_DIR" publish-game-states --season "$SEASON" --phase regular $([ "$DRY_RUN" = "1" ] && echo "--dry-run")

    if [ "$HAS_POSTSEASON" = "1" ]; then
        run_step \
            "Publish game states to GitHub release (playoffs) for $SEASON" \
            "$ENV_PYTHON" -m backend.admin.cli --repo-dir "$REPO_DIR" publish-game-states --season "$SEASON" --phase playoffs $([ "$DRY_RUN" = "1" ] && echo "--dry-run")
    fi
else
    report_line "SKIPPED" "Publish game states to GitHub release skipped because raw PBP update failed"
fi

echo "[run] Building situational game logs for $SEASON"
if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] Skipping situational game-log build"
    report_line "SKIPPED" "Situational game-log build skipped due to dry run"
else
    run_step \
        "Build situational game logs (garbage_filtered + clutch) for $SEASON" \
        "$ENV_PYTHON" "$PROJECT_DIR/backend/admin/build_situational_gamelogs.py" --season "$SEASON" --repo-dir "$REPO_DIR" --incremental --scope-state-mode pre
fi

# Compare the finished data with the official box score. Games with a problem stay on
# the website with a warning (data_quality/game_warnings_<season>.json, part of the
# commit below). It also compares our games with the NBA schedule: a final game that is
# not in our data is listed on the website without an analysis. New problems, missing
# games and fixed games also go to the report and to a Mac notification.
if [ "$DRY_RUN" != "1" ]; then
    CURRENT_STEP="Check game data against the box score for $SEASON"
    report_line "START" "$CURRENT_STEP"
    DATA_CHECK_EXIT=0
    DATA_CHECK_OUTPUT="$("$ENV_PYTHON" -m backend.admin.cli --repo-dir "$REPO_DIR" check-game-data --season "$SEASON" --state-file "$UPDATE_STATE_DIR/reported_data_problems_${SEASON}.txt" 2>&1)" || DATA_CHECK_EXIT=$?
    printf "%s\n" "$DATA_CHECK_OUTPUT"
    if [ "$DATA_CHECK_EXIT" -ne 0 ]; then
        report_line "WARN" "Game data check could not run (exit=${DATA_CHECK_EXIT})"
        notify "Extra Pass: data check failed" "Missing games were not checked. See reports/update${REPORT_DATE}.txt"
    else
        report_line "SUCCESS" "$CURRENT_STEP"
    fi
    if printf "%s\n" "$DATA_CHECK_OUTPUT" | grep -q '^\[data-check\] SCHEDULE_FAILED '; then
        report_line "WARN" "Could not read the NBA schedule, so missing games were not checked"
        notify "Extra Pass: schedule check failed" "Missing games were not checked. See reports/update${REPORT_DATE}.txt"
    fi
    # Report lines and one notification for each kind of result (KNOWN lines are skipped).
    report_check_results() {
        local kind="$1" status="$2" label="$3" title="$4"
        local lines line count
        lines="$(printf "%s\n" "$DATA_CHECK_OUTPUT" | sed -n "s/^\[data-check\] ${kind} //p")"
        [ -n "$lines" ] || return 0
        while IFS= read -r line; do
            report_line "$status" "$label: $line"
        done <<< "$lines"
        count="$(printf "%s\n" "$lines" | grep -c .)"
        # For example "2026-12-30 HOU@GSW, 2026-12-30 LAL@SAC"
        notify "$title ($count)" "$(printf "%s\n" "$lines" | awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')"
    }
    report_check_results MISSING WARN "Game missing from our data" "Extra Pass: games missing"
    report_check_results PROBLEM WARN "Game data problem" "Extra Pass: data problems"
    report_check_results FIXED INFO "Game fixed" "Extra Pass: games fixed"
fi

# Commit/push data updates immediately (before interpretations)
TODAY="$(date +%Y-%m-%d)"
MSG="Update ${SEASON} data (${TODAY})"
echo "[run] Commit + push data updates if needed"
run_step \
    "Commit and push data updates to GitHub (message: $MSG)" \
    "$ENV_PYTHON" -m backend.admin.cli --repo-dir "$REPO_DIR" commit-and-push --message "$MSG" $([ "$DRY_RUN" = "1" ] && echo "--dry-run")

if [ "$DRY_RUN" != "1" ]; then
    refresh_render_cache_after_publish \
        "data updates for $SEASON" \
        "team_game_logs/team_game_logs_${SEASON}.csv" \
        "linescores/linescores_${SEASON}.csv" \
        "box_score_advanced/box_score_advanced_${SEASON}.csv" \
        "team_game_logs/team_game_logs_garbage_filtered_${SEASON}.csv" \
        "team_game_logs/team_game_logs_clutch_${SEASON}.csv" \
        "box_score_advanced/box_score_advanced_garbage_filtered_${SEASON}.csv" \
        "box_score_advanced/box_score_advanced_clutch_${SEASON}.csv" \
        "data_quality/game_warnings_${SEASON}.json"
fi

echo "[run] Regenerating contributions for $SEASON (all scopes)"
if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] Skipping contribution regeneration"
    report_line "SKIPPED" "Contribution regeneration skipped due to dry run"
else
    run_step \
        "Regenerate contributions (scope=all) for $SEASON" \
        "$ENV_PYTHON" "$PROJECT_DIR/backend/admin/generate_contributions.py" --season "$SEASON" --repo-dir "$REPO_DIR" --data-scope all --incremental
    run_step \
        "Regenerate contributions (scope=garbage_filtered) for $SEASON" \
        "$ENV_PYTHON" "$PROJECT_DIR/backend/admin/generate_contributions.py" --season "$SEASON" --repo-dir "$REPO_DIR" --data-scope garbage_filtered --incremental
    run_step \
        "Regenerate contributions (scope=clutch) for $SEASON" \
        "$ENV_PYTHON" "$PROJECT_DIR/backend/admin/generate_contributions.py" --season "$SEASON" --repo-dir "$REPO_DIR" --data-scope clutch --incremental
fi

echo "[run] Commit + push contribution updates if needed"
CONTRIB_MSG="Update ${SEASON} contributions (${TODAY})"
run_step \
    "Commit and push contribution updates to GitHub (message: $CONTRIB_MSG)" \
    "$ENV_PYTHON" -m backend.admin.cli --repo-dir "$REPO_DIR" commit-and-push --message "$CONTRIB_MSG" $([ "$DRY_RUN" = "1" ] && echo "--dry-run")

if [ "$DRY_RUN" != "1" ]; then
    refresh_render_cache_after_publish \
        "contribution updates for $SEASON" \
        "contributions/contributions_${SEASON}.json" \
        "contributions/contributions_garbage_filtered_${SEASON}.json" \
        "contributions/contributions_clutch_${SEASON}.json"
fi

INTERP_EXIT=0
INTERP_COMMIT_EXIT=0
if [ "$ENABLE_INTERPRETATIONS" = "1" ]; then
    echo "[run] Generating LLM interpretations for new games"
    if [ "$DRY_RUN" = "1" ]; then
        echo "[dry-run] Skipping interpretation generation"
        report_line "SKIPPED" "Generate LLM interpretations skipped due to dry run"
    else
        CURRENT_STEP="Generate LLM interpretations for $SEASON"
        report_line "START" "$CURRENT_STEP"
        if "$ENV_PYTHON" -m backend.admin.cli --repo-dir "$REPO_DIR" generate-interpretations --season "$SEASON" --current --incremental; then
            report_line "SUCCESS" "$CURRENT_STEP"
        else
            INTERP_EXIT=$?
            report_line "FAILED" "${CURRENT_STEP} failed (exit=${INTERP_EXIT})"
            report_line "WARN" "Continuing despite interpretation generation failure so data/contribution updates remain published"
            echo "[warn] Interpretation generation failed with exit code $INTERP_EXIT; continuing."
        fi
    fi

    echo "[run] Commit + push interpretation updates if needed"
    INTERP_MSG="Update ${SEASON} interpretations (${TODAY})"
    CURRENT_STEP="Commit and push interpretation updates to GitHub (message: $INTERP_MSG)"
    report_line "START" "$CURRENT_STEP"
    INTERP_COMMIT_EXIT=0
    "$ENV_PYTHON" -m backend.admin.cli --repo-dir "$REPO_DIR" commit-and-push --message "$INTERP_MSG" $([ "$DRY_RUN" = "1" ] && echo "--dry-run") || INTERP_COMMIT_EXIT=$?
    if [ "$INTERP_COMMIT_EXIT" -eq 0 ]; then
        report_line "SUCCESS" "$CURRENT_STEP"
        if [ "$DRY_RUN" != "1" ]; then
            refresh_render_cache_after_publish \
                "interpretation updates for $SEASON" \
                "interpretations/gamesummaries_${SEASON}_2018-25.json"
        fi
    else
        report_line "FAILED" "${CURRENT_STEP} failed (exit=${INTERP_COMMIT_EXIT})"
        report_line "WARN" "Continuing despite interpretation commit/push failure; core morning update already completed"
        echo "[warn] Interpretation commit/push failed with exit code $INTERP_COMMIT_EXIT; continuing."
    fi
else
    echo "[run] Interpretation generation disabled; skipping interpretation update steps"
    report_line "SKIPPED" "Generate LLM interpretations skipped (ENABLE_INTERPRETATIONS=$ENABLE_INTERPRETATIONS)"
    report_line "SKIPPED" "Commit and push interpretation updates skipped (ENABLE_INTERPRETATIONS=$ENABLE_INTERPRETATIONS)"
fi

SITE_EXIT=0
if [ "$DRY_RUN" != "1" ]; then
    CURRENT_STEP="Check that the website shows all games for $SEASON"
    confirm_live_site || SITE_EXIT=$?
    SITE_NOTICE="$UPDATE_STATE_DIR/site_notice_${REPORT_DATE}"
    if [ "$SITE_EXIT" -ne 0 ] && [ ! -f "$SITE_NOTICE" ]; then
        find "$UPDATE_STATE_DIR" -maxdepth 1 -name 'site_notice_*' -delete 2>/dev/null || true
        : > "$SITE_NOTICE"
        notify "Extra Pass: website is not up to date" "The data is saved, but the website does not show all games. See reports/update${REPORT_DATE}.txt"
    fi
fi

# Tell the scheduler whether to run again soon (see the CONFIG section).
if [ "$DRY_RUN" != "1" ]; then
    INCOMPLETE_IDS=""
    if [ -s "$INCOMPLETE_GAMES_FILE" ]; then
        INCOMPLETE_IDS="$(cut -f2 "$INCOMPLETE_GAMES_FILE" | sort -u | tr '\n' ' ' | sed 's/ *$//')"
    fi
    if [ -n "$INCOMPLETE_IDS" ] || [ "$PBP_EXIT" -ne 0 ] || [ "$SITE_EXIT" -ne 0 ]; then
        printf "%s\n" "$REPORT_DATE" > "$RETRY_MARKER"
        report_line "WARN" "Data not complete yet (games: ${INCOMPLETE_IDS:-none listed}; raw PBP exit=${PBP_EXIT}; website check exit=${SITE_EXIT}). Automatic retry about every ${RETRY_INTERVAL_MINUTES} minutes until complete. Details: $INCOMPLETE_GAMES_FILE"
    else
        rm -f "$RETRY_MARKER"
    fi
fi

if [ "$INTERP_EXIT" -ne 0 ] || [ "$INTERP_COMMIT_EXIT" -ne 0 ]; then
    report_line "WARN" "Daily update finished with interpretation warnings (generation_exit=${INTERP_EXIT} commit_exit=${INTERP_COMMIT_EXIT})"
elif [ "$START_HOUR" -lt "$RUN_HOUR" ]; then
    # Deliberately not the "Daily update finished successfully" marker that
    # run_daily_update_if_due.sh looks for, so the scheduled run still happens.
    report_line "SUCCESS" "Early update finished successfully (started before ${RUN_HOUR}:00; scheduled run will still execute)"
else
    report_line "SUCCESS" "Daily update finished successfully"
fi
