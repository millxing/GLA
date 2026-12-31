#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Users/robschoen/Dropbox/CC/GLA"
REPORTS_DIR="$PROJECT_DIR/reports"
UPDATER="$PROJECT_DIR/backend/admin/scripts/update_and_push.sh"
LOG_FILE="/Users/robschoen/Library/Logs/nba-data-update.log"
RUN_HOUR="${RUN_HOUR:-6}"
LOCK_DIR="/tmp/gla-nba-data-update.lock"
LOCK_PID_FILE="$LOCK_DIR/pid"
# launchd starts this wrapper at 6:00 and 6:20 and every RETRY_INTERVAL_MINUTES
# (install_nba_update_launchagent.sh). It starts the updater only when:
#   - today has no "Daily update finished successfully" yet, or
#   - the last run left games not complete (update_and_push.sh writes
#     RETRY_MARKER with today's date).
# MAX_AUTO_RUNS_PER_DAY stops endless retries (for example, when the NBA never
# fixes a feed); the 6:00 run on the next day tries again.
UPDATE_STATE_DIR="${GLA_UPDATE_STATE_DIR:-$HOME/Library/Application Support/GLA/nba-data-update}"
RETRY_MARKER="$UPDATE_STATE_DIR/retry_needed"
MAX_AUTO_RUNS_PER_DAY="${MAX_AUTO_RUNS_PER_DAY:-48}"
# When the updater keeps failing, no data check runs, so tell the user (once a day,
# from this automatic run on; one or two failures are often only a network problem).
NOTIFY_AFTER_AUTO_RUNS="${NOTIFY_AFTER_AUTO_RUNS:-3}"

now_hour="$(date +%H)"
today="$(date +%Y%m%d)"
report_file="$REPORTS_DIR/update${today}.txt"

log_line() {
    (printf "%s | %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$1" >> "$LOG_FILE") 2>/dev/null || true
}

notify() {
    osascript -e 'on run argv' -e 'display notification (item 2 of argv) with title (item 1 of argv)' -e 'end run' \
        "$1" "$2" >/dev/null 2>&1 || true
}

mkdir -p "$REPORTS_DIR"
mkdir -p "$(dirname "$LOG_FILE")" 2>/dev/null || true

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
    existing_pid="$(cat "$LOCK_PID_FILE" 2>/dev/null || true)"
    if [ -n "$existing_pid" ] && kill -0 "$existing_pid" 2>/dev/null; then
        log_line "Skipping daily updater wrapper; another updater run is already active (pid=$existing_pid)"
        exit 0
    fi
    rm -rf "$LOCK_DIR"
    if ! mkdir "$LOCK_DIR" 2>/dev/null; then
        log_line "Skipping daily updater wrapper; could not acquire updater lock"
        exit 0
    fi
fi
printf "%s\n" "$$" > "$LOCK_PID_FILE" 2>/dev/null || true
cleanup_lock() {
    rm -f "$LOCK_PID_FILE" 2>/dev/null || true
    rmdir "$LOCK_DIR" 2>/dev/null || true
}
trap cleanup_lock EXIT

if [ "${FORCE_RUN:-0}" != "1" ]; then
    # Quiet exits below: launchd calls this wrapper often, so log only real decisions.
    if [ "$now_hour" -lt "$RUN_HOUR" ]; then
        exit 0
    fi

    reason=""
    if ! { [ -f "$report_file" ] && grep -q "Daily update finished successfully" "$report_file"; }; then
        reason="no successful run yet today"
    elif [ -f "$RETRY_MARKER" ] && [ "$(cat "$RETRY_MARKER" 2>/dev/null)" = "$today" ]; then
        reason="retry: games not complete in the last run"
    else
        exit 0
    fi

    mkdir -p "$UPDATE_STATE_DIR"
    runs_file="$UPDATE_STATE_DIR/auto_runs_${today}"
    find "$UPDATE_STATE_DIR" -maxdepth 1 -name 'auto_runs_*' ! -name "auto_runs_${today}*" -delete 2>/dev/null || true
    runs="$(cat "$runs_file" 2>/dev/null || echo 0)"
    case "$runs" in ''|*[!0-9]*) runs=0 ;; esac
    if [ "$runs" -ge "$MAX_AUTO_RUNS_PER_DAY" ]; then
        if [ ! -f "${runs_file}.stopped" ]; then
            : > "${runs_file}.stopped"
            notify "Extra Pass: updates stopped for today" "$runs runs, still not complete. The next try is at 6:00 tomorrow."
            log_line "WARNING: stopped automatic runs for $today after $runs runs ($reason). The 6:00 run tomorrow tries again; FORCE_RUN=1 runs now."
            printf "%s | WARN | Stopped automatic runs after %s runs today (%s). The 6:00 run tomorrow tries again.\n" \
                "$(date '+%Y-%m-%d %H:%M:%S')" "$runs" "$reason" >> "$report_file" 2>/dev/null || true
        fi
        exit 0
    fi
    runs=$((runs + 1))
    printf "%s\n" "$runs" > "$runs_file"
    log_line "Starting updater ($reason; automatic run $runs of max $MAX_AUTO_RUNS_PER_DAY today)"
fi

exit_code=0
/bin/bash "$UPDATER" || exit_code=$?
if [ "$exit_code" -ne 0 ] && [ "${FORCE_RUN:-0}" != "1" ] && [ "$runs" -ge "$NOTIFY_AFTER_AUTO_RUNS" ] \
    && [ ! -f "${runs_file}.failure_notice" ]; then
    : > "${runs_file}.failure_notice"
    log_line "WARNING: the updater failed (exit=$exit_code, automatic run $runs today)"
    notify "Extra Pass: update keeps failing" "The website may be missing games. See reports/update${today}.txt"
fi
exit "$exit_code"
