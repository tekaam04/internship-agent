#!/bin/bash
# daily_refresh.sh - refresh the listings every morning at 8:00 with a macOS LaunchAgent.
#
#   scripts/daily_refresh.sh print       show the filled-in plist, change nothing
#   scripts/daily_refresh.sh install     write it to ~/Library/LaunchAgents and start the schedule
#   scripts/daily_refresh.sh run         run the installed job now, to test it
#   scripts/daily_refresh.sh status      show whether it is loaded and the end of its log
#   scripts/daily_refresh.sh uninstall   stop the schedule and delete the plist
#
# Run install again after moving this folder or uv: the plist holds both paths.
set -euo pipefail

LABEL="local.internship-agent.refresh"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TEMPLATE="$REPO/scripts/daily-refresh.plist.template"
TARGET="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$REPO/data/refresh.log"
STARTUP_LOG="$HOME/Library/Logs/internship-agent-refresh.log"   # only if refresh.py can't start
DOMAIN="gui/$(id -u)"

# fill <file> - write the template there with this computer's paths. plutil sets
# the values, so spaces and characters such as & in a path are safe.
fill() {
  local uv
  uv="$(command -v uv)" || { echo "uv was not found. Install it first: https://docs.astral.sh/uv/" >&2; exit 1; }
  plutil -convert xml1 -o "$1" "$TEMPLATE"
  # On an array item, plutil -replace adds instead of replacing.
  plutil -remove ProgramArguments.0 "$1"
  plutil -insert ProgramArguments.0 -string "$uv" "$1"
  plutil -replace WorkingDirectory -string "$REPO" "$1"
  plutil -replace StandardOutPath -string "$STARTUP_LOG" "$1"
  plutil -replace StandardErrorPath -string "$STARTUP_LOG" "$1"
  plutil -lint -s "$1"
  if grep -q "__" "$1"; then echo "A placeholder was not filled in: $1" >&2; exit 1; fi
}

loaded() { launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; }

case "${1:-}" in
  print)
    tmp="$(mktemp)"
    trap 'rm -f "$tmp"' EXIT
    fill "$tmp"
    cat "$tmp"
    ;;
  install)
    mkdir -p "$(dirname "$TARGET")" "$(dirname "$STARTUP_LOG")"
    if loaded; then launchctl bootout "$DOMAIN/$LABEL"; fi
    fill "$TARGET"
    launchctl bootstrap "$DOMAIN" "$TARGET"
    echo "Installed. The list will refresh every day at 8:00. Log: $LOG"
    case "$REPO/" in "$HOME/Downloads/"*|"$HOME/Desktop/"*|"$HOME/Documents/"*)
      echo "Note: macOS protects the Downloads, Desktop, and Documents folders from background"
      echo "jobs, and this folder is in one of them. Test it now: scripts/daily_refresh.sh run"
      echo "Allow access if macOS asks. If status shows an exit code other than 0 or \"Operation"
      echo "not permitted\", move this folder elsewhere (such as $HOME/internship-agent) and"
      echo "install again from there."
    esac
    ;;
  run)
    launchctl kickstart "$DOMAIN/$LABEL"
    echo "Started. It takes a minute or two; then: scripts/daily_refresh.sh status"
    ;;
  status)
    if loaded; then launchctl print "$DOMAIN/$LABEL" | grep -E "^[[:space:]](state|runs|last exit code) ="
    else echo "Not loaded."; fi
    if [ -f "$LOG" ]; then echo "--- end of $LOG"; tail -n 8 "$LOG"; else echo "No log yet."; fi
    if [ -s "$STARTUP_LOG" ]; then echo "--- end of $STARTUP_LOG"; tail -n 8 "$STARTUP_LOG"; fi
    ;;
  uninstall)
    if loaded; then launchctl bootout "$DOMAIN/$LABEL"; fi
    rm -f "$TARGET" "$STARTUP_LOG"
    echo "Removed. Runs still refresh the list themselves when it is older than today."
    ;;
  *)
    sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
