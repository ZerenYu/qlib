#!/usr/bin/env bash
# Entry point for the auto-upgrade pipeline. Runs from any directory.
# Usage: bash automation/run.sh [--test-days 30] [--metric ...] [--dry-run]
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
# Run from /tmp so Python imports the installed pyqlib package, not the
# uncompiled source tree at $REPO/qlib (which lacks the C extensions).
cd /tmp
exec python "$REPO/automation/auto_upgrade.py" "$@"
