#!/bin/bash
# Read-only. Never deletes, moves or archives user data.
set -euo pipefail
printf '\nActive jobs (verify previous experiment complete):\n'
squeue -u "$USER" || true
printf '\nQuota:\n'; arc.quota || true
printf '\nHome usage (including hidden entries):\n'
du -x -h --max-depth=1 "$HOME" 2>/dev/null | sort -h || true
printf '\nScratch usage (top level):\n'
du -x -h --max-depth=1 "/scratch/$USER" 2>/dev/null | sort -h || true
printf '\nDo not delete $HOME, hidden dotfiles, active environments, SSH keys or the old experiment before verifying an independent copy. See docs/ARC_STORAGE.md.\n'
