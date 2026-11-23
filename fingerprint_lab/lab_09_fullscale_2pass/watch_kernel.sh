#!/bin/bash
# watch_kernel.sh <owner/slug> <tag> [every_s]: poll the latest version's status until it ends; never cancels
cd "$(dirname "$0")"
while true; do
  s=$(../../venv/bin/python -c "import launch; print(launch.status('$1'))" 2>&1 | tail -1)
  echo "$(date +%H:%M:%S) $2 $s"
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*|*FAIL*) break;; esac
  sleep ${3:-300}
done
