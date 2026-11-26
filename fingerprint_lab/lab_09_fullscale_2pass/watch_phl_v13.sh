#!/bin/bash
# poll the latest version of phlongquan/ann-backend-triplet-fingerprints (phl-v13) until it ends; never cancels
cd "$(dirname "$0")"
while true; do
  s=$(../../venv/bin/python -c "import launch; print(launch.status('phlongquan/ann-backend-triplet-fingerprints'))" 2>&1 | tail -1)
  echo "$(date +%H:%M:%S) phl-v13 $s"
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*|*FAIL*) break;; esac
  sleep 120
done
