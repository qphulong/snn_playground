#!/bin/bash
# poll the latest version of qphulong/ann-backend-triplet-fingerprints (v108) until it ends; never cancels
cd "$(dirname "$0")"
while true; do
  s=$(../../venv/bin/python -c "import launch; print(launch.status('qphulong/ann-backend-triplet-fingerprints'))" 2>&1 | tail -1)
  echo "$(date +%H:%M:%S) v108 $s"
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*|*FAIL*) break;; esac
  sleep 120
done
