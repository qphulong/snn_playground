#!/bin/bash
# lab_13 phase 1: build online-rule features for the 6000 screen clips, then score every arm vs C2 / lagged C2.
# Local only (no Kaggle). Needs the user's go. ~15 min build + ~12 min score on 4 CPUs.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/heartbeat.log
echo "$(date '+%F %T') START phase1 build" >> $HB
$PY online13.py build > results/logs/build.log 2>&1 || { echo "$(date '+%F %T') FAIL build" >> $HB; exit 1; }
echo "$(date '+%F %T') END build / START score" >> $HB
$PY online13.py score > results/logs/score.log 2>&1 || { echo "$(date '+%F %T') FAIL score" >> $HB; exit 1; }
echo "$(date '+%F %T') END phase1" >> $HB
