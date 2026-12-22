#!/bin/bash
# lab_12 phase F: compare12.py (trio vs C2 vs lagged C2, PCA 200 and 400) for the base, H48 and H96 trios; after run_lab12e.sh.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/heartbeat.log
hb() { echo "$(date '+%F %T') $*" >> $HB; }
until grep -q "=== run_lab12e.sh done" $HB; do sleep 30; done
hb "=== run_lab12f.sh start"
for a in "M20 M20_s0,M20_s1,M20_s2" "H48 H48_s0,H48_s1,H48_s2" "H96 H96_s0,H96_s1,H96_s2"; do
  set -- $a
  [ -f results/compare12_$1.json ] && grep -q c0_lag1_pca400 results/compare12_$1.json && { hb "SKIP compare $1"; continue; }
  hb "START compare $1"; $PY -u compare12.py $1 $2 > results/logs/compare12_$1.log 2>&1; hb "END compare $1 exit $?"
done
hb "=== run_lab12f.sh done"
