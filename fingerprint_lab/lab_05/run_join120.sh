#!/bin/bash
# lab_05 joins of the three sp120 routings (user: "ok join both, go", 2026-11-08). Weights only. One at a time.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/join120_heartbeat.log
for spec in "sp120x2 sp120,sp120_s1" "sp120x3 sp120,sp120_s1,sp120_s2"; do
  set -- $spec
  echo "$(date +%T) START $1 ($2)" >> $HB
  $PY join_heads.py $1 $2 > results/logs/join_$1.log 2>&1
  echo "$(date +%T) END $1 exit $? | $(tail -2 results/logs/join_$1.log | tr '\n' ' ')" >> $HB
done
echo "$(date +%T) ALL DONE JOIN120" >> $HB
