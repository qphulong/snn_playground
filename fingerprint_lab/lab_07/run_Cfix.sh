#!/bin/bash
# lab_07: C with fixed (non-plastic) recurrent weights, one run at a time.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/Cfix_heartbeat.log
hb() { echo "$(date +%T) $*" >> $HB; }
run() { name=$1; shift
  hb "START $name | $*"; $PY ei_screen.py $name kind=C plastic_rec=0 "$@" > results/logs/$name.log 2>&1
  hb "END $name exit $? | $(grep -E '\] (weights|input|full) ' results/logs/$name.log | sed 's/.*\] //' | tr '\n' ' ')"; }
hb "=== Cfix start"
run C_fix_s0 seed=0
run C_fix_all_s0 seed=0 in_frac=1.0
hb "=== Cfix done"
