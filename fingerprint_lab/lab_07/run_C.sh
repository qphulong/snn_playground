#!/bin/bash
# lab_07 experiment C screen: E/I recurrent network (96 E / 24 I), one run at a time. Watchdog kills at 06:30.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/C_heartbeat.log
hb() { echo "$(date +%T) $*" >> $HB; }
run() { name=$1; shift
  if [ -f results/wta_screen_$name.json ] && grep -q '"sec"' results/wta_screen_$name.json; then hb "SKIP $name"; return; fi
  hb "START $name | $*"; $PY ei_screen.py $name kind=C "$@" > results/logs/$name.log 2>&1
  hb "END $name exit $? | $(grep -E '\] (weights|rec|weights_rec|input|full) ' results/logs/$name.log | sed 's/.*\] //' | tr '\n' ' ')"; }
hb "=== C start"
run C_s0 seed=0
run C_all_s0 seed=0 in_frac=1.0
run C_s1 seed=1
run C_s2 seed=2
$PY join_heads.py joinC_w C_s0,C_s1,C_s2 joinC_both C_s0@both,C_s1@both,C_s2@both >> results/logs/joins_C.log 2>&1
hb "JOIN: $(tail -2 results/logs/joins_C.log | cut -c1-140 | tr '\n' ' ')"
hb "=== C done"
