#!/bin/bash
# lab_07 experiment B: per-neuron tau_h (and vth_rest) differences on F_sparse24. One run at a time.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/B_heartbeat.log
hb() { echo "$(date +%T) $*" >> $HB; }
run() { name=$1; shift
  if [ -f results/wta_screen_$name.json ] && grep -q '"sec"' results/wta_screen_$name.json; then hb "SKIP $name"; return; fi
  hb "START $name | $*"; $PY ei_screen.py $name kind=B "$@" > results/logs/$name.log 2>&1
  hb "END $name exit $? | $(grep -E '\] (weights|input) ' results/logs/$name.log | sed 's/.*\] //' | tr '\n' ' ')"; }
hb "=== B start"
run B_ref seed=0
for s in 0 1 2; do run B_tau_s$s seed=$s tau_h=20:150; done
$PY join_heads.py joinB_tau B_tau_s0,B_tau_s1,B_tau_s2 >> results/logs/joins_B.log 2>&1; hb "JOIN tau: $(tail -1 results/logs/joins_B.log | cut -c1-120)"
for s in 0 1 2; do run B_tauvth_s$s seed=$s tau_h=20:150 vth_rest=0.6:1.0; done
$PY join_heads.py joinB_tauvth B_tauvth_s0,B_tauvth_s1,B_tauvth_s2 >> results/logs/joins_B.log 2>&1; hb "JOIN tauvth: $(tail -1 results/logs/joins_B.log | cut -c1-120)"
hb "=== B done"
