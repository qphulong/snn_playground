#!/bin/bash
# lab_05 night queue B: idea 3 (mean + spread of the weight snapshots). Waits for queue A.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night_heartbeat.log
until grep -q "ALL DONE A" $HB; do sleep 30; done
COM="alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8"
run() { name=$1; seed=$2; shift 2
  if [ -f results/wta_screen_spread_$name.json ]; then echo "$(date +%T) SKIP $name (done)" >> $HB; return; fi
  echo "$(date +%T) START $name" >> $HB
  $PY wta_screen_spread.py $name 24 1 20 init=sparse$seed $COM "$@" > results/logs/$name.log 2>&1
  echo "$(date +%T) END $name exit $? | $(grep -E '\] (weights|spread|mean_spread) ' results/logs/$name.log | sed 's/.*\] //' | tr '\n' ';')" >> $HB; }
run sp_b0 ""
run sp_b1 1
run sp_b2 2
echo "$(date +%T) SPREAD RUNS DONE, join" >> $HB
$PY join_spread.py trio sp_b0,sp_b1,sp_b2 > results/logs/join_spread_trio.log 2>&1
echo "$(date +%T) ALL DONE B exit $?" >> $HB
