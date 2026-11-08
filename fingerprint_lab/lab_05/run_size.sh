#!/bin/bash
# lab_05 size push (user: "push size further on the screen", 2026-11-07): random sparse routing (k 8, seed 0),
# total inhibition held at about 23 (inh = 23 / (H - 1)), 20 Hz. One run at a time.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/size_heartbeat.log
COM="alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8 init=sparse"
run() { name=$1; H=$2; inh=$3
  if [ -f results/wta_screen_$name.json ]; then echo "$(date +%T) SKIP $name" >> $HB; return; fi
  echo "$(date +%T) START $name H $H inh $inh" >> $HB
  $PY wta_screen.py $name $H $inh 20 $COM > results/logs/$name.log 2>&1
  echo "$(date +%T) END $name exit $? | $(grep -E '\] weights ' results/logs/$name.log | sed 's/.*weights *//')" >> $HB; }
run sp120 120 0.1933
run sp160 160 0.1447
run sp240 240 0.0962
echo "$(date +%T) ALL DONE SIZE" >> $HB
