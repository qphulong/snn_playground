#!/bin/bash
# lab_05 size seeds (user: "ok routing seeds of 120, go", 2026-11-08): sp120 with routing seeds 1 and 2,
# same settings as sp120 (H 120, inh 0.1933, 20 Hz). One run at a time.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/size_seeds_heartbeat.log
COM="alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8"
run() { name=$1; seed=$2
  if [ -f results/wta_screen_$name.json ]; then echo "$(date +%T) SKIP $name" >> $HB; return; fi
  echo "$(date +%T) START $name H 120 inh 0.1933 init=sparse$seed" >> $HB
  $PY wta_screen.py $name 120 0.1933 20 $COM init=sparse$seed > results/logs/$name.log 2>&1
  echo "$(date +%T) END $name exit $? | $(grep -E '\] weights ' results/logs/$name.log | sed 's/.*weights *//')" >> $HB; }
run sp120_s1 1
run sp120_s2 2
echo "$(date +%T) ALL DONE SIZE SEEDS" >> $HB
