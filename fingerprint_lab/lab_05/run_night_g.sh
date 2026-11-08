#!/bin/bash
# lab_05 night queue G: idea 5 on sp80 (best single network): routing seeds 1, 2, then joins.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night_heartbeat.log
COM="alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8"
for s in 1 2; do
  echo "$(date +%T) START sp80_s$s" >> $HB
  $PY wta_screen.py sp80_s$s 80 0.29 20 $COM init=sparse$s > results/logs/sp80_s$s.log 2>&1
  echo "$(date +%T) END sp80_s$s exit $? | $(grep -E '\] weights ' results/logs/sp80_s$s.log | sed 's/.*weights *//')" >> $HB
done
$PY join_heads.py sp80x3 sp80,sp80_s1,sp80_s2 sp80x2 sp80,sp80_s1 > results/logs/joins_night_g.log 2>&1
echo "$(date +%T) ALL DONE G exit $?" >> $HB
