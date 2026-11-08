#!/bin/bash
# lab_05 night queue E: idea 5 on pdiag (best single network): two more input shuffles, then joins.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night_heartbeat.log
COM="alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8"
for s in 1 2; do
  echo "$(date +%T) START pdiag_s$s" >> $HB
  $PY wta_screen.py pdiag_s$s 80 0.29 20 $COM init=pdiag1s$s > results/logs/pdiag_s$s.log 2>&1
  echo "$(date +%T) END pdiag_s$s exit $? | $(grep -E '\] weights ' results/logs/pdiag_s$s.log | sed 's/.*weights *//')" >> $HB
done
$PY join_heads.py pdiag3 pdiag,pdiag_s1,pdiag_s2 b0b1_pdiags1 b0,b1,pdiag_s1 b0b1_pdiags2 b0,b1,pdiag_s2 \
  b0_pdiag_pdiags1 b0,pdiag,pdiag_s1 > results/logs/joins_night_e.log 2>&1
echo "$(date +%T) ALL DONE E exit $?" >> $HB
