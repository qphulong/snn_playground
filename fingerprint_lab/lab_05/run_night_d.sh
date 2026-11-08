#!/bin/bash
# lab_05 night queue D: idea 4 more kinds: shuffled-order distance routing (pdiag1, H 80, inh 0.29). Waits for C.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night_heartbeat.log
until grep -q "ALL DONE C" $HB; do sleep 30; done
echo "$(date +%T) START pdiag" >> $HB
$PY wta_screen.py pdiag 80 0.29 20 alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 init=pdiag1 n_epochs=16 snap_from=8 > results/logs/pdiag.log 2>&1
echo "$(date +%T) END pdiag exit $? | $(grep -E '\] weights ' results/logs/pdiag.log | sed 's/.*weights *//')" >> $HB
$PY join_heads.py b0b1_pdiag b0,b1,pdiag b0_diag_pdiag b0,diag,pdiag b0b1_diag_pdiag b0,b1,diag,pdiag > results/logs/joins_night_d.log 2>&1
echo "$(date +%T) ALL DONE D exit $?" >> $HB
