#!/bin/bash
# lab_05 night queue F: control for pdiag - random sparse routing at the same size (H 80, inh 0.29, k 8).
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night_heartbeat.log
echo "$(date +%T) START sp80" >> $HB
$PY wta_screen.py sp80 80 0.29 20 alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8 init=sparse > results/logs/sp80.log 2>&1
echo "$(date +%T) END sp80 exit $? | $(grep -E '\] weights ' results/logs/sp80.log | sed 's/.*weights *//')" >> $HB
$PY join_heads.py b0b1_sp80 b0,b1,sp80 > results/logs/joins_night_f.log 2>&1
echo "$(date +%T) ALL DONE F exit $?" >> $HB
