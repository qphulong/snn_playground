#!/bin/bash
# lab_05 step 1b: k1 with tau 60 ms (user approved 2026-11-06). Waits for run_step1.sh to finish.
cd "$(dirname "$0")"
until grep -q "ALL DONE" results/logs/step1_heartbeat.log; do sleep 30; done
PY=../../venv/bin/python
echo "$(date +%T) START k1t60" >> results/logs/step1_heartbeat.log
$PY wta_screen.py k1t60 24 1 20 init=sparse alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8 \
  taupre=60 taupost=60 tau_x=300 tau_y=375 > results/logs/k1t60.log 2>&1
echo "$(date +%T) END k1t60 exit $?" >> results/logs/step1_heartbeat.log
