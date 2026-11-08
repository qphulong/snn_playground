#!/bin/bash
# lab_05 step 1: 7 screen runs, one after another (KERNELS_PLAN.md section 3). Logs in results/logs/.
cd "$(dirname "$0")"
PY=../../venv/bin/python
BASE="init=sparse alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8"
run() { name=$1; target=$2; seed=$3; shift 3
  echo "$(date +%T) START $name" >> results/logs/step1_heartbeat.log
  $PY wta_screen.py $name 24 1 $target ${BASE/init=sparse/init=sparse$seed} "$@" > results/logs/$name.log 2>&1
  echo "$(date +%T) END $name exit $?" >> results/logs/step1_heartbeat.log; }
run b0 20 ""
run b1 20 1
run b2 20 2
run k2 10 1 taupre=40 taupost=40 tau_x=200 tau_y=250
run k3 5 2 taupre=100 taupost=100 tau_x=500 tau_y=625
run r2 10 1
run r3 5 2
echo "$(date +%T) ALL DONE" >> results/logs/step1_heartbeat.log
