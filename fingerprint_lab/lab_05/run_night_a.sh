#!/bin/bash
# lab_05 night queue A (user approved ideas 1-5, 2026-11-06): screen runs for ideas 1, 2, 4, then their joins.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night_heartbeat.log
COM="alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05"
run() { name=$1; H=$2; inh=$3; target=$4; shift 4
  if [ -f results/wta_screen_$name.json ]; then echo "$(date +%T) SKIP $name (done)" >> $HB; return; fi
  echo "$(date +%T) START $name" >> $HB
  $PY wta_screen.py $name $H $inh $target $COM "$@" > results/logs/$name.log 2>&1
  echo "$(date +%T) END $name exit $? | $(grep -E '\] weights ' results/logs/$name.log | sed 's/.*weights *//')" >> $HB; }
P16="n_epochs=16 snap_from=8"; P32="n_epochs=32 snap_from=16"
# idea 1: different taus, all at 20 Hz
run t40r20  24 1 20 init=sparse1 $P16 taupre=40 taupost=40 tau_x=200 tau_y=250
run t100r20 24 1 20 init=sparse2 $P16 taupre=100 taupost=100 tau_x=500 tau_y=625
run t30r20  24 1 20 init=sparse1 $P16 taupre=30 taupost=30 tau_x=150 tau_y=187.5
# idea 2: convergence, 32 passes
run k2p32 24 1 10 init=sparse1 $P32 taupre=40 taupost=40 tau_x=200 tau_y=250
run k3p32 24 1 5  init=sparse2 $P32 taupre=100 taupost=100 tau_x=500 tau_y=625
run b0p32 24 1 20 init=sparse  $P32
# idea 4: distance routing (lab_04 s8_diag1_inh03)
run diag 80 0.29 20 init=diag1 $P16
echo "$(date +%T) RUNS DONE, joins" >> $HB
$PY join_heads.py \
  tau_20_40_100r20 b0,t40r20,t100r20 \
  tau_20_30_100r20 b0,t30r20,t100r20 \
  tau_20_40r20_b2  b0,t40r20,b2 \
  multi_p32 b0,k2p32,k3p32 \
  b0b1_diag b0,b1,diag \
  b0_diag b0,diag > results/logs/joins_night_a.log 2>&1
echo "$(date +%T) ALL DONE A exit $?" >> $HB
