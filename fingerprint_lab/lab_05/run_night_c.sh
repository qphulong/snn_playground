#!/bin/bash
# lab_05 night queue C: idea 4 last joins + idea 5 seed swaps. Waits for queue B.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night_heartbeat.log
until grep -q "ALL DONE B" $HB; do sleep 30; done
echo "$(date +%T) START C joins" >> $HB
$PY join_heads.py b0_t40_diag b0,t40r20,diag b0_t40_b2_diag b0,t40r20,b2,diag \
  b0b2_diag b0,b2,diag b1b2_diag b1,b2,diag > results/logs/joins_night_c.log 2>&1
echo "$(date +%T) END C joins exit $?" >> $HB
echo "$(date +%T) START t40r20s2" >> $HB
$PY wta_screen.py t40r20s2 24 1 20 alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 init=sparse2 n_epochs=16 snap_from=8 \
  taupre=40 taupost=40 tau_x=200 tau_y=250 > results/logs/t40r20s2.log 2>&1
echo "$(date +%T) END t40r20s2 exit $? | $(grep -E '\] weights ' results/logs/t40r20s2.log | sed 's/.*weights *//')" >> $HB
$PY join_heads.py b0b1_t40s2 b0,b1,t40r20s2 > results/logs/joins_night_c2.log 2>&1
echo "$(date +%T) ALL DONE C exit $?" >> $HB
