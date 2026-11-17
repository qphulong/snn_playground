#!/bin/bash
# lab_07: F_sparse24 with persistent state across passes (mode=continuous), routing seeds 0/1/2 + join.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/P_heartbeat.log
hb() { echo "$(date +%T) $*" >> $HB; }
COMMON="tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8 alpha=0.75 lr=0.25 mode=continuous"
hb "=== P start"
for s in 0 1 2; do
  init=sparse; [ $s -gt 0 ] && init=sparse$s
  hb "START P_s$s | init=$init"
  $PY wta_screen.py P_s$s 24 1.0 20 $COMMON init=$init > results/logs/P_s$s.log 2>&1
  hb "END P_s$s exit $? | $(grep -E '(weights|input|full) +dims' results/logs/P_s$s.log | tail -3 | tr '\n' ' ')"
done
$PY join_heads.py joinP P_s0,P_s1,P_s2 > results/logs/joins_P.log 2>&1
hb "JOIN: $(tail -1 results/logs/joins_P.log | cut -c1-140)"
hb "=== P done"
