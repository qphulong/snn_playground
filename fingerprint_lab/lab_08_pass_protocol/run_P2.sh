#!/bin/bash
# lab_08_pass_protocol phase 2: 2-pass fingerprint (pass 2's mean weights) as a trio, exc fixed at L30's per seed
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/pp_heartbeat.log
BASE="tau_vth=2000 vth_jump=0.05 lr=0.25 alpha=0.75 cache=cache_j6x8000/zca20 n_epochs=2 snap_from=1"
EXC=(23.89635856356416 23.56475651536472 23.56475651536472)
INIT=(sparse sparse1 sparse2)
for s in 0 1 2; do
  n=P2_s$s
  [ -f results/wta_screen_$n.json ] && { echo "$(date '+%F %T') SKIP $n" >> $HB; continue; }
  echo "$(date '+%F %T') START $n" >> $HB
  $PY -u wta_screen.py $n 24 1.0 20 $BASE init=${INIT[$s]} exc=${EXC[$s]} > results/logs/$n.log 2>&1
  echo "$(date '+%F %T') END $n exit $? | $(grep -E '\] (weights|input) ' results/logs/$n.log | sed 's/.*\] //' | tr -s ' ' | tr '\n' ';')" >> $HB
done
$PY join_heads.py joinP2 P2_s0,P2_s1,P2_s2 >> results/logs/joins.log 2>&1
echo "$(date '+%F %T') JOIN P2 exit $? | $(grep '^joinP2 ' results/logs/joins.log | tail -1 | cut -c1-140)" >> $HB
