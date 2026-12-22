#!/bin/bash
# lab_12 phase E: capacity trend = H192 single seed; after run_lab12d.sh.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/heartbeat.log
CACHE=cache_j6x8000_mel20/zca20
IG=$($PY -c "import json; print(json.load(open('results/in_gain_cache_j6x8000_mel20.json'))['in_gain'])")
BASE="tau_vth=2000 vth_jump=0.05 n_epochs=2 snap_from=1"
hb() { echo "$(date '+%F %T') $*" >> $HB; }
arm() {
  local n=$1 h=$2 inh=$3; shift 3
  [ -f results/wta_screen_$n.json ] && { hb "SKIP $n"; return; }
  hb "START $n ($h $inh $*)"
  $PY -u wta_screen.py $n $h $inh 20 $BASE lr=0.25 alpha=0.75 cache=$CACHE in_gain=$IG "$@" > results/logs/$n.log 2>&1
  hb "END $n exit $? | $(grep -E '\] (exc_scale|weights|input) ' results/logs/$n.log | sed 's/.*\] //' | tr -s ' ' | tr '\n' ';')"
}
until grep -q "=== run_lab12d.sh done" $HB; do sleep 30; done
hb "=== run_lab12e.sh start"
J() { [ -f results/join_join$1.json ] || { $PY join_heads.py join$1 $2 >> results/logs/joins.log 2>&1; hb "JOIN $1 exit $? | $(grep "^join$1 " results/logs/joins.log | tail -1 | cut -c1-150)"; }; }
arm H192_s0 192 1.0 init=sparse
hb "=== run_lab12e.sh done"
