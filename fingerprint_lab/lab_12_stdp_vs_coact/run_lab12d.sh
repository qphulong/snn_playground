#!/bin/bash
# lab_12 phase D: capacity = H48 trio (routing seeds 0..2) and H96 trio; after run_lab12c.sh.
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
until grep -q "=== run_lab12c.sh done" $HB; do sleep 30; done
hb "=== run_lab12d.sh start"
arm H48_s1 48 1.0 init=sparse1
arm H48_s2 48 1.0 init=sparse2
J() { [ -f results/join_join$1.json ] || { $PY join_heads.py join$1 $2 >> results/logs/joins.log 2>&1; hb "JOIN $1 exit $? | $(grep "^join$1 " results/logs/joins.log | tail -1 | cut -c1-150)"; }; }
J H48 H48_s0,H48_s1,H48_s2
arm H96_s0 96 1.0 init=sparse
arm H96_s1 96 1.0 init=sparse1
arm H96_s2 96 1.0 init=sparse2
J H96 H96_s0,H96_s1,H96_s2
hb "=== run_lab12d.sh done"
