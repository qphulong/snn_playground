#!/bin/bash
# lab_12 phase H (day run): idea 2 scoring (inpair12.py), idea 1 trios with weights over time + seq12.py readers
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
J() { [ -f results/join_join$1.json ] || { $PY join_heads.py join$1 $2 >> results/logs/joins.log 2>&1; hb "JOIN $1 exit $? | $(grep "^join$1 " results/logs/joins.log | tail -1 | cut -c1-150)"; }; }
step() { local n=$1; shift; hb "START $n"; $PY -u "$@" > results/logs/$n.log 2>&1; hb "END $n exit $?"; }
hb "=== run_lab12h.sh start"
until grep -q "END inpair build" $HB; do sleep 30; done
step inpair_score inpair12.py score
arm SG24_s0 24 1.0 init=sparse  snap_seg=6
arm SG24_s1 24 1.0 init=sparse1 snap_seg=6
arm SG24_s2 24 1.0 init=sparse2 snap_seg=6
step seq12_SG24 seq12.py SG24 SG24_s0,SG24_s1,SG24_s2 c2
arm SG48_s0 48 1.0 init=sparse  snap_seg=6
arm SG48_s1 48 1.0 init=sparse1 snap_seg=6
arm SG48_s2 48 1.0 init=sparse2 snap_seg=6
step seq12_SG48 seq12.py SG48 SG48_s0,SG48_s1,SG48_s2
hb "=== run_lab12h.sh done"
