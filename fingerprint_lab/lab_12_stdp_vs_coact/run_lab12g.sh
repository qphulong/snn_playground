#!/bin/bash
# lab_12 phase G (replaces e/f after the H96 calibration hit the exc_scale bound 64 -> 16.8 Hz):
#   H96 trio re-run with cal_hi=512 (hidden back at 20 Hz), compares (base, H48, H96r), then H192 single seed.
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
cmp() { [ -f results/compare12_$1.json ] && grep -q c0_lag1_pca400 results/compare12_$1.json && { hb "SKIP compare $1"; return; }
  hb "START compare $1"; $PY -u compare12.py $1 $2 > results/logs/compare12_$1.log 2>&1; hb "END compare $1 exit $?"; }
hb "=== run_lab12g.sh start"
arm H96r_s0 96 1.0 init=sparse  cal_hi=512
arm H96r_s1 96 1.0 init=sparse1 cal_hi=512
arm H96r_s2 96 1.0 init=sparse2 cal_hi=512
J H96r H96r_s0,H96r_s1,H96r_s2
cmp H96r H96r_s0,H96r_s1,H96r_s2
cmp H48 H48_s0,H48_s1,H48_s2
cmp M20 M20_s0,M20_s1,M20_s2
arm H192_s0 192 1.0 init=sparse cal_hi=1024
hb "=== run_lab12g.sh done"
