#!/bin/bash
# lab_12 phase B2: centred STDP (cen=1), single seed (routing seed 0), after run_lab12.sh. Same conventions.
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
until grep -q "=== run_lab12.sh  done" $HB; do sleep 30; done
hb "=== run_lab12b.sh start"
arm CEN_s0   24 1.0 init=sparse cen=1                 # centred STDP, tau_bar 1 s
arm CEN3_s0  24 1.0 init=sparse cen=1 tau_bar=300     # faster running mean
arm CENA5_s0 24 1.0 init=sparse cen=1 alpha=0.5       # centred + more plastic budget
hb "=== run_lab12b.sh done"
