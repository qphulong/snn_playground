#!/bin/bash
# lab_12 phase A (diagnostics, no STDP) + phase B (single-seed STDP screen, routing seed 0) on the lab_11 mel20 screen.
# Idempotent: finished steps are skipped. Heartbeat: results/logs/heartbeat.log
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/heartbeat.log
mkdir -p results/logs runs
CACHE=cache_j6x8000_mel20/zca20
IG=$($PY -c "import json; print(json.load(open('results/in_gain_cache_j6x8000_mel20.json'))['in_gain'])")
BASE="tau_vth=2000 vth_jump=0.05 n_epochs=2 snap_from=1"
hb() { echo "$(date '+%F %T') $*" >> $HB; }

arm() {   # NAME H INH [extra param=value ...]   (defaults lr=0.25 alpha=0.75; later args override)
  local n=$1 h=$2 inh=$3; shift 3
  [ -f results/wta_screen_$n.json ] && { hb "SKIP $n"; return; }
  hb "START $n ($h $inh $*)"
  $PY -u wta_screen.py $n $h $inh 20 $BASE lr=0.25 alpha=0.75 cache=$CACHE in_gain=$IG "$@" > results/logs/$n.log 2>&1
  hb "END $n exit $? | $(grep -E '\] (exc_scale|weights|input) ' results/logs/$n.log | sed 's/.*\] //' | tr -s ' ' | tr '\n' ';')"
}

hb "=== run_lab12.sh $1 start"
if [ "$1" = A ] || [ -z "$1" ]; then
  if [ ! -f results/diag12.json ] || ! grep -q lag1_only results/diag12.json; then
    hb "START diag12"; $PY -u diag12.py > results/logs/diag12.log 2>&1; hb "END diag12 exit $?"
  fi
fi
if [ "$1" = B ] || [ -z "$1" ]; then
  arm R0_s0   24 1.0  init=sparse                       # reproduction of lab_11 M20_s0 (mlp 0.1359, lda 0.1448)
  arm I05_s0  24 0.5  init=sparse                       # weaker competition
  arm A05_s0  24 1.0  init=sparse alpha=0.5             # more plastic budget
  arm T10_s0  24 1.0  init=sparse taupre=10 taupost=10  # shorter STDP window
  arm T40_s0  24 1.0  init=sparse taupre=40 taupost=40  # longer STDP window
  arm K16_s0  24 1.0  init=sparse k=16                  # wider routing (more inputs per neuron)
  arm K4_s0   24 1.0  init=sparse k=4                   # narrower routing
  arm RA10_s0 24 1.0  init=sparse ratio=1.0             # less depression (pair term balance; base 1.2)
  arm RA14_s0 24 1.0  init=sparse ratio=1.4             # more depression
  arm I02_s0  24 0.25 init=sparse                       # much weaker competition
  arm A09_s0  24 1.0  init=sparse alpha=0.9             # less plastic budget
  arm H48_s0  48 1.0  init=sparse                       # twice the neurons (capacity)
  arm LR_s0   24 1.0  init=sparse lr=0.1 n_epochs=4 snap_from=2   # smaller steps, more passes (noise)
fi
hb "=== run_lab12.sh $1 done"
