#!/bin/bash
# lab_11 screen (local, no Kaggle): F_sparse24x3 2-pass trio on the 30 s screen with 4 front ends.
#   Z     cochlea, exc fixed at lab_08's (= lab_08_pass_protocol P2 trio; must reproduce joinP2 0.1402 / 0.1363)
#   Zc    cochlea, exc calibrated to 20 Hz at 2 passes (the rule every other front end gets)
#   M20   mel 20 bands; M80p  mel 80 pooled to 20; G  FFT gammatone (option B)  — in_gain matched, exc calibrated
# Idempotent: a finished step is skipped. Heartbeat: results/logs/heartbeat.log
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/heartbeat.log
mkdir -p results/logs runs
BASE="tau_vth=2000 vth_jump=0.05 lr=0.25 alpha=0.75 n_epochs=2 snap_from=1"
EXC=(23.89635856356416 23.56475651536472 23.56475651536472)
INIT=(sparse sparse1 sparse2)
hb() { echo "$(date '+%F %T') $*" >> $HB; }

cache() {   # FRONT
  local root=cache_j6x8000; [ "$1" != coch ] && root=cache_j6x8000_$1
  [ -f $root/join_info.json ] && { hb "SKIP cache $1"; return; }
  hb "START cache $1"
  $PY -u build_cache_join.py 6 8000 --front $1 > results/logs/cache_$1.log 2>&1
  hb "END cache $1 exit $? | $(tail -1 results/logs/cache_$1.log | cut -c1-160)"
}

inmatch() {   # FRONT
  local root=cache_j6x8000_$1
  [ -f results/in_gain_$root.json ] && { hb "SKIP in_gain $1"; return; }
  hb "START in_gain $1"
  $PY -u calib_in.py $root > results/logs/in_gain_$1.log 2>&1
  hb "END in_gain $1 exit $? | $(tail -1 results/logs/in_gain_$1.log | cut -c1-200)"
}

trio() {   # TAG CACHE_ROOT IN_GAIN FIXED(1|0)
  local tag=$1 root=$2 ig=$3 fixed=$4
  for s in 0 1 2; do
    local n=${tag}_s$s
    [ -f results/wta_screen_$n.json ] && { hb "SKIP $n"; continue; }
    local ex=""; [ "$fixed" = 1 ] && ex="exc=${EXC[$s]}"
    hb "START $n"
    $PY -u wta_screen.py $n 24 1.0 20 $BASE cache=$root/zca20 init=${INIT[$s]} in_gain=$ig $ex > results/logs/$n.log 2>&1
    hb "END $n exit $? | $(grep -E '\] (exc_scale|weights|input) ' results/logs/$n.log | sed 's/.*\] //' | tr -s ' ' | tr '\n' ';')"
  done
  if [ ! -f results/join_join$tag.json ]; then
    $PY join_heads.py join$tag ${tag}_s0,${tag}_s1,${tag}_s2 >> results/logs/joins.log 2>&1
    hb "JOIN $tag exit $? | $(grep "^join$tag " results/logs/joins.log | tail -1 | cut -c1-150)"
  fi
}

c0() {   # TAG CACHE_ROOT IN_GAIN
  [ -f results/c0_$1.json ] && { hb "SKIP c0 $1"; return; }
  hb "START c0 $1"
  $PY -u c0_control.py $1 $2/zca20 $1_s0,$1_s1,$1_s2 $3 > results/logs/c0_$1.log 2>&1
  hb "END c0 $1 exit $? | $(grep -E 'c0all |trio ' results/logs/c0_$1.log | tr -s ' ' | tr '\n' ';' | cut -c1-200)"
}

ig() { $PY -c "import json; print(json.load(open('results/in_gain_cache_j6x8000_$1.json'))['in_gain'])"; }
IG0=$($PY -c "from step0_lags import IN_GAIN; print(IN_GAIN)")

hb "=== run_screen.sh start"
cache coch
trio Z cache_j6x8000 $IG0 1           # reproduction of lab_08_pass_protocol's P2 trio
cache mel20; inmatch mel20; trio M20 cache_j6x8000_mel20 $(ig mel20) 0
trio Zc cache_j6x8000 $IG0 0          # cochlea under the same calibration rule as the mel arms
cache gtfft20; inmatch gtfft20; trio G cache_j6x8000_gtfft20 $(ig gtfft20) 0
cache mel80p; inmatch mel80p; trio M80p cache_j6x8000_mel80p $(ig mel80p) 0
c0 Zc cache_j6x8000 $IG0
c0 M20 cache_j6x8000_mel20 $(ig mel20)
c0 G cache_j6x8000_gtfft20 $(ig gtfft20)
c0 M80p cache_j6x8000_mel80p $(ig mel80p)
$PY summary.py > results/logs/summary.log 2>&1
hb "SUMMARY exit $? | see results/summary.md"
hb "=== run_screen.sh done"
