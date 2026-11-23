#!/bin/bash
# lab_07 resumable queue of screen arms (lab_08_cut_shuffle: phase files results/logs/cs_phase*.txt). Usage: run_night.sh ARMFILE
# ARMFILE lines: NAME|extra params (seed 0 = init=sparse; NAME_s1/_s2 = init=sparse1/2 added automatically when the
# line says trio). An arm whose results json exists is skipped (resumable).
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night_heartbeat.log
hb() { echo "$(date '+%F %T') $*" >> $HB; }
BASE="tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8 lr=0.25"
hb "=== batch $1 start"
while IFS='|' read -r name kind extra; do
  [ -z "$name" ] && continue; [[ "$name" == \#* ]] && continue
  seeds="0"; [ "$kind" = "trio" ] && seeds="0 1 2"
  for s in $seeds; do
    n=$name; init=sparse; [ $s -gt 0 ] && { n=${name}_s$s; init=sparse$s; }
    [ $s -eq 0 ] && [ "$kind" = "trio" ] && n=${name}_s0
    if [ -f results/wta_screen_$n.json ]; then hb "SKIP $n (done)"; continue; fi
    hb "START $n | $extra"
    [[ "$extra" == *init=* ]] && iarg="" || iarg="init=$init"     # an explicit init= in the arm wins
    $PY wta_screen.py $n 24 1.0 20 $BASE $extra $iarg > results/logs/$n.log 2>&1
    hb "END $n exit $? | $(grep -E '\] (weights|input|rel) ' results/logs/$n.log | sed 's/.*\] //' | tr -s ' ' | tr '\n' ';')"
  done
  if [ "$kind" = "trio" ]; then
    $PY join_heads.py join$name ${name}_s0,${name}_s1,${name}_s2 >> results/logs/joins_night.log 2>&1
    hb "JOIN $name: $(grep "^join$name " results/logs/joins_night.log | tail -1 | cut -c1-120)"
  fi
done < "$1"
hb "=== batch $1 done"
