#!/bin/bash
# lab_06 night 2 (NIGHT2_PLAN.md): longer clips by joining utterances of the same session. One run at a time, 4 cores.
# Every network is F_sparse24 (H 24, inh 1.0, 20 Hz, alpha 0.75, STDP x0.25, slow threshold, 16 passes, snapmean
# from pass 8); a test = 3 networks (routing seeds 0, 1, 2) joined, compared with b0+b1+b2 (0.1988 / 0.2429).
# Heartbeat: results/logs/night2_heartbeat.log. Runs whose results json exists are skipped, so it can be restarted.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night2_heartbeat.log
COM="alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05"
P16="n_epochs=16 snap_from=8"
hb() { echo "$(date +%T) $*" >> $HB; }
run() { name=$1; shift
  if [ -f results/wta_screen_$name.json ]; then hb "SKIP $name"; return; fi
  hb "START $name | $*"
  $PY wta_screen.py $name 24 1 20 $COM "$@" > results/logs/$name.log 2>&1
  hb "END $name exit $? | $(grep -E '\] (health|weights )' results/logs/$name.log | sed 's/.*\] //' | tr '\n' ' ')"; }
join() { hb "JOIN $1 = $2"
  $PY join_heads.py $1 $2 >> results/logs/joins_night2.log 2>&1
  hb "JOINED $1 exit $? | $(tail -1 results/logs/joins_night2.log | cut -c1-110)"; }
cache() { c=cache_j$1x$2
  if [ ! -f $c/join_info.json ]; then hb "CACHE $c start"; $PY build_cache_join.py $1 $2 > results/logs/$c.log 2>&1; hb "CACHE $c exit $? | $(tail -1 results/logs/$c.log)"; fi; }

hb "=== night 2 start"
# 1. about 10 s: the clip's utterance + the next one of its session (whole utterances, local files are <= 5.06 s)
cache 2 8000
run J10_s0 init=sparse  $P16 cache=cache_j2x8000/zca20
run J10_s1 init=sparse1 $P16 cache=cache_j2x8000/zca20
run J10_s2 init=sparse2 $P16 cache=cache_j2x8000/zca20
join join10 J10_s0,J10_s1,J10_s2
# 2. about 15 s: three utterances
cache 3 8000
run J15_s0 init=sparse  $P16 cache=cache_j3x8000/zca20
run J15_s1 init=sparse1 $P16 cache=cache_j3x8000/zca20
run J15_s2 init=sparse2 $P16 cache=cache_j3x8000/zca20
join join15 J15_s0,J15_s1,J15_s2
# 3. control, 5 s made of two 2.5 s utterances: same length as the reference, more varied content
cache 2 2500
run J5v_s0 init=sparse  $P16 cache=cache_j2x2500/zca20
run J5v_s1 init=sparse1 $P16 cache=cache_j2x2500/zca20
run J5v_s2 init=sparse2 $P16 cache=cache_j2x2500/zca20
join join5v J5v_s0,J5v_s1,J5v_s2
hb "=== ALL DONE NIGHT 2"
