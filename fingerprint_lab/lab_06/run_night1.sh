#!/bin/bash
# lab_06 night 1 (NIGHT1_PLAN.md). One run at a time, 4 cores each. Heartbeat: results/logs/night1_heartbeat.log
# Every network is F_sparse24 (H 24, inh 1.0, 20 Hz, alpha 0.75, STDP x0.25, slow threshold, 16 passes) unless stated;
# a test = 3 networks (routing seeds 0, 1, 2) joined, compared with b0+b1+b2 (lab_05: 0.1988 / 0.2429).
# Runs whose results json exists are skipped, so the script can be restarted.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night1_heartbeat.log
COM="alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05"
P16="n_epochs=16 snap_from=8"
P32="n_epochs=32 snap_from=16"
hb() { echo "$(date +%T) $*" >> $HB; }
run() { name=$1; shift
  if [ -f results/wta_screen_$name.json ]; then hb "SKIP $name"; return; fi
  hb "START $name | $*"
  $PY wta_screen.py $name 24 1 20 $COM "$@" > results/logs/$name.log 2>&1
  hb "END $name exit $? | $(grep -E '\] (health|weights |lateral  )' results/logs/$name.log | sed 's/.*\] //' | tr '\n' ' ')"; }
join() { hb "JOIN $1 = $2"
  $PY join_heads.py $1 $2 >> results/logs/joins_night1.log 2>&1
  hb "JOINED $1 exit $? | $(tail -1 results/logs/joins_night1.log | cut -c1-110)"; }

hb "=== night 1 start"
# 0. reference trio (b0 already run as the reproduction check; lab_05: b1 0.2085 / 0.2633, b2 0.2074 / 0.2648)
run b0 init=sparse $P16
run b1 init=sparse1 $P16
run b2 init=sparse2 $P16
join base b0,b1,b2

# 1. routes from one held-out person (make_routes.py, results/routes_*.json)
#    refined (person reshapes routing seeds 0/1/2), two trios of people; pure (collapses, control), one trio
run rA1 init=routesrA1 $P16
run rA2 init=routesrA2 $P16
run rA3 init=routesrA3 $P16
join routes_rA rA1,rA2,rA3
run rB1 init=routesrB1 $P16
run rB2 init=routesrB2 $P16
run rB3 init=routesrB3 $P16
join routes_rB rB1,rB2,rB3
run uA1 init=routesuA1 $P16
run uA2 init=routesuA2 $P16
run uA3 init=routesuA3 $P16
join routes_uA uA1,uA2,uA3

# 2. plastic hidden->hidden synapses (start 1.0 = inh, upper bound 2.0), STDP x0.25 (as input->hidden) and x1
LAT1="apre_inh=0.001 apost_inh=-0.0012 w_inh_center=2.0"
LAT4="apre_inh=0.004 apost_inh=-0.0048 w_inh_center=2.0"
run lat_s0 init=sparse $P16 $LAT1
run lat_s1 init=sparse1 $P16 $LAT1
run lat_s2 init=sparse2 $P16 $LAT1
join lat_w lat_s0,lat_s1,lat_s2
join lat_lat lat_s0@lat,lat_s1@lat,lat_s2@lat
join lat_both lat_s0@both,lat_s1@both,lat_s2@both
run lat4_s0 init=sparse $P16 $LAT4
run lat4_s1 init=sparse1 $P16 $LAT4
run lat4_s2 init=sparse2 $P16 $LAT4
join lat4_w lat4_s0,lat4_s1,lat4_s2
join lat4_lat lat4_s0@lat,lat4_s1@lat,lat4_s2@lat
join lat4_both lat4_s0@both,lat4_s1@both,lat4_s2@both

# 3. clip length x passes: clips re-encoded from the audio cut to 1.5 / 2.5 / 3.5 s (local audio is about 5 s)
for MS in 1500 2500 3500; do
  if [ ! -f cache_$MS/status.json ]; then hb "CACHE $MS start"; $PY build_cache_len.py $MS > results/logs/cache_$MS.log 2>&1; hb "CACHE $MS exit $?"; fi
done
for MS in 1500 2500 3500; do
  T=$((MS / 100))
  run L${T}_s0 init=sparse  $P16 cache=cache_$MS/zca20
  run L${T}_s1 init=sparse1 $P16 cache=cache_$MS/zca20
  run L${T}_s2 init=sparse2 $P16 cache=cache_$MS/zca20
  join len$T L${T}_s0,L${T}_s1,L${T}_s2
done
for MS in 1500 2500; do
  T=$((MS / 100))
  run L${T}p32_s0 init=sparse  $P32 cache=cache_$MS/zca20
  run L${T}p32_s1 init=sparse1 $P32 cache=cache_$MS/zca20
  run L${T}p32_s2 init=sparse2 $P32 cache=cache_$MS/zca20
  join len${T}p32 L${T}p32_s0,L${T}p32_s1,L${T}p32_s2
done
hb "=== ALL DONE NIGHT 1"
