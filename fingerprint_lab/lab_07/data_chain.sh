#!/bin/bash
# lab_07 data track: 30 s cache after the 15 s one; crop screens after the routing batch; 30 s screen after its cache
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/night_heartbeat.log
until grep -q "^.*cache_j3x8000: " results/logs/cache_j3x8000.log; do sleep 30; done
echo "$(date '+%F %T') cache_j3x8000 done: $(grep 'cache_j3x8000: ' results/logs/cache_j3x8000.log | cut -c1-150)" >> $HB
$PY -u build_cache_join.py 6 8000 > results/logs/cache_j6x8000.log 2>&1 &
until grep -q "batch results/logs/route_phase1.txt done" $HB; do sleep 30; done
./run_night.sh results/logs/data_phase1.txt
wait
echo "$(date '+%F %T') cache_j6x8000 done: $(grep 'cache_j6x8000: ' results/logs/cache_j6x8000.log | cut -c1-150)" >> $HB
./run_night.sh results/logs/data_phase2.txt
