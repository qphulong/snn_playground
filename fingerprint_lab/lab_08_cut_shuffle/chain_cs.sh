#!/bin/bash
# lab_08_cut_shuffle: wait for the 30 s cache, then the phase-1 singles (resumable through run_night.sh)
cd "$(dirname "$0")"
until grep -q "cache_j6x8000: " results/logs/cache_j6x8000.log; do sleep 60; done
echo "$(date '+%F %T') cache done: $(grep 'cache_j6x8000: ' results/logs/cache_j6x8000.log | cut -c1-150)" >> results/logs/night_heartbeat.log
./run_night.sh results/logs/cs_phase1.txt
