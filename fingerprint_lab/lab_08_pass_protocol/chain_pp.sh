#!/bin/bash
# lab_08_pass_protocol: score the windows of a 32-pass run once its screen run has finished. Usage: chain_pp.sh NAME
cd "$(dirname "$0")"
until grep -q "weights vs input" results/logs/$1.log; do sleep 60; done
../../venv/bin/python -u pp_score.py $1 > results/logs/pp_$1.log 2>&1
echo "$(date '+%F %T') pp_score $1 exit $?" >> results/logs/pp_heartbeat.log
