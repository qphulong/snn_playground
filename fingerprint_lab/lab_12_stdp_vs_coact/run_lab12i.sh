#!/bin/bash
# lab_12 phase H controls: after inpair12 norm ends (memory), ctrl12 clip then ctrl12 dims, one at a time.
cd "$(dirname "$0")"
PY=../../venv/bin/python
HB=results/logs/heartbeat.log
hb() { echo "$(date '+%F %T') $*" >> $HB; }
step() { local n=$1; shift; hb "START $n"; $PY -u "$@" > results/logs/$n.log 2>&1; hb "END $n exit $?"; }
hb "=== run_lab12i.sh start"
while pgrep -f "inpair12.py norm" > /dev/null; do sleep 30; done
step ctrl12_clip ctrl12.py clip
step ctrl12_dims ctrl12.py dims
hb "=== run_lab12i.sh done"
