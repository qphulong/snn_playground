#!/usr/bin/env bash
# chain11.sh — lab_11 overnight chain (user's go 2026-12-09): push wave mel0, check every hour, push the next wave
# (mel1, then mel2) only when every session of the current wave is COMPLETE with its output on Kaggle.
# Any failure (push missing, session FAILED / SUSPICIOUS / cancelled, output missing, too long) STOPS the chain:
# nothing is re-pushed. No downloads. Log: kernels/chain_L11_mel.log
#   nohup bash chain11.sh mel0 mel1 mel2 > kernels/chain_L11_mel.log 2>&1
set -u
cd "$(dirname "$0")"
PY=../../../venv/bin/python
POLL=${POLL:-3600}
MAXPOLLS=${MAXPOLLS:-10}
say() { echo "[$(date '+%F %T')] $*"; }
stop() { say "STOP: $*"; exit 1; }

for W in "$@"; do
    case $W in mel0) N=38 ;; mel1|mel2) N=31 ;; *) stop "unknown wave $W" ;; esac
    # launch.py reads the schedule's HH:MM as today's: never let a launch cross midnight
    if [ "$(date -d "+$((N + 3)) min" +%F)" != "$(date +%F)" ]; then
        say "launch would cross midnight: waiting until 00:01"; sleep $(( $(date -d 'tomorrow 00:01' +%s) - $(date +%s) ))
    fi
    ST=$(date -d '+2 min' +%H:%M:00)
    $PY make_schedule11.py --wave $W --start $ST || stop "schedule $W"
    bad=$(grep -rlE 'KAGGLE_KEY|KGAT_|"key":|@gmail' kernels/*__prepare-fingerprint-*/ || true)
    [ -z "$bad" ] || stop "credential-like strings in $bad"
    say "push wave $W: $N sessions from $ST"
    $PY launch.py --wave $W --schedule kernels/schedule_L11_$W.json > kernels/launch_L11_$W.log 2>&1
    got=$(grep -c "logged version" kernels/launch_L11_$W.log)
    [ "$got" = "$N" ] || stop "wave $W: $got of $N pushes logged (see kernels/launch_L11_$W.log)"
    say "wave $W: $N/$N pushed"
    for ((p = 1; p <= MAXPOLLS; p++)); do
        sleep $POLL
        out=$(timeout 1500 $PY watch_sessions.py --log kernels/launch_L11_$W.log --stall-min 90 2>&1 | grep -E "^[a-z0-9]+/.*@v|^summary")
        echo "$out" | tail -1 | sed "s/^/[$(date '+%F %T')] $W poll $p: /"
        if echo "$out" | grep -qE "FAILED|SUSPICIOUS|cancel"; then
            echo "$out" | grep -E "FAILED|SUSPICIOUS|cancel"; stop "wave $W has a failed / stuck session"
        fi
        done_n=$(echo "$out" | grep -cE "@v[0-9]+: COMPLETE .*\| complete$")
        [ "$done_n" = "$N" ] || continue
        lst=$(timeout 1500 $PY fetch11.py --wave $W --schedule kernels/schedule_L11_$W.json \
              --log kernels/launch_L11_$W.log --out outputs_$W --list 2>&1 | grep -v outdated)
        echo "$lst" > kernels/list_L11_$W.log
        ok_n=$(echo "$lst" | grep -cE ": [0-9]+ files \(")
        if [ "$ok_n" != "$N" ] || echo "$lst" | grep -qE "not finished|LIST FAILED"; then
            stop "wave $W: all COMPLETE but output listing has $ok_n of $N (see kernels/list_L11_$W.log)"
        fi
        say "wave $W DONE: $N/$N complete with output, $(echo "$lst" | grep '^total')"
        continue 2
    done
    stop "wave $W not finished after $MAXPOLLS polls"
done
say "CHAIN DONE: waves $* all complete on Kaggle (no downloads)"
