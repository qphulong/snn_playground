#!/bin/bash
# Evaluate every finished run that has no results/eval_<name>.json yet; poll until killed.
cd "$(dirname "$0")"
while true; do
  for f in runs/*.npz; do
    [ -e "$f" ] || continue
    n=$(basename "$f" .npz)
    [ -e "results/eval_$n.json" ] && continue
    OMP_NUM_THREADS=2 ../../venv/bin/python evaluate.py "$n" > /dev/null 2> "results/logs/eval_$n.err" \
      && echo "$(date +%T) evaluated $n" || echo "$(date +%T) FAILED $n"
  done
  sleep 30
done
