#!/bin/sh
# Clean A/B: both arms on an idle machine, alternating order so that any
# drift in machine state (thermal, cache, Ollama warmth) does not land
# entirely on one arm.
#
# The first attempt at this was contaminated: CPU-heavy probes ran during
# arm A and not during arm B, which inflated A and flattered B.
cd "$(dirname "$0")/.."
for rep in 1 2; do
  for fp in 0 1; do
    echo "########## rep $rep  FAST_PATH=$fp ##########"
    FAST_PATH=$fp PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 \
      ./venv/Scripts/python.exe research/live_run.py --dry 2>&1
    echo
  done
done
