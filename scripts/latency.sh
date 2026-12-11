#!/bin/bash
# Per-stage latency, one sample at a time, on the 7 qualitative ReasonAff samples (full GRIP incl. grasp box).
set -e; cd "$(dirname "$0")/.."
python run.py --run latency --data ReasonAff --split qual7 --lat "$@"
