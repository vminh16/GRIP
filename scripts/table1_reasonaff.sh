#!/bin/bash
# Table 1: ReasonAff (350, same split as the paper baselines). No grasp box on ReasonAff: its targets are often the working end.
set -e; cd "$(dirname "$0")/.."
python run.py --run t1_reasonaff --data ReasonAff --split full --no-box "$@"
