#!/bin/bash
# Table 4: ablation on the held-out HANDAL-easy / -hard (703 each) and 3DOI (912) samples, one component added per row.
set -e; cd "$(dirname "$0")/.."
D="--data HANDAL-easy,HANDAL-hard,3DOI --split heldout"
python run.py --run t4_nothinker $D --no-thinker --no-box "$@"          # Rex + SAM 3 + gate on the raw question
python run.py --run t4_box2sam   $D --seg sam3box --no-box "$@"         # Thinker, Rex boxes as SAM 3 prompts
python run.py --run t4_text      $D --no-gate --no-box "$@"             # Thinker, SAM 3 on the phrase
python run.py --run t4_gate      $D --no-box "$@"                       # + rex_gate
python run.py --run t4_grip      $D "$@"                                # + grasp box = GRIP
python run.py --table t4_nothinker t4_box2sam t4_text t4_gate t4_grip
