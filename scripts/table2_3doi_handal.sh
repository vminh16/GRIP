#!/bin/bash
# Table 2: RAGNet-3DOI (1012) and HANDAL-easy / -hard (1003 each), full GRIP.
set -e; cd "$(dirname "$0")/.."
python run.py --run t2_grip --data 3DOI,HANDAL-easy,HANDAL-hard --split full "$@"
