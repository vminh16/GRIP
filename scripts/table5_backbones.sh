#!/bin/bash
# Table 5: reasoning model x segmenter on RAGNet-3DOI (1012), as in A4-Agent.
set -e; cd "$(dirname "$0")/.."
D="--data 3DOI --split full"
python run.py --run t5_qwen4_sam3  $D "$@"
python run.py --run t5_qwen4_sam2  $D --seg sam2box "$@"
python run.py --run t5_qwen25_sam3 $D --thinker Qwen/Qwen2.5-VL-7B-Instruct "$@"   # also does the grasp box
python run.py --table t5_qwen25_sam3 t5_qwen4_sam2 t5_qwen4_sam3
