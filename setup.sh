#!/bin/bash
# Three envs, because their transformers versions conflict: vLLM (Thinker, box), Rex-Omni (4.57), SAM 3 / SAM 2 (5.x).
# Needs uv, CUDA 12 and an HF token with access to facebook/sam3 (huggingface-cli login).
set -e; cd "$(dirname "$0")"
REX=git+https://github.com/IDEA-Research/Rex-Omni.git@6508981c1e0c3fbb2dbe7b962a4bb745005f3e2e
uv venv env/vllm --python 3.11 && uv pip install -p env/vllm/bin/python vllm pillow numpy
uv venv env/rex --python 3.11 && uv pip install -p env/rex/bin/python torch==2.8.0 torchvision==0.23.0 transformers==4.57.3 accelerate==1.10.1 qwen_vl_utils==0.0.14 einops decord2 pillow numpy \
  && uv pip install -p env/rex/bin/python --no-deps $REX
uv venv env/sam --python 3.11 && uv pip install -p env/sam/bin/python torch==2.8.0 torchvision==0.23.0 transformers==5.23.0 accelerate pillow numpy
