#!/bin/bash
# usage: serve.sh <model_dir> <served_name> [gpu_mem_util]
exec /workspace/vllmvenv/bin/vllm serve "$1" --served-model-name "$2" --port 8000 \
  --gpu-memory-utilization "${3:-0.85}" --max-model-len 16384 --limit-mm-per-prompt '{"image":1}' \
  --enable-prefix-caching
