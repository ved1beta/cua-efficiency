#!/bin/bash
# Fetch every model used in the three tracks (pinned where Cua pins them).
# Usage: ./download_models.sh [target_dir]   (needs: pip install "huggingface_hub[hf_xet]")
set -e
D=${1:-models}; mkdir -p "$D"
dl() { hf download "$1" ${2:+--revision $2} ${3:+--repo-type $3} --local-dir "$D/$(basename $1)"; }
dl Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a          # base for Cua-S1-4B (Track 1, hybrid)
dl cua-ai/cua-s1-4b-0.2 16818868b0cc7813808aae4e87b417657046ab79     # 4B chooser adapters
dl cua-ai/cua-s1-forms 4a7a9f42a3d42e6dfbd111c0c843e37ac50f1332      # 706K forms model
hf download cua-ai/cua-s1-forms --repo-type dataset --local-dir "$D/ds-forms"   # forms dataset
dl Qwen/Qwen3.5-0.8B                                                  # Track 2 agent + Track 3 policy
# Track 2 only (large):
[ "$ALL" = 1 ] && { dl Qwen/Qwen3.5-2B; dl Qwen/Qwen3.5-9B; dl Qwen/Qwen3.5-35B-A3B-GPTQ-Int4; }
echo "done -> $D   (set ALL=1 to also fetch 2B, 9B, 35B-A3B-Int4 for Track 2)"
