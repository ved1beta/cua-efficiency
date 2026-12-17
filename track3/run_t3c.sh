#!/bin/bash
cd /workspace/track3
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
PY=/workspace/venv/bin/python
M=/workspace/models/Qwen3.5-0.8B
$PY grpo.py --mode grpo --model $M --init-lora runs/sft08/lora_sft --out runs/sftgrpo08 --iters 15 --prompts 5 --group 6 --lr 1e-5 --micro 4 --save-every 5 > runs_sftgrpo08.log 2>&1
tail -1 runs_sftgrpo08.log
$PY grpo.py --mode eval --model $M --init-lora runs/sftgrpo08/lora_it15 --out runs/sftgrpo08 --tag sftgrpo --eval-repeats 3 > runs_sftgrpo08_eval.log 2>&1
grep -E "^(train|heldout)" runs_sftgrpo08_eval.log
echo T3C_DONE
