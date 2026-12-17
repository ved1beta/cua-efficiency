#!/bin/bash
cd /workspace/track3
PY=/workspace/venv/bin/python
M=/workspace/models/Qwen3.5-0.8B
$PY grpo.py --mode eval --model $M --init-lora runs/sft08/lora_sft --out runs/sft08 --tag sft --eval-repeats 3 > runs_sft08_eval.log 2>&1
grep -E "^(train|heldout)" runs_sft08_eval.log
$PY grpo.py --mode grpo --model $M --out runs/grpo08 --iters 25 --prompts 6 --group 6 --lr 5e-5 --micro 4 --save-every 5 > runs_grpo08.log 2>&1
tail -3 runs_grpo08.log
$PY grpo.py --mode eval --model $M --init-lora runs/grpo08/lora_it25 --out runs/grpo08 --tag grpo --eval-repeats 3 > runs_grpo08_eval.log 2>&1
grep -E "^(train|heldout)" runs_grpo08_eval.log
echo T3_DONE
