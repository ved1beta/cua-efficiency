#!/bin/bash
cd /workspace/track2
PY=/workspace/benchvenv/bin/python
wait_up() { for i in $(seq 1 90); do curl -s localhost:$1/v1/models >/dev/null 2>&1 && return 0; curl -s localhost:$1 >/dev/null 2>&1 && [ "$1" = 8100 ] && return 0; sleep 10; done; return 1; }
stop_vllm() { pkill -f "vllm serve"; sleep 15; }
for spec in "Qwen3.5-0.8B qwen3.5-0.8b" "Qwen3.5-2B qwen3.5-2b" "Qwen3.5-4B qwen3.5-4b" "Qwen3.5-9B qwen3.5-9b" "Qwen3.5-35B-A3B-GPTQ-Int4 qwen3.5-35b-a3b-int4"; do
  set -- $spec
  ./serve.sh /workspace/models/$1 $2 > vllm_$2.log 2>&1 &
  wait_up 8000 || { echo "FAILED to start $2"; stop_vllm; continue; }
  rm -f runs/$2.jsonl
  $PY agentbench.py --agent openai --model $2 --parallel 1 --repeats 2 --out runs/$2.jsonl 2>&1 | grep -v Warn | tail -1
  stop_vllm
done
# hybrid: S1-4B chooser (System 1) + Qwen3.5-4B VLM (System 2) on the same GPU
./serve.sh /workspace/models/Qwen3.5-4B qwen3.5-4b 0.55 > vllm_hybrid.log 2>&1 &
wait_up 8000
/workspace/venv/bin/python s1_server.py 8100 > s1_server.log 2>&1 &
for i in $(seq 1 60); do grep -q ready s1_server.log && break; sleep 5; done
rm -f runs/hybrid-s1-4b.jsonl
$PY agentbench.py --agent hybrid --model qwen3.5-4b --tau 0.6 --parallel 1 --repeats 2 --out runs/hybrid-s1-4b.jsonl 2>&1 | grep -v Warn | tail -1
pkill -f s1_server.py; stop_vllm
echo ALL_DONE
