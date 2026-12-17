#!/bin/bash
# Re-run right-click-menu for every model (parser bug fixed) and the whole hybrid (typing fixed).
cd /workspace/track2
PY=/workspace/benchvenv/bin/python
wait_up() { for i in $(seq 1 90); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && return 0; sleep 10; done; return 1; }
stop_vllm() { pkill -f "vllm serve"; sleep 15; }
for spec in "Qwen3.5-0.8B qwen3.5-0.8b" "Qwen3.5-2B qwen3.5-2b" "Qwen3.5-4B qwen3.5-4b" "Qwen3.5-9B qwen3.5-9b" "Qwen3.5-35B-A3B-GPTQ-Int4 qwen3.5-35b-a3b-int4"; do
  set -- $spec
  if [ "$2" = qwen3.5-4b ]; then
    ./serve.sh /workspace/models/$1 $2 0.55 > vllm_$2.log 2>&1 &
  else
    ./serve.sh /workspace/models/$1 $2 > vllm_$2.log 2>&1 &
  fi
  wait_up || { echo "FAILED $2"; stop_vllm; continue; }
  grep -v '"task": "right-click-menu"' runs/$2.jsonl > runs/$2.tmp && mv runs/$2.tmp runs/$2.jsonl
  $PY agentbench.py --agent openai --model $2 --parallel 1 --repeats 2 --tasks right-click-menu --out runs/$2.jsonl 2>&1 | grep -v Warn | tail -1
  if [ "$2" = qwen3.5-4b ]; then
    /workspace/venv/bin/python s1_server.py 8100 > s1_server.log 2>&1 &
    for i in $(seq 1 60); do grep -q ready s1_server.log && break; sleep 5; done
    rm -f runs/hybrid-s1-4b.jsonl
    $PY agentbench.py --agent hybrid --model qwen3.5-4b --tau 0.6 --parallel 1 --repeats 2 --out runs/hybrid-s1-4b.jsonl 2>&1 | grep -v Warn | tail -1
    pkill -f s1_server.py
  fi
  stop_vllm
done
echo RERUN_DONE
