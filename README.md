# Fast, cheap, trainable computer-use agents on Cua: code, results, adapters

Start with `REPORT.md` (or open `report/index.html` in a browser).

```
REPORT.md                 the write-up (same content as report/index.html)
report/index.html         report page (self-contained apart from Google Fonts)
plots/                    report figures (PNG) and make_plots.py, which rebuilds them from the result files
cua-pr/*.patch            Track 1 PR for trycua/cua: logits_to_keep=1 in FourBModel (git apply)
download_models.sh        pinned Hugging Face downloads for every model used
track1/                   Cua-S1-4B CUDA latency: bench4b.py, forms_data.py, tiny_eval.py,
                          sweep.sh, results/*.json (+ per-element predictions)
track2/                   efficiency-aware Cua Bench: agentbench.py (runner with per-step
                          timing and token accounting), cbsim.py (simulated-provider shims),
                          s1_server.py (S1-4B chooser service for the hybrid agent),
                          serve.sh / run_all.sh / rerun.sh (vLLM), analyze.py,
                          runs/*.jsonl (every episode, every step), report/leaderboard.json
track3/                   Cua Bench as an RL environment: env_server.py, grpo.py (GRPO, SFT,
                          eval), grpo_splits.py, record_oracle.py, sft_oracle.jsonl,
                          logs, eval_*.json, LoRA adapters:
                            runs/sft08/lora_sft          SFT on oracle trajectories (best)
                            runs/grpo08/lora_it{5..25}   GRPO from base (collapsed; see report)
                            runs/sftgrpo08/lora_it{5..15} GRPO from the SFT adapter
models/  (separate archive) Qwen3.5-0.8B, Qwen3.5-4B, cua-s1-4b-0.2, cua-s1-forms, forms dataset
```

## Where this runs

The experiments ran on a RunPod pod with one NVIDIA A40 (CUDA), Ubuntu, and Python 3.12.
The scripts expect this layout, so recreate it (or edit the paths at the top of each script):

```
/workspace/cua        git clone https://github.com/trycua/cua
/workspace/models     contents of the models archive (or ./download_models.sh /workspace/models)
/workspace/track1..3  folders from this bundle
```

Environments:

```bash
# GPU env (Track 1, S1 server, Track 3 trainer)
uv venv --system-site-packages /workspace/venv && uv pip install --python /workspace/venv/bin/python \
  torch transformers peft torchao kernels huggingface_hub pytest httpx
# Cua Bench simulated provider (Tracks 2 and 3 environments): last release that has it
uv venv /workspace/benchvenv --python 3.12
VIRTUAL_ENV=/workspace/benchvenv uv pip install "cua-bench[browser]==0.2.11" openai anthropic httpx fastapi uvicorn
/workspace/benchvenv/bin/python -m playwright install --with-deps chromium
# vLLM (Track 2 self-hosted agents)
uv venv /workspace/vllmvenv --python 3.12 && VIRTUAL_ENV=/workspace/vllmvenv uv pip install vllm
```

On a Mac (Apple silicon), you can open the report, read every log and JSONL file, apply the
patch, and run the CPU or `mps` parts: `track1/tiny_eval.py --device cpu`, and FourBModel with
`S1_DEVICE=mps`. vLLM, the CUDA kernels, torchao int8 and the timings are CUDA-only, so rerun
those on a CUDA box. Headless-Chromium environments work on macOS, but cbsim targets
cua-bench 0.2.11.

## Commands

```bash
# Track 1
cd track1 && ./sweep.sh && python summarize.py
# Track 2 (serves each model with vLLM, runs 76 episodes per agent, then the hybrid)
cd track2 && ./run_all.sh && python analyze.py "qwen3.5-9b=runs/qwen3.5-9b.jsonl" ...
# API baseline (not run: no key on the pod)
ANTHROPIC_API_KEY=... python agentbench.py --agent anthropic --model <model> --out runs/api.jsonl
python analyze.py "api=runs/api.jsonl:api:<$ per M input>,<$ per M output>" ...
# Track 3
cd track3 && /workspace/benchvenv/bin/python -m uvicorn env_server:app --port 8200 &
OMP_NUM_THREADS=8 python grpo.py --mode eval --model /workspace/models/Qwen3.5-0.8B --init-lora runs/sft08/lora_sft --tag sft
```

Keep live browsers at 30 or fewer per container. Each headless Chromium uses about 110 threads,
and the pod's cgroup caps PIDs at 5,120.
