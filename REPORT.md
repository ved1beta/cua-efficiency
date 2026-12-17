# Fast, cheap, trainable computer-use agents on Cua: results

16–17 Dec 2026 · Vedant Thote · one NVIDIA A40 (48 GB) on RunPod. Raw logs and scripts are in this bundle.

## Summary

| Track | Headline result | Code |
|---|---|---|
| 1. Fast Cua-S1 decisions | **5.0×** lower p50 latency per real form for Cua-S1-4B (34.0 s → 6.8 s; synthetic 6.9 s → 1.5 s), top-1 unchanged. The 706K `cua-s1-forms` model is still about 200× faster and 30 points more accurate on this task. | `cua-pr/*.patch`, `track1/` |
| 2. Efficiency-aware Cua Bench | Cheapest agent on the cost/success frontier: **Qwen3.5-35B-A3B Int4 at $0.00037 per successful task** (75%). Most successful: Qwen3.5-9B, 86.8% at $0.00097. Hybrid S1-4B + 4B is 25% cheaper per success than 4B alone and 8 points less successful. | `track2/` |
| 3. RL on Cua Bench | Held-out-variant success for Qwen3.5-0.8B: **base 38.9% → SFT 91.7%**. GRPO from base collapsed (11.1%); SFT → GRPO was stable but no better (88.9%). | `track3/` |

## Track 1: Cua-S1-4B on CUDA

![Track 1 latency waterfall](plots/track1_latency_waterfall.png)

Cua-S1-4B had no CUDA measurements, so this sets the first baseline. It is the repo's `FourBModel.forward`, one element per call, on reference PyTorch kernels (what the repo's lockfile installs). Data: `cua-ai/cua-s1-forms`, 100 synthetic test forms (2,341 elements) and the 3 real JevBrowser forms (196 elements). Each step builds on the one above.

| Step | Real top-1 | Real p50 s/form | × | Synth top-1 | Synth p50 | Synth p99 | × | Peak GiB |
|---|---|---|---|---|---|---|---|---|
| Naive (repo path, reference kernels) | 0.663 | 34.03 | 1.0 | 0.713 | 6.91 | 17.62 | 1.0 | 9.2 |
| + fla / causal-conv1d Hub kernels | 0.673 | 20.04 | 1.7 | 0.714 | 4.60 | 8.13 | 1.5 | 9.2 |
| + letter-only readout | 0.673 | 17.98 | 1.9 | 0.714 | 3.90 | 7.17 | 1.8 | 8.2 |
| + per-form batching | 0.673 | 13.71 | 2.5 | 0.714 | 2.76 | 5.98 | 2.5 | 12.7 |
| **+ shared-prefix reuse** | **0.673** | **6.79** | **5.0** | **0.717** | **1.49** | 4.45 | **4.6** | 23.5 |
| + torchao int8 weight-only | 0.673 | 5.39 | 6.3 | 0.706 | 1.56 | 4.31 | 4.4 | 20.2 |
| + torchao int8 dynamic activation (eager) | 0.668 | 20.65 | 1.6 | 0.703 | 6.29 | 15.99 | 1.1 | 20.2 |
| `cua-s1-forms` 706K, GPU | 1.000 | 0.034 | – | 0.9996 | 0.009 | – | – | <0.1 |

- **Kernels.** 24 of the 32 layers are Gated DeltaNet. Without `flash-linear-attention` and `causal-conv1d`, they run on reference PyTorch.
- **Letter-only readout.** Read only the 26 letter rows of `lm_head` at the last position. The PR's safe version is `logits_to_keep=1` in `FourBModel.forward`: the probabilities are bit-identical, peak memory drops by 0.4 GiB, and it runs about 5% faster.
- **Shared prefix.** The screen (source record plus all fields) is about 66% of every element's prompt.
  - It is prefilled once per form.
  - The hybrid cache (KV for attention layers, conv and recurrent state for DeltaNet layers) is broadcast to the batch, and only each element's options are prefilled.
  - Argmax agreed with the full batched path on every element checked.
- **What didn't work:**
  - int8 weight-only costs 1.1 points of synthetic top-1, which is over the 0.5-point budget.
  - int8 dynamic activation is slower in eager mode.
  - int4 didn't run: torchao 0.18 needs `mslk`.
  - fp8 isn't supported on Ampere.
  - `torch.compile(dynamic=True)` kept recompiling and was stopped after 25 minutes.
- **Accuracy.** On this dataset the tiny model is far better: 1.000 real, 0.9995 on all 24,370 synthetic test elements.
  - The 4B picks the right document value 92% of the time when a field should be filled.
  - Its misses are almost all fields it should leave empty: it fills about 75% of them.
  - The dataset is built around look-alike decoy values, while the 4B trained with one pre-matched value per field.
  - Feeding rows verbatim instead of the whole-screen prompt scores 0.536 / 0.649.

## Track 2: Cost and latency on Cua Bench

![Cost per successful task against success](plots/track2_cost_vs_success.png)

![Success by task](plots/track2_success_by_task.png)

**Setup.**
- **Task pack.** The 7 cua-bench-basic tasks (38 variants) whose reference solution scores 1.0 on the simulated provider, each run twice: 76 episodes per agent.
- **Same input for every agent.** The 1024×768 screenshot plus the DOM element list, one action per turn, and a cap of 10 steps.
- **Serving.** vLLM 0.35 on the A40, one request at a time.
- **Cost model.** $0.44 per A40-hour times model-busy seconds. This is an upper bound, because a batched server amortises it.
- **No frontier API baseline.** There was no API key on the pod. The harness supports one (`--agent anthropic` / `--agent openai`, priced with `analyze.py name=run.jsonl:api:IN,OUT`).

| Agent | Success | Steps/task | Model s/step p50 | p99 | Input tok/task | Output tok/task | $/success | Misses |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 44.7% | 10.00 | 0.155 | 0.316 | 12,562 | 139 | $0.00045 | 42 max steps |
| **Qwen3.5-2B** ★ | 76.3% | 4.51 | 0.649 | 1.078 | 5,627 | 296 | $0.00047 | 13 wrong done, 5 max steps |
| Qwen3.5-4B | 76.3% | 3.70 | 1.144 | 2.027 | 4,409 | 203 | $0.00068 | 7 wrong done, 11 max steps |
| **Qwen3.5-9B** ★ | **86.8%** | 3.37 | 2.032 | 4.129 | 4,284 | 197 | $0.00097 | 5 wrong done, 5 max steps |
| **Qwen3.5-35B-A3B Int4** ★ | 75.0% | **2.88** | 0.803 | 1.572 | 3,731 | 147 | **$0.00037** | 18 wrong done, 1 max step |
| Hybrid S1-4B + Qwen3.5-4B | 68.4% | 7.21 | **0.097** | 1.976 | 4,261 | 116 | $0.00051 | 6 wrong done, 18 max steps |
| Reference solution | 94.7% | 1.53 | – | – | – | – | – | click-button layout |

★ marks the Pareto frontier on $/success against success.

Success by task (reference / 0.8B / 2B / 4B / 9B / 35B / hybrid):

| Task | Ref | 0.8B | 2B | 4B | 9B | 35B | Hybrid |
|---|---|---|---|---|---|---|---|
| click-button | 71 | 71 | 71 | 57 | 86 | 57 | 71 |
| click-icon | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| color-picker | 100 | 90 | 100 | 100 | 100 | 100 | 100 |
| right-click-menu | 100 | 0 | 10 | 0 | 50 | 80 | 0 |
| spreadsheet-cell | 100 | 0 | 100 | 100 | 100 | 100 | 40 |
| toggle-switch | 100 | 30 | 50 | 90 | 70 | 90 | 60 |
| typing-input | 100 | 0 | 100 | 90 | 100 | 0 | 100 |

- **The 0.8B almost never calls `done()`.** 42 of 76 episodes ran to the cap, which also makes it the most token-hungry agent.
- **The 35B MoE has the best $/success,** but it misses every typing-input variant (clicks 70 px below the field).
- **Hybrid.** S1 steps take 0.10 s instead of 1.14 s. Most of its misses are S1 not stopping (18 capped episodes).
- **right-click-menu.** Models right-click correctly, then click about 20 px below "Copy".

## Track 3: Cua Bench as an RL environment

![Success by policy](plots/track3_success_by_policy.png)

![GRPO training reward](plots/track3_grpo_reward.png)

**Setup.**
- **Environment.** `env_server.py` exposes `/reset`, `/step` and `/evaluate`, and the reward is the task's own evaluator score.
- **Policy.** Qwen3.5-0.8B with LoRA r=16, using the Track 2 prompt, 5 steps per episode.
- **Split.**
  - Train: 21 variants of 6 tasks.
  - Held-out variants: the last 2 variants of each training task (12).
  - Held-out task: toggle-switch, never trained on (5).
- **Evaluation.** Greedy decoding, 3 repeats per variant.

| Policy | Train | Held-out variants | Held-out task | Steps/ep | Parse errors/ep |
|---|---|---|---|---|---|
| Base | 47.6% | 38.9% | 26.7% | 5.00 | 1.75 |
| **SFT** (202 oracle steps, 3 epochs) | **93.7%** | **91.7%** | **100%** | 2.71 | 0.43 |
| GRPO from base (25 it, 5×6 rollouts, lr 5e-5) | 6.3% | 11.1% | 60.0% | 5.00 | 4.46 |
| SFT → GRPO (15 it, lr 1e-5) | 88.9% | 88.9% | 100% | 2.71 | 0.43 |

- **GRPO from base collapsed in format.**
  - Training reward was noisy (0.07–0.67).
  - The greedy policy answers `Action: NONE`, and sampled outputs start `<think>` text that runs past 64 tokens.
  - A pure no-op scores 0.0 on every variant, so this isn't evaluator reward hacking.
- **Likely causes:**
  - no KL penalty to a reference model;
  - lr 5e-5 on LoRA;
  - negative advantages on long, unparseable sequences;
  - only 1–5 of 5 groups per iteration with any signal.
- **SFT → GRPO is stable but no better.** The gap is a few click-button and right-click episodes, and click-button's random layout makes even the reference solution fail 29% of the time.
- **Next steps:**
  - KL to the reference model plus a format reward;
  - groups of 8–16 rollouts;
  - harder or procedurally generated variants;
  - vLLM rollouts with weight sync.
- **Throughput (one A40 pod):**
  - 15.8 environment steps/s in the step phase across 30 parallel headless-Chromium environments.
  - 4.7 s per reset with 12 running at once.
  - About 1,480 episodes per hour end to end.
  - An iteration splits into 41% generation, 28% training, 25% resets and 7% environment steps.
  - Each Chromium environment uses about 110 threads, and the container caps PIDs at 5,120, so about 36 live environments is the ceiling. Hitting it crashed the first GRPO run, whose log is kept.

## What differs from the plan

- **Simulated provider.** Cua Bench 0.4 removed the Playwright simulated provider, and native sandboxes need gVisor or KVM, which the pod doesn't have.
  - The tasks therefore run on `cua-bench==0.2.11` with shims (`track2/cbsim.py`).
  - Only 7 of 13 basic tasks have reference solutions that work there, so the pack has 7 tasks, not 10–15.
- **Hardware.** A40 (Ampere): no fp8. All latencies are A40 numbers.
- **No API baseline.** See Track 2.
- **Two harness bugs fixed mid-run.** A right-click alias broke parsing, and the hybrid typed without focusing the field. The affected rows were rerun before the tables were built.
- **PRs.** The `logits_to_keep=1` change in `FourBModel.forward` is submitted to trycua/cua (`cua-pr/four_b-logits_to_keep.patch`, applies with `git apply`). The batched shared-prefix path stays in `track1/bench4b.py`.
  - Tracks 2 and 3 are standalone code, because the repo's current runner targets native sandboxes.

Pinned inputs:
- Qwen/Qwen3.5-4B `851bf6e8`
- cua-ai/cua-s1-4b-0.2 `16818868`
- cua-ai/cua-s1-forms `4a7a9f42`

Software: torch 2.15, transformers 5.27, peft 0.22, torchao 0.18, vLLM 0.35, cua-bench 0.2.11.
