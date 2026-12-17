"""GRPO on simulated Cua Bench tasks with a small Qwen3.5 VLM (LoRA), one GPU.

Rollouts: P task variants x G samples each, run concurrently against env_server.py;
every live episode's next action is generated in one batched `generate` call.
Reward: the task's own evaluator score (0/1) at episode end.
Advantage: (r - mean_group) / (std_group + eps), shared by every action in the episode
(cf. libs/cua-bench-rl/.../tinker/grpo.py). On-policy, one gradient step per batch,
so the importance ratio is 1 and the loss is -A * mean token log-prob of the action.

Also: `--mode eval` (greedy success on a split) and `--mode sft` (LoRA SFT on oracle
trajectories recorded by record_oracle.py) so base / SFT / GRPO share one code path.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import httpx
import torch
from PIL import Image

sys.path.insert(0, "/workspace/track2")
from agentbench_prompt import SYSTEM, user_turn  # noqa: E402  (same prompt as Track 2 agents)

from grpo_splits import ENV, HELDOUT_TASK, TASKS, splits  # noqa: E402


def load_policy(model_path, lora_path=None, train=False, r=16):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_path)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda")
    if lora_path:
        model = PeftModel.from_pretrained(model, lora_path, is_trainable=train)
    elif train:
        cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=r"(?!.*visual).*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)")
        model = get_peft_model(model, cfg)
    if train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model, proc


def to_img(b64png: str, scale: float) -> Image.Image:
    im = Image.open(io.BytesIO(base64.b64decode(b64png))).convert("RGB")
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)))
    return im


def messages(instruction, els, history):
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_turn(instruction, els, history)}]}]


def encode_prompts(proc, items):
    texts = [proc.apply_chat_template(messages(*it[:3]), tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False) for it in items]
    return proc(text=texts, images=[[it[3]] for it in items], return_tensors="pt", padding=True)


@torch.no_grad()
def generate(model, proc, items, temperature, max_new):
    enc = encode_prompts(proc, items).to("cuda")
    kw = dict(do_sample=temperature > 0, max_new_tokens=max_new, pad_token_id=proc.tokenizer.pad_token_id)
    if temperature > 0:
        kw.update(temperature=temperature, top_p=1.0, top_k=0)
    out = model.generate(**enc, **kw)
    gen = out[:, enc.input_ids.shape[1]:]
    texts = proc.batch_decode(gen, skip_special_tokens=True)
    return texts


async def rollouts(model, proc, jobs, args, temperature):
    """jobs: list of (task, variant). Returns per-episode dicts with steps (for training)."""
    async with httpx.AsyncClient(base_url=ENV, timeout=300) as c:
        resets = await asyncio.gather(*(c.post("/reset", json={"task": t, "variant": v}) for t, v in jobs))
        eps = []
        for (t, v), r in zip(jobs, resets):
            d = r.json()
            eps.append({"task": t, "variant": v, "env_id": d["env_id"], "instruction": d["instruction"],
                        "png": d["png"], "els": d["elements"], "history": [], "steps": [], "done": False,
                        "parse_errors": 0})
        gen_s = env_s = 0.0
        n_env_steps = 0
        for _ in range(args.max_steps):
            live = [e for e in eps if not e["done"]]
            if not live:
                break
            items = [(e["instruction"], e["els"], e["history"], to_img(e["png"], args.img_scale)) for e in live]
            t0 = time.perf_counter()
            texts = []
            for i in range(0, len(items), args.gen_batch):
                texts += generate(model, proc, items[i:i + args.gen_batch], temperature, args.max_new)
            gen_s += time.perf_counter() - t0
            t0 = time.perf_counter()
            res = await asyncio.gather(*(c.post("/step", json={"env_id": e["env_id"], "action": tx})
                                         for e, tx in zip(live, texts)))
            env_s += time.perf_counter() - t0
            for e, it, tx, r in zip(live, items, texts, res):
                d = r.json()
                e["steps"].append({"instruction": it[0], "els": it[1], "history": list(it[2]),
                                   "png": e["png"], "response": tx})
                if d["done"]:
                    e["done"] = True
                elif d["error"]:
                    e["parse_errors"] += 1
                    e["history"].append("(invalid action)")
                else:
                    n_env_steps += 1
                    e["png"], e["els"] = d["png"], d["elements"]
                    e["history"].append(tx.strip().splitlines()[-1][:80] if tx.strip() else "")
        rewards = await asyncio.gather(*(c.post("/evaluate", json={"env_id": e["env_id"]}) for e in eps))
        for e, r in zip(eps, rewards):
            e["reward"] = r.json()["reward"]
        await asyncio.gather(*(c.post("/close", json={"env_id": e["env_id"]}) for e in eps))
    return eps, {"gen_s": gen_s, "env_s": env_s, "env_steps": n_env_steps}


def action_logprob_loss(model, proc, samples, args):
    """samples: list of (step_dict, advantage). Mean over tokens of -A * log p(token)."""
    items = [(s["instruction"], s["els"], s["history"], to_img(s["png"], args.img_scale)) for s, _ in samples]
    texts = [proc.apply_chat_template(messages(*it[:3]), tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False) for it in items]
    full = [t + s["response"] + proc.tokenizer.eos_token for t, (s, _) in zip(texts, samples)]
    proc.tokenizer.padding_side = "right"
    enc = proc(text=full, images=[[it[3]] for it in items], return_tensors="pt", padding=True).to("cuda")
    p_len = [len(proc(text=[t], images=[[it[3]]], return_tensors="pt").input_ids[0]) for t, it in zip(texts, items)]
    proc.tokenizer.padding_side = "left"
    logits = model(**enc).logits[:, :-1].float()
    tgt = enc.input_ids[:, 1:]
    lp = torch.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(lp)
    for i, pl in enumerate(p_len):
        mask[i, pl - 1:] = enc.attention_mask[i, pl:].float()
    adv = torch.tensor([a for _, a in samples], device=lp.device).unsqueeze(1)
    per_seq = (lp * mask).sum(1) / mask.sum(1).clamp(min=1)
    return -(adv.squeeze(1) * per_seq).mean(), per_seq.detach()


def train_grpo(args):
    model, proc = load_policy(args.model, args.init_lora, train=True, r=args.lora_r)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    S = splits()
    rng = random.Random(args.seed)
    log = open(Path(args.out) / "train_log.jsonl", "a")
    for it in range(args.iters):
        t_it = time.perf_counter()
        prompts = rng.sample(S["train"], min(args.prompts, len(S["train"])))
        jobs = [p for p in prompts for _ in range(args.group)]
        model.eval()
        eps, tm = asyncio.run(rollouts(model, proc, jobs, args, temperature=args.temperature))
        groups = {}
        for e in eps:
            groups.setdefault((e["task"], e["variant"]), []).append(e)
        samples = []
        for g in groups.values():
            rs = [e["reward"] for e in g]
            mu, sd = sum(rs) / len(rs), (sum((r - sum(rs) / len(rs)) ** 2 for r in rs) / len(rs)) ** 0.5
            if sd < 1e-6:
                continue  # no learning signal in an all-pass / all-fail group
            for e in g:
                a = (e["reward"] - mu) / (sd + 1e-4)
                samples += [(s, a) for s in e["steps"]]
        model.train()
        t_tr = time.perf_counter()
        loss_v = 0.0
        if samples:
            rng.shuffle(samples)
            opt.zero_grad()
            n_mb = math.ceil(len(samples) / args.micro)
            for i in range(0, len(samples), args.micro):
                loss, _ = action_logprob_loss(model, proc, samples[i:i + args.micro], args)
                (loss / n_mb).backward()
                loss_v += loss.item() / n_mb
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        rec = {"iter": it, "reward_mean": sum(e["reward"] for e in eps) / len(eps),
               "groups_with_signal": sum(1 for g in groups.values() if len({e['reward'] for e in g}) > 1),
               "samples": len(samples), "loss": loss_v,
               "steps_per_ep": sum(len(e["steps"]) for e in eps) / len(eps),
               "rollout_gen_s": round(tm["gen_s"], 1), "rollout_env_s": round(tm["env_s"], 1),
               "env_steps": tm["env_steps"], "train_s": round(time.perf_counter() - t_tr, 1),
               "iter_s": round(time.perf_counter() - t_it, 1)}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        if (it + 1) % args.save_every == 0 or it + 1 == args.iters:
            model.save_pretrained(Path(args.out) / f"lora_it{it + 1}")


def train_sft(args):
    model, proc = load_policy(args.model, None, train=True, r=args.lora_r)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    data = [json.loads(l) for l in open(args.sft_data)]
    rng = random.Random(args.seed)
    log = open(Path(args.out) / "sft_log.jsonl", "a")
    model.train()
    for ep in range(args.epochs):
        rng.shuffle(data)
        tot = 0.0
        for i in range(0, len(data), args.micro):
            batch = [(d, 1.0) for d in data[i:i + args.micro]]
            opt.zero_grad()
            loss, _ = action_logprob_loss(model, proc, batch, args)  # A=1 -> plain NLL
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(batch)
        rec = {"epoch": ep, "nll": tot / len(data)}
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    model.save_pretrained(Path(args.out) / "lora_sft")


def evaluate(args):
    model, proc = load_policy(args.model, args.init_lora, train=False)
    model.eval()
    S = splits()
    out = {}
    for name in args.eval_splits.split(","):
        jobs = [j for j in S[name] for _ in range(args.eval_repeats)]
        t0 = time.perf_counter()
        eps, tm = [], {"env_steps": 0}
        for i in range(0, len(jobs), 24):  # bound live browsers
            e_, t_ = asyncio.run(rollouts(model, proc, jobs[i:i + 24], args, temperature=0.0))
            eps += e_; tm["env_steps"] += t_["env_steps"]
        wall = time.perf_counter() - t0
        out[name] = {"episodes": len(eps), "success": sum(e["reward"] >= 1 for e in eps) / len(eps),
                     "steps_per_ep": sum(len(e["steps"]) for e in eps) / len(eps),
                     "parse_errors_per_ep": sum(e["parse_errors"] for e in eps) / len(eps),
                     "env_steps_per_s": tm["env_steps"] / max(wall, 1e-9),
                     "per_task": {t: sum(e["reward"] >= 1 for e in eps if e["task"] == t) /
                                  max(1, sum(e["task"] == t for e in eps)) for t in TASKS if any(e["task"] == t for e in eps)}}
        print(name, json.dumps(out[name]), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"eval_{args.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["grpo", "sft", "eval"], required=True)
    p.add_argument("--model", default="/workspace/models/Qwen3.5-2B")
    p.add_argument("--init-lora", default=None)
    p.add_argument("--out", default="/workspace/track3/runs/x")
    p.add_argument("--tag", default="base")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--gen-batch", type=int, default=32)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--img-scale", type=float, default=0.75)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sft-data", default="/workspace/track3/sft_oracle.jsonl")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--eval-splits", default="train,heldout_variants,heldout_task")
    p.add_argument("--eval-repeats", type=int, default=3)
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {"grpo": train_grpo, "sft": train_sft, "eval": evaluate}[a.mode](a)
