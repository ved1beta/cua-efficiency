"""Track 1 benchmark: Cua-S1-4B chooser latency/accuracy on cua-s1-forms.

Variants (each builds on the previous):
  naive     -- cua_s1.four_b.FourBModel.forward, one element per call (repo path today)
  lastlogit -- same prompt, but read only the option-letter logits from the final hidden
               state (no full-vocab, full-sequence logits)
  batched   -- all elements of a form in one right-padded forward pass, gather each row's
               final hidden state, project onto the letter rows of lm_head only
  quant:<s> -- batched + torchao weight quantization of the frozen base (LoRA merged first)
  compile   -- batched (+quant) + torch.compile with length buckets

Every variant reports top-1 per element, form-level accuracy (every element right),
p50/p99 latency per form, and peak GPU memory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/workspace/cua/libs/cua-s1/python/src")
sys.path.insert(0, os.path.dirname(__file__))
from cua_s1.four_b import FourBModel, Option, assign_letters, build_prompt  # noqa: E402
from forms_data import Row, load_forms  # noqa: E402

BASE = "/workspace/models/Qwen3.5-4B"
ADAPTER = "/workspace/models/cua-s1-4b-0.2"


PROMPT_MODE = os.environ.get("PROMPT_MODE", "screen")


def _entities(row: Row) -> list[str]:
    return [o.split(" ", 1)[1] for o in row.options if o.startswith("fill ")]


def row_options(row: Row) -> list[Option]:
    ents = _entities(row)
    out = []
    for i in row.allowed:
        o = row.options[i]
        act, _, ent = o.partition(" ")
        if ent and PROMPT_MODE == "screen":
            ent = f"ent_{ents.index(ent)}"  # native format: options point at record ids
        out.append(Option(element_id=row.elem_label, role=row.role, label=row.elem_label,
                          action=act, entity_id=ent or None))
    return out


def screen_tree(form_rows: list[Row]) -> str:
    """Render one form the way cua-bench-s1's form tasks are rendered for the 4B
    (title, goal, source record with [ent_i] ids, then every element on screen)."""
    r0 = form_rows[0]
    lines = r0.context.split("\n")
    title = lines[1].removeprefix("FORM ")
    goal = lines[0].removeprefix("TASK ")
    out = [f"# {title}", f"Goal: {goal[:1].upper() + goal[1:]}.", "Source record:"]
    out += [f"  [ent_{i}] {e}" for i, e in enumerate(_entities(r0))]
    out.append("")
    for j, r in enumerate(form_rows):
        out.append(f"- [el_{j}] " + r.context.split("\n")[2].removeprefix("ELEMENT "))
    return "\n".join(out)


def row_prompt_kwargs(row: Row, form_rows: list[Row] | None = None) -> dict:
    form = row.context.split("\n")[1].removeprefix("FORM ")
    if PROMPT_MODE == "screen":
        tree = form_rows[0]._screen if hasattr(form_rows[0], "_screen") else screen_tree(form_rows)
        return dict(app=form, task_family="form_filling", ax_tree=tree, modality="text")
    # "row": the dataset row verbatim. It already carries the TASK line, so goal
    # stays unset (build_prompt's docstring: never state the goal twice).
    return dict(app=form, task_family="form_filling", ax_tree=row.context, modality="text")


def gold_pos(row: Row) -> int:
    return row.allowed.index(row.label)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


class FastChooser:
    """Batched per-form scorer over a loaded (possibly merged/quantized) causal LM."""

    def __init__(self, model, tokenizer, letter_ids: list[int], bucket: int = 0):
        self.model, self.tok, self.bucket = model, tokenizer, bucket
        self.inner = model.model  # decoder stack, returns hidden states
        self.letter_ids = torch.tensor(letter_ids, device=model.device)
        # lm_head restricted to the 26 answer-letter rows: (26, hidden)
        self.letter_w = model.lm_head.weight[self.letter_ids].detach().clone()

    def encode(self, rows: list[Row], form_rows: list[Row] | None = None) -> list[list[int]]:
        ids = []
        for r in rows:
            msgs = build_prompt(assign_letters(row_options(r)), **row_prompt_kwargs(r, form_rows or rows))
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids.append(self.tok(text, add_special_tokens=False).input_ids)
        return ids

    @torch.no_grad()
    def score(self, rows: list[Row], form_rows: list[Row] | None = None) -> list[list[float]]:
        ids = self.encode(rows, form_rows)
        L = max(map(len, ids))
        if self.bucket:
            L = ((L + self.bucket - 1) // self.bucket) * self.bucket
        pad = self.tok.pad_token_id or 0
        x = torch.full((len(ids), L), pad, dtype=torch.long)
        m = torch.zeros((len(ids), L), dtype=torch.long)
        for i, s in enumerate(ids):  # right padding: pads come after real tokens, so a
            x[i, : len(s)] = torch.tensor(s)  # causal model's real positions are unaffected
            m[i, : len(s)] = 1
        x, m = x.to(self.model.device), m.to(self.model.device)
        h = self.inner(input_ids=x, attention_mask=m, use_cache=False).last_hidden_state
        last = torch.tensor([len(s) - 1 for s in ids], device=h.device)
        hl = h[torch.arange(len(ids), device=h.device), last]  # (B, hidden)
        logits = hl @ self.letter_w.T  # (B, 26)
        return self._probs(rows, logits)

    @staticmethod
    def _probs(rows, logits):
        out = []
        for i, r in enumerate(rows):
            n = len(r.allowed)
            out.append(torch.softmax(logits[i, :n].float(), -1).tolist())
        return out

    @staticmethod
    def _expand_cache(cache, n: int) -> None:
        """Repeat a batch-1 hybrid cache n times along batch: KV for full-attention
        layers, conv + recurrent states for Gated DeltaNet layers."""
        for layer in cache.layers:
            if getattr(layer, "keys", None) is not None and torch.is_tensor(layer.keys):
                layer.keys = layer.keys.expand(n, *layer.keys.shape[1:]).contiguous()
                layer.values = layer.values.expand(n, *layer.values.shape[1:]).contiguous()
            for states in (getattr(layer, "conv_states", None), getattr(layer, "recurrent_states", None)):
                if states:
                    for k, t in states.items():
                        if torch.is_tensor(t):
                            states[k] = t.expand(n, *t.shape[1:]).contiguous()

    @torch.no_grad()
    def score_prefix(self, rows: list[Row], form_rows: list[Row] | None = None) -> list[list[float]]:
        """Shared-prefix scoring: prefill the longest common token prefix of the
        form's prompts once, broadcast its cache to every element, then prefill
        only each element's suffix (its options + answer cue)."""
        from transformers import DynamicCache

        ids = self.encode(rows, form_rows)
        lcp = min(map(len, ids)) - 1
        for j in range(lcp):
            t = ids[0][j]
            if any(s[j] != t for s in ids):
                lcp = j
                break
        dev = self.model.device
        prefix = torch.tensor([ids[0][:lcp]], device=dev)
        cache = DynamicCache(config=self.model.config)
        self.inner(input_ids=prefix, attention_mask=torch.ones_like(prefix), past_key_values=cache, use_cache=True)
        self._expand_cache(cache, len(ids))
        suf = [s[lcp:] for s in ids]
        L = max(map(len, suf))
        if self.bucket:
            L = ((L + self.bucket - 1) // self.bucket) * self.bucket
        pad = self.tok.pad_token_id or 0
        x = torch.full((len(suf), L), pad, dtype=torch.long)
        m = torch.zeros((len(suf), lcp + L), dtype=torch.long)
        m[:, :lcp] = 1
        for i, s in enumerate(suf):
            x[i, : len(s)] = torch.tensor(s)
            m[i, lcp : lcp + len(s)] = 1
        x, m = x.to(dev), m.to(dev)
        h = self.inner(input_ids=x, attention_mask=m, past_key_values=cache, use_cache=True).last_hidden_state
        last = torch.tensor([len(s) - 1 for s in suf], device=dev)
        hl = h[torch.arange(len(suf), device=dev), last]
        self.last_prefix_frac = lcp / (sum(map(len, ids)) / len(ids))
        return self._probs(rows, hl @ self.letter_w.T)


def load_merged(dtype=torch.bfloat16):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=dtype, device_map="cuda")
    model = PeftModel.from_pretrained(model, f"{ADAPTER}/text").merge_and_unload()
    model.eval()
    return model, tok


def quantize(model, scheme: str):
    from torchao.quantization import quantize_

    if scheme == "int8wo":
        from torchao.quantization import Int8WeightOnlyConfig as C
        cfg = C()
    elif scheme == "int8dq":
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig as C
        cfg = C()
    elif scheme == "int4wo":
        from torchao.quantization import Int4WeightOnlyConfig as C
        cfg = C(group_size=128)
    else:
        raise ValueError(scheme)
    # quantize the decoder linears only; lm_head is replaced by the 26-row letter projection
    quantize_(model.model, cfg)
    return model


def run(args):
    forms_demo = load_forms("/workspace/models/ds-forms/demo.jsonl")
    forms_test = load_forms("/workspace/models/ds-forms/test.jsonl")
    forms_test = [f for f in forms_test if all(len(r.allowed) <= 26 for r in f)]
    import random
    forms_test = random.Random(0).sample(forms_test, args.test_forms)
    splits = {"demo_real": forms_demo, "test_synth": forms_test}

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    v = args.variant
    if v in ("naive", "lastlogit"):
        fb = FourBModel(base_model=BASE, lora_adapter_path=ADAPTER, device="cuda",
                        dtype="bfloat16", modality="text")
        fb.load()
        tok = fb._tokenizer
        letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
        chooser = FastChooser(fb._model.base_model.model, tok, letter_ids)
    else:
        model, tok = load_merged()
        letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
        if args.quant:
            model = quantize(model, args.quant)
        chooser = FastChooser(model, tok, letter_ids, bucket=args.bucket)
        if args.compile:
            chooser.inner = torch.compile(chooser.inner, dynamic=True)
    load_s = time.perf_counter() - t0
    weights_mem = torch.cuda.max_memory_allocated() / 2**30

    def score_form(form):
        if v == "naive":
            res = []
            for r in form:
                probs = fb.forward(row_options(r), **row_prompt_kwargs(r, form))
                res.append([p.probability for p in probs])
            return res
        if v == "lastlogit":
            return [chooser.score([r], form)[0] for r in form]
        fn = chooser.score_prefix if args.prefix else chooser.score
        if args.chunk and len(form) > args.chunk:
            out = []
            for i in range(0, len(form), args.chunk):
                out += fn(form[i : i + args.chunk], form)
            return out
        return fn(form, form)

    # warmup
    for f in forms_test[: args.warmup]:
        score_form(f)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    report = {"prefix": args.prefix, "chunk": args.chunk, "variant": v, "prompt_mode": PROMPT_MODE, "hub_kernels": os.environ.get("USE_HUB_KERNELS", "YES"), "quant": args.quant, "compile": args.compile, "bucket": args.bucket,
              "load_s": round(load_s, 1), "weights_gib": round(weights_mem, 2),
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "splits": {}}
    preds_out = {}
    for name, forms in splits.items():
        lat, n_ok, n_rows, forms_ok, toks = [], 0, 0, 0, 0
        preds = []
        for f in forms:
            torch.cuda.synchronize()
            t = time.perf_counter()
            probs = score_form(f)
            torch.cuda.synchronize()
            lat.append(time.perf_counter() - t)
            ok_all = True
            for r, p in zip(f, probs):
                pred = max(range(len(p)), key=p.__getitem__)
                ok = pred == gold_pos(r)
                n_ok += ok
                ok_all &= ok
                preds.append([pred, round(max(p), 4)])
            n_rows += len(f)
            forms_ok += ok_all
        preds_out[name] = preds
        report["splits"][name] = {
            "forms": len(forms), "elements": n_rows,
            "top1": round(n_ok / n_rows, 4), "form_acc": round(forms_ok / len(forms), 4),
            "p50_form_s": round(pct(lat, 50), 4), "p99_form_s": round(pct(lat, 99), 4),
            "mean_form_s": round(sum(lat) / len(lat), 4),
            "elements_per_s": round(n_rows / sum(lat), 1),
        }
    report["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(json.dumps(report, indent=1))
    tag = args.tag or v
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{tag}.json").write_text(json.dumps(report, indent=1))
    Path(f"results/{tag}.preds.json").write_text(json.dumps(preds_out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="naive", choices=["naive", "lastlogit", "batched"])
    p.add_argument("--quant", default="")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--bucket", type=int, default=0)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--prefix", action="store_true")
    p.add_argument("--test-forms", type=int, default=100)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--tag", default="")
    run(p.parse_args())
