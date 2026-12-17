"""Cua-S1-4B closed-candidate chooser as a tiny HTTP service (hybrid agent's System 1).

POST /choose {"instruction", "elements": [{"role","label","center"}], "history": [...]}
 -> {"kind": "click"|"type"|"done", "index": i, "confidence": p, "in_tok": n, "latency_s": t}

Uses the Track 1 fast path: LoRA merged into the frozen base, one forward pass,
softmax over only the option-letter rows of lm_head (no full-vocab logits).
"""
from __future__ import annotations

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

sys.path.insert(0, "/workspace/cua/libs/cua-s1/python/src")
sys.path.insert(0, "/workspace/track1")
from cua_s1.four_b import Option, assign_letters, build_prompt  # noqa: E402

import bench4b  # noqa: E402

TEXT_ROLES = ("input", "input[text]", "input[search]", "input[email]", "textarea", "input[password]")
model, tok = bench4b.load_merged()
letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
letter_w = model.lm_head.weight[letter_ids].detach().clone()


def build(instruction, els, history):
    opts, meta = [], []
    for i, e in enumerate(els[:24]):
        role = "Edit" if e["role"] in TEXT_ROLES else ("Button" if "button" in e["role"] else e["role"])
        if e["role"] in TEXT_ROLES:
            opts.append(Option(element_id=f"el_{i}", role=role, label=e["label"], action="fill"))
            meta.append(("type", i))
        else:
            opts.append(Option(element_id=f"el_{i}", role=role, label=e["label"], action="click"))
            meta.append(("click", i))
    opts.append(Option(element_id="task", role="Task", label="task is complete", action="done"))
    meta.append(("done", None))
    tree = "\n".join(f'- [el_{i}] {e["role"]} "{e["label"]}"' for i, e in enumerate(els[:24]))
    if history:
        tree += "\n\nActions already taken:\n" + "\n".join(history[-6:])
    msgs = build_prompt(assign_letters(opts), app="desktop", task_family="general_decision",
                        ax_tree=tree, modality="text", goal=instruction)
    return msgs, meta


@torch.no_grad()
def choose(req):
    msgs, meta = build(req["instruction"], req["elements"], req.get("history", []))
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    t = time.perf_counter()
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
    p = torch.softmax((h @ letter_w[: len(meta)].T).float(), -1)
    torch.cuda.synchronize()
    j = int(p.argmax())
    kind, idx = meta[j]
    return {"kind": kind, "index": idx, "confidence": float(p[j]), "in_tok": ids.shape[1],
            "latency_s": time.perf_counter() - t}


class H(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = json.dumps(choose(body)).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8100
    print(f"S1 chooser ready on :{port}", flush=True)
    HTTPServer(("127.0.0.1", port), H).serve_forever()
