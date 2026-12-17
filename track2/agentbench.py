"""Efficiency-aware Cua Bench runner (Track 2).

Runs an agent over the cua-bench-basic task pack on the simulated provider and
records, per step: model latency, env latency, input/output tokens, the action,
and, per episode: success, steps, failure category. Output is one JSONL row per
episode plus a summary, so cost-per-success can be computed for any price model.

Agents:
  oracle        -- the task's own @cb.solve_task (sanity: defines the reachable ceiling)
  openai        -- any OpenAI-compatible chat endpoint (vLLM for self-hosted Qwen, or a
                   provider API); screenshot + DOM element list -> one action per step
  anthropic     -- Anthropic Messages API (needs ANTHROPIC_API_KEY)
  hybrid        -- System 1 / System 2: the Cua-S1-4B chooser (Track 1 fast path, HTTP)
                   picks among DOM-element candidates; the VLM is only called when the
                   chooser's confidence is below a threshold, when there are no DOM
                   candidates, or to produce the text for a `type` action.

Usage (from /workspace/track2, benchvenv):
  python agentbench.py --agent openai --base-url http://localhost:8000/v1 --model qwen3.5-4b \
      --out runs/qwen4b.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cbsim  # noqa: F401  shims before cua_bench imports
from cbsim import make_env, scalar
from cua_bench.actions import parse_action_string
from cua_bench.types import ClickAction, DoneAction, TypeAction
from agentbench_prompt import SYSTEM, render_elements, user_turn  # noqa: F401

INTERACTIVE_ELEMENTS_JS = """
(() => {
  const sel = 'button, input, select, textarea, a[href], [role="button"], [role="menuitem"],' +
              '[onclick], [draggable="true"], [contenteditable="true"], td, [class*="icon"], [class*="cell"]';
  const out = [];
  document.querySelectorAll(sel).forEach((el) => {
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const s = window.getComputedStyle(el);
    if (s.visibility === 'hidden' || s.display === 'none') return;
    const label = (el.getAttribute('aria-label') || el.innerText || el.value ||
                   el.getAttribute('placeholder') || el.getAttribute('title') || '').toString().trim().slice(0, 60);
    out.push({tag: el.tagName, type: el.getAttribute('type'), id: el.id || null,
              label, x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height)});
  });
  return out;
})()
"""

# Task pack: the cua-bench-basic tasks whose reference solution reaches 1.0 on the
# simulated provider (see README / oracle run). Variant ids are tasks_config indices.
TASK_PACK = {
    "click-button": range(7), "click-icon": range(6), "color-picker": range(5),
    "right-click-menu": range(5), "spreadsheet-cell": range(5), "toggle-switch": range(5),
    "typing-input": range(5),
}

ACTION_RE = re.compile(r"ACTION:\s*(.+)", re.I)


def parse_model_action(text: str):
    m = ACTION_RE.findall(text or "")
    raw = (m[-1] if m else (text or "").strip().splitlines()[-1] if (text or "").strip() else "").strip()
    raw = raw.strip("`").strip()
    return parse_action_string(raw), raw


async def page_elements(env) -> list[dict]:
    s = env.session
    out = []
    for pid, idx in s._pid_to_index.items():
        try:
            raw = await s.execute_javascript(pid, INTERACTIVE_ELEMENTS_JS) or []
            win = await s.get_element_rect(pid, "body", space="window")
            scr = await s.get_element_rect(pid, "body", space="screen")
            ox, oy = (int(scr["x"]) - int(win["x"]), int(scr["y"]) - int(win["y"])) if win and scr else (0, 0)
        except Exception:
            continue
        for r in raw:
            cx, cy = ox + r["x"] + r["w"] // 2, oy + r["y"] + r["h"] // 2
            if not (0 <= cx < 1024 and 0 <= cy < 768):
                continue
            out.append({"role": r["tag"].lower() + (f"[{r['type']}]" if r.get("type") else ""),
                        "label": r["label"] or (r["id"] or ""), "center": [cx, cy], "size": [r["w"], r["h"]]})
    # de-duplicate nested elements sharing a center
    seen, uniq = set(), []
    for e in out:
        k = tuple(e["center"])
        if k not in seen:
            seen.add(k); uniq.append(e)
    return uniq[:60]


@dataclass
class Step:
    i: int
    action: str
    model_s: float = 0.0
    env_s: float = 0.0
    in_tok: int = 0
    out_tok: int = 0
    calls: int = 0
    source: str = ""  # which model produced the action (hybrid bookkeeping)
    note: str = ""


@dataclass
class Episode:
    agent: str
    model: str
    task: str
    variant: int
    instruction: str = ""
    reward: float = 0.0
    success: bool = False
    steps: list[Step] = field(default_factory=list)
    failure: str = ""
    reset_s: float = 0.0
    wall_s: float = 0.0
    error: str = ""


# ----------------------------------------------------------------- model backends
class OpenAIChat:
    def __init__(self, base_url, model, api_key="EMPTY", max_tokens=160, thinking=False):
        from openai import AsyncOpenAI
        self.c = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=180)
        self.model, self.max_tokens, self.thinking = model, max_tokens, thinking

    async def __call__(self, system: str, text: str, png: bytes | None):
        content = []
        if png is not None:
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}})
        content.append({"type": "text", "text": text})
        extra = {"chat_template_kwargs": {"enable_thinking": self.thinking}} if "localhost" in str(self.c.base_url) else {}
        t = time.perf_counter()
        r = await self.c.chat.completions.create(model=self.model, max_tokens=self.max_tokens, temperature=0.0,
                                                 messages=[{"role": "system", "content": system},
                                                           {"role": "user", "content": content}], extra_body=extra)
        dt = time.perf_counter() - t
        u = r.usage
        return r.choices[0].message.content or "", dt, u.prompt_tokens, u.completion_tokens


class AnthropicChat:
    def __init__(self, model, max_tokens=160):
        import anthropic
        self.c = anthropic.AsyncAnthropic()
        self.model, self.max_tokens = model, max_tokens

    async def __call__(self, system, text, png):
        content = []
        if png is not None:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                        "data": base64.b64encode(png).decode()}})
        content.append({"type": "text", "text": text})
        t = time.perf_counter()
        r = await self.c.messages.create(model=self.model, max_tokens=self.max_tokens, system=system,
                                         messages=[{"role": "user", "content": content}])
        dt = time.perf_counter() - t
        txt = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return txt, dt, r.usage.input_tokens, r.usage.output_tokens


# ----------------------------------------------------------------- agents
async def vlm_step(llm, instruction, els, history, png, st: Step):
    text, dt, ti, to = await llm(SYSTEM, user_turn(instruction, els, history), png)
    st.model_s += dt; st.in_tok += ti; st.out_tok += to; st.calls += 1
    return parse_model_action(text)


class S1Client:
    """HTTP client for the Track 1 fast chooser server (s1_server.py)."""

    def __init__(self, url):
        import httpx
        self.c = httpx.AsyncClient(base_url=url, timeout=60)

    async def choose(self, instruction, els, history):
        t = time.perf_counter()
        r = (await self.c.post("/choose", json={"instruction": instruction, "elements": els, "history": history})).json()
        return r, time.perf_counter() - t


async def hybrid_step(s1: S1Client, llm, instruction, els, history, png, st: Step, tau: float):
    if els:
        r, dt = await s1.choose(instruction, els, history)
        st.model_s += dt; st.calls += 1; st.in_tok += r.get("in_tok", 0)
        if r["confidence"] >= tau:
            kind, idx = r["kind"], r.get("index")
            if kind == "done":
                st.source = "s1"; return DoneAction(), "done()"
            e = els[idx]
            if kind == "click":
                st.source = "s1"; return ClickAction(x=e["center"][0], y=e["center"][1]), f"click({e['center'][0]}, {e['center'][1]})"
            if kind == "type":  # S1 picked the field; the VLM writes the text (text-only call)
                q = (f"Task: {instruction}\nYou are about to type into the field \"{e['label']}\". "
                     "Reply with only the exact text to type, nothing else.")
                text, dt2, ti, to = await llm("Answer with only the requested text.", q, None)
                st.model_s += dt2; st.in_tok += ti; st.out_tok += to; st.calls += 1
                st.source = "s1+vlm_text"
                t_ = text.strip().strip('"')
                # focus the field S1 chose, then type the VLM's text
                return [ClickAction(x=e["center"][0], y=e["center"][1]), TypeAction(text=t_)], \
                    f'click({e["center"][0]}, {e["center"][1]}); type("{t_}")'
        st.note = f"s1 conf {r['confidence']:.2f} < tau"
    st.source = "vlm"
    return await vlm_step(llm, instruction, els, history, png, st)


async def run_episode(args, llm, s1, task, variant) -> Episode:
    ep = Episode(agent=args.agent, model=args.model, task=task, variant=variant)
    t0 = time.perf_counter()
    try:
        env, png, cfg = await make_env(task, variant)
    except Exception as e:  # noqa: BLE001
        ep.failure, ep.error = "env_error", repr(e)[:300]
        return ep
    env.tracing = None
    ep.reset_s = time.perf_counter() - t0
    ep.instruction = cfg.description
    try:
        if args.agent == "oracle":
            calls = []
            orig = env.session.execute_action

            async def rec(a):
                calls.append(repr(a)); await orig(a)
            env.session.execute_action = rec
            await env.solve()
            ep.steps = [Step(i=i, action=a) for i, a in enumerate(calls)]
        else:
            history: list[str] = []
            done = False
            for i in range(args.max_steps):
                st = Step(i=i, action="")
                els = await page_elements(env)
                try:
                    if args.agent == "hybrid":
                        action, raw = await hybrid_step(s1, llm, ep.instruction, els, history, png, st, args.tau)
                    else:
                        action, raw = await vlm_step(llm, ep.instruction, els, history, png, st)
                except ValueError as e:  # unparseable model output
                    st.action, st.note = "<parse error>", str(e)[:200]
                    ep.steps.append(st); history.append("(invalid action)")
                    continue
                st.action = raw
                ep.steps.append(st)
                if isinstance(action, DoneAction):
                    done = True
                    break
                t = time.perf_counter()
                for act in (action if isinstance(action, list) else [action]):
                    await env.session.execute_action(act)
                    await asyncio.sleep(0.15)
                png = await env.session.screenshot()
                st.env_s = time.perf_counter() - t
                history.append(raw)
            if not done:
                ep.failure = "max_steps"
        ep.reward = scalar(await env.evaluate())
        ep.success = ep.reward >= 1.0
        if not ep.success and not ep.failure:
            n_parse = sum(s.action == "<parse error>" for s in ep.steps)
            ep.failure = "parse_errors" if n_parse >= max(1, len(ep.steps) // 2) else "wrong_done"
        if ep.success:
            ep.failure = ""
    except Exception as e:  # noqa: BLE001
        ep.failure, ep.error = "runtime_error", repr(e)[:300]
    finally:
        ep.wall_s = time.perf_counter() - t0
        try:
            await env.close()
        except Exception:
            pass
    return ep


async def main(args):
    llm = s1 = None
    if args.agent in ("openai", "hybrid"):
        llm = OpenAIChat(args.base_url, args.model, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    elif args.agent == "anthropic":
        llm = AnthropicChat(args.model)
    if args.agent == "hybrid":
        s1 = S1Client(args.s1_url)
    pack = [(t, v) for t, vs in TASK_PACK.items() for v in vs for _ in range(args.repeats)]
    if args.tasks:
        pack = [p for p in pack if p[0] in args.tasks.split(",")]
    if args.skip_tasks:
        pack = [p for p in pack if p[0] not in args.skip_tasks.split(",")]
    if args.limit:
        pack = pack[: args.limit]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.parallel)

    async def one(tv):
        async with sem:
            ep = await run_episode(args, llm, s1, *tv)
            with out.open("a") as f:
                f.write(json.dumps(asdict(ep)) + "\n")
            print(f"{ep.task}#{ep.variant} reward={ep.reward} steps={len(ep.steps)} {ep.failure} {ep.error[:80]}", flush=True)
            return ep
    eps = await asyncio.gather(*(one(tv) for tv in pack))
    n = len(eps); ok = sum(e.success for e in eps)
    print(json.dumps({"agent": args.agent, "model": args.model, "episodes": n, "success": ok / n}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True, choices=["oracle", "openai", "anthropic", "hybrid"])
    p.add_argument("--model", default="oracle")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--s1-url", default="http://localhost:8100")
    p.add_argument("--tau", type=float, default=0.6)
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--tasks", default="")
    p.add_argument("--skip-tasks", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", required=True)
    asyncio.run(main(p.parse_args()))
