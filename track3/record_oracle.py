"""Record reference-solution trajectories (train split only) as SFT data in the
policy's own action syntax. Keeps only episodes whose evaluator score is 1.0."""
import asyncio, base64, json, sys
sys.path.insert(0, "/workspace/track2"); sys.path.insert(0, "/workspace/track3")
import cbsim  # noqa
from cbsim import make_env, scalar
from agentbench import page_elements
from cua_bench import types as T

def fmt(a):
    n = type(a).__name__
    if n == "ClickAction": return f"click({a.x}, {a.y})"
    if n == "RightClickAction": return f"right_click({a.x}, {a.y})"
    if n == "DoubleClickAction": return f"double_click({a.x}, {a.y})"
    if n == "TypeAction": return f'type("{a.text}")'
    if n == "KeyAction": return f'key("{a.key}")'
    if n == "DragAction": return f"drag({a.from_x}, {a.from_y}, {a.to_x}, {a.to_y})"
    return None

async def one(task, v, out, sem):
    async with sem:
        env, png, cfg = await make_env(task, v); env.tracing = None
        steps, hist = [], []
        orig = env.session.execute_action
        async def rec(a):
            s = fmt(a)
            if s:
                shot = await env.session.screenshot(); els = await page_elements(env)
                steps.append({"instruction": cfg.description, "els": els, "history": list(hist),
                              "png": base64.b64encode(shot).decode(), "response": f"ACTION: {s}"})
                hist.append(s)
            await orig(a)
        env.session.execute_action = rec
        await env.solve(); await asyncio.sleep(0.2)
        r = scalar(await env.evaluate())
        if r >= 1:
            shot = await env.session.screenshot(); els = await page_elements(env)
            steps.append({"instruction": cfg.description, "els": els, "history": list(hist),
                          "png": base64.b64encode(shot).decode(), "response": "ACTION: done()"})
            out.extend(steps)
        await env.close()
        return r

async def main():
    from grpo_splits import splits
    train = splits()["train"]; out = []; sem = asyncio.Semaphore(8)
    rs = await asyncio.gather(*(one(t, v, out, sem) for t, v in train for _ in range(4)))
    with open("/workspace/track3/sft_oracle.jsonl", "w") as f:
        for s in out: f.write(json.dumps(s) + "\n")
    print("episodes", len(rs), "kept", sum(r >= 1 for r in rs), "steps", len(out))
asyncio.run(main())
