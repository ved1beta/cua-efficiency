"""Cua Bench simulated tasks as an RL environment service.

One process holds many live headless-chromium envs (cua-bench 0.2.11 simulated
provider, via track2/cbsim). The reward is the task's own @cb.evaluate_task score.

  POST /reset    {"task", "variant"}            -> {"env_id", "png", "instruction", "elements"}
  POST /step     {"env_id", "action": "click(3,4)"} -> {"png", "elements", "error"}
  POST /evaluate {"env_id"}                     -> {"reward"}
  POST /close    {"env_id"}
  GET  /stats                                   -> step/reset counters and timings

Run: /workspace/benchvenv/bin/python -m uvicorn env_server:app --port 8200 (from track3/)
"""
import asyncio, base64, sys, time, uuid
sys.path.insert(0, "/workspace/track2")
import cbsim  # noqa: F401
from cbsim import make_env, scalar
from agentbench import page_elements, parse_model_action
from fastapi import FastAPI
from cua_bench.types import DoneAction

app = FastAPI()
ENVS: dict = {}
STATS = {"resets": 0, "steps": 0, "reset_s": 0.0, "step_s": 0.0, "evals": 0}
LOCK = asyncio.Semaphore(12)

def b64(png): return base64.b64encode(png).decode()

@app.post("/reset")
async def reset(req: dict):
    async with LOCK:
        t = time.perf_counter()
        for attempt in range(3):  # chromium occasionally crashes under load; retry
            try:
                env, png, cfg = await make_env(req["task"], int(req["variant"]))
                break
            except Exception:  # noqa: BLE001
                STATS["reset_retries"] = STATS.get("reset_retries", 0) + 1
                if attempt == 2:
                    raise
                await asyncio.sleep(1)
        env.tracing = None
        eid = uuid.uuid4().hex[:12]; ENVS[eid] = env
        els = await page_elements(env)
        STATS["resets"] += 1; STATS["reset_s"] += time.perf_counter() - t
        return {"env_id": eid, "png": b64(png), "instruction": cfg.description, "elements": els}

@app.post("/step")
async def step(req: dict):
    env = ENVS[req["env_id"]]
    t = time.perf_counter()
    try:
        action, raw = parse_model_action(req["action"])
    except Exception as e:  # noqa: BLE001
        return {"png": None, "elements": None, "error": f"parse: {e}"[:200], "done": False}
    if isinstance(action, DoneAction):
        return {"png": None, "elements": None, "error": "", "done": True}
    await env.session.execute_action(action)
    await asyncio.sleep(0.15)
    png = await env.session.screenshot()
    els = await page_elements(env)
    STATS["steps"] += 1; STATS["step_s"] += time.perf_counter() - t
    return {"png": b64(png), "elements": els, "error": "", "done": False}

@app.post("/evaluate")
async def evaluate(req: dict):
    STATS["evals"] += 1
    return {"reward": scalar(await ENVS[req["env_id"]].evaluate())}

@app.post("/close")
async def close(req: dict):
    env = ENVS.pop(req["env_id"], None)
    if env:
        try: await env.close()
        except Exception: pass
    return {}

@app.get("/stats")
async def stats(): return {**STATS, "live": len(ENVS)}
