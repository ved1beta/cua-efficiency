"""Smoke test: cua-bench-basic task on the simulated (Playwright/headless chromium) provider.

reset -> solve (oracle, recorded) -> evaluate  (expect 1.0)
reset -> random/no-op policy -> evaluate        (expect < 1.0)
and timings for reset / step / screenshot / evaluate.

Usage:
  /workspace/benchvenv/bin/python /workspace/track2/smoke.py [--task typing-input] [--variant 0] [--list] [--all]
"""
from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import time
from pathlib import Path

import cbsim  # noqa: F401  (installs shims before cua_bench task import)
from cbsim import ActionRecorder, list_variants, make_env, scalar
from cua_bench.types import ClickAction, DoneAction, WaitAction
from cua_bench.actions import action_to_dict

OUT = Path("/workspace/track2/out")


async def oracle_run(task, variant, save=True):
    t0 = time.perf_counter()
    env, shot, cfg = await make_env(task, variant)
    t_reset = time.perf_counter() - t0
    try:
        rec = ActionRecorder(env.session)
        t0 = time.perf_counter()
        await env.solve()
        t_solve = time.perf_counter() - t0
        t0 = time.perf_counter()
        score = scalar(await env.evaluate())
        t_eval = time.perf_counter() - t0
        if save:
            d = OUT / f"{task}_v{variant}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "reset.png").write_bytes(shot)
            for i, s in enumerate(rec.steps):
                (d / f"step{i:02d}.png").write_bytes(s["screenshot_before"])
            (d / "final.png").write_bytes(await env.session.screenshot())
        return dict(task=task, variant=variant, instruction=cfg.description, score=score,
                    actions=[action_to_dict(s["action"]) for s in rec.steps],
                    t_reset=t_reset, t_solve=t_solve, t_eval=t_eval)
    finally:
        await env.close()


async def random_run(task, variant, n_steps=5, seed=0):
    rng = random.Random(seed)
    env, shot, cfg = await make_env(task, variant)
    try:
        step_t, shot_t = [], []
        for _ in range(n_steps):
            a = ClickAction(x=rng.randrange(0, 1024), y=rng.randrange(0, 768))
            t0 = time.perf_counter()
            await env.step(a)                         # executes + returns post-action PNG bytes
            step_t.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            await env.session.screenshot()
            shot_t.append(time.perf_counter() - t0)
        await env.step(DoneAction())
        t0 = time.perf_counter()
        score = scalar(await env.evaluate())
        t_eval = time.perf_counter() - t0
        return dict(score=score, step_s=statistics.median(step_t), shot_s=statistics.median(shot_t),
                    t_eval=t_eval)
    finally:
        await env.close()


async def noop_run(task, variant):
    env, _, _ = await make_env(task, variant)
    try:
        await env.step(WaitAction(seconds=0.1))
        await env.step(DoneAction())
        return scalar(await env.evaluate())
    finally:
        await env.close()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="typing-input")
    ap.add_argument("--variant", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="list tasks + variant counts and exit")
    ap.add_argument("--all", action="store_true", help="oracle-check every variant of every task")
    args = ap.parse_args()

    if args.list:
        v = list_variants()
        for k, n in v.items():
            print(f"{k:18s} {n}")
        print("total variants:", sum(v.values()))
        return

    if args.all:
        for task, n in list_variants().items():
            scores = []
            for i in range(n):
                try:
                    scores.append((await oracle_run(task, i, save=False))["score"])
                except Exception as e:  # noqa: BLE001
                    scores.append(f"ERR:{type(e).__name__}")
            print(f"{task:18s} oracle scores: {scores}", flush=True)
        return

    r = await oracle_run(args.task, args.variant)
    print(f"[oracle] {r['task']} v{r['variant']}: {r['instruction']!r}")
    print(f"[oracle] actions: {r['actions']}")
    print(f"[oracle] score={r['score']}  reset={r['t_reset']:.2f}s solve={r['t_solve']:.2f}s eval={r['t_eval']*1000:.1f}ms")
    assert r["score"] == 1.0, "oracle did not reach 1.0"

    nr = await noop_run(args.task, args.variant)
    print(f"[noop]   score={nr}")
    rr = await random_run(args.task, args.variant)
    print(f"[random] score={rr['score']}  median step={rr['step_s']*1000:.1f}ms "
          f"screenshot={rr['shot_s']*1000:.1f}ms eval={rr['t_eval']*1000:.1f}ms")
    assert nr < 1.0 and rr["score"] < 1.0
    print("OK; screenshots in", OUT / f"{args.task}_v{args.variant}")


if __name__ == "__main__":
    asyncio.run(main())
