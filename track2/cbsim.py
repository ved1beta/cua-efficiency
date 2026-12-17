"""Helpers to run cua-bench-basic tasks on the *simulated* (Playwright) provider.

The repo's cua-bench (0.4.x) removed the simulated provider; we run the repo's
task folders (/workspace/cua/libs/cua-bench/datasets/cua-bench-basic/*) against
cua-bench==0.2.11 (last release with the Playwright "simulated" provider),
installed in /workspace/benchvenv. Two shims are needed:
  1. tasks import `cua_bench.images.image` (added in 0.3) -> stub module.
  2. tasks declare provider "native" -> overridden to "simulated".
Plus an optional fix for the simulated window iframe rendering ~150px tall
(copied from cua_bench_s1.datagen.cua_bench_basic.fit_window_layout).
"""
from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("CUA_TELEMETRY_ENABLED", "false")

# --- shim 1: cua_bench.images (0.3+ API used by the task main.py files) ---
if "cua_bench.images" not in sys.modules:
    _m = types.ModuleType("cua_bench.images")
    _m.image = lambda name, *a, **k: f"stub:{name}"  # value is ignored by simulated provider
    sys.modules["cua_bench.images"] = _m

import cua_bench  # noqa: E402
from cua_bench.core import make  # noqa: E402

BASIC_DIR = Path("/workspace/cua/libs/cua-bench/datasets/cua-bench-basic")
ENV_NAMES = sorted(p.name for p in BASIC_DIR.iterdir() if (p / "main.py").exists())

_FIT_WINDOW_JS = """
(() => {
  const f = document.querySelector('iframe[pid="%(pid)s"]');
  if (!f) return null;
  f.style.height = %(h)d + 'px'; f.style.minHeight = %(h)d + 'px'; f.style.flex = 'none';
  let p = f.parentElement, n = 0;
  while (p && n < 4) { p.style.height = 'auto'; p.style.minHeight = %(h)d + 'px'; p = p.parentElement; n++; }
  const r = f.getBoundingClientRect();
  return {x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height)};
})()
"""


def list_variants(split: str = "train") -> dict[str, int]:
    """{task_name: n_variants}; variants = len(tasks_config_fn())."""
    return {n: len(make(str(BASIC_DIR / n), split=split).tasks_config_fn()) for n in ENV_NAMES}


async def fit_window_layout(session) -> None:
    for pid, idx in session._pid_to_index.items():
        h = int(session._state["windows"][idx]["height"])
        await session.page.evaluate(_FIT_WINDOW_JS % {"pid": pid, "h": h})


async def patch_screen_xy(session) -> None:
    """Some oracles (right-click-menu) compute screen coords as rect + window.screenX/Y,
    which is 0 inside the simulated provider's iframe. Make screenX/Y report the
    iframe's offset on the desktop so those oracles click the right place."""
    for pid in session._pid_to_index:
        r = await session.page.evaluate(
            f"(() => {{ const f = document.querySelector('iframe[pid=\"{pid}\"]'); if (!f) return null;"
            f" const r = f.getBoundingClientRect(); return {{x: r.x, y: r.y}}; }})()")
        if r:
            await session.execute_javascript(pid, (
                f"Object.defineProperty(window, 'screenX', {{get: () => {r['x']}, configurable: true}});"
                f"Object.defineProperty(window, 'screenY', {{get: () => {r['y']}, configurable: true}}); 1"))


class ActionRecorder:
    """Wraps session.execute_action so EVERY action (agent steps via env.step and
    oracle actions, which call session.execute_action directly or via
    click_element -> env.step) is logged with a pre-action screenshot + timing."""

    def __init__(self, session, capture_screens: bool = True):
        self.session = session
        self.capture = capture_screens
        self.steps: list[dict[str, Any]] = []
        self._orig = session.execute_action

        async def wrapped(action):
            shot = await session.screenshot() if self.capture else None
            t0 = time.perf_counter()
            await self._orig(action)
            self.steps.append({"action": action, "screenshot_before": shot,
                               "exec_s": time.perf_counter() - t0})

        session.execute_action = wrapped


async def make_env(task: str, variant: int, *, split: str = "train", headless: bool = True,
                   fit_layout: bool = False, max_steps: int | None = None, os_type: str | None = "win11"):
    """Create + reset an env on the simulated provider. Returns (env, screenshot_png, task_cfg).
    os_type: desktop skin (win11|win10|macos); None keeps the task's "linux" (unstyled in 0.2.11)."""
    env = make(str(BASIC_DIR / task), split=split)
    env.headless = headless
    env.max_steps = max_steps
    tasks = env.tasks_config_fn()
    for t in tasks:
        t.computer = {**(t.computer or {}), "provider": "simulated"}
        if os_type:  # 0.2.11 ships desktop CSS for win11/win10/macos only, not "linux"
            t.computer["setup_config"] = {**t.computer.get("setup_config", {}), "os_type": os_type}
    env.tasks = tasks
    env.current_task = tasks[variant]  # NB: Environment.reset ignores task_id once current_task is set
    shot, cfg = await env.reset(task_id=variant)
    await patch_screen_xy(env.session)
    if fit_layout:
        await fit_window_layout(env.session)
        shot = await env.session.screenshot()
    return env, shot, cfg


def scalar(result) -> float:
    if isinstance(result, (list, tuple)):
        result = result[0] if result else 0.0
    if isinstance(result, dict):
        result = result.get("reward", 0.0)
    return float(result)
