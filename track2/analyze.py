"""Track 2 leaderboard: success, steps, latency, tokens, $ per successful task, Pareto.

Cost model (stated, editable):
  self-hosted  -- GPU $/hour x model-busy seconds (single-stream serving: an upper bound;
                  a batched server amortizes this further). Default A40 at $0.44/h.
  API          -- provider list price per 1M input/output tokens (--price in,out).
"""
import argparse, json, statistics as st, collections
from pathlib import Path

def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs)-1, int(round(q/100*(len(xs)-1))))] if xs else float("nan")

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+", help="name=path.jsonl[:gpu|api:in_price,out_price]")
ap.add_argument("--gpu-hour", type=float, default=0.44)
ap.add_argument("--out", default="report/leaderboard.json")
a = ap.parse_args()
board, per_task = [], {}
for spec in a.runs:
    name, rest = spec.split("=", 1)
    path, _, pricing = rest.partition(":")
    eps = [json.loads(l) for l in open(path)]
    steps = [s for e in eps for s in e["steps"]]
    model_s = [s["model_s"] for s in steps if s.get("calls", 0)]
    tin = sum(s.get("in_tok", 0) for s in steps); tout = sum(s.get("out_tok", 0) for s in steps)
    if pricing.startswith("api"):
        pin, pout = map(float, pricing.split(":")[1].split(","))
        cost = tin / 1e6 * pin + tout / 1e6 * pout
    else:
        cost = sum(model_s) * a.gpu_hour / 3600
    n = len(eps); ok = sum(e["success"] for e in eps)
    fails = collections.Counter(e["failure"] or "ok" for e in eps)
    src = collections.Counter(s.get("source") or "vlm" for s in steps)
    row = {"agent": name, "episodes": n, "success": round(ok / n, 3),
           "steps_per_task": round(len(steps) / n, 2),
           "model_s_per_step_p50": round(pct(model_s, 50), 3), "model_s_per_step_p99": round(pct(model_s, 99), 3),
           "env_s_per_step_p50": round(pct([s["env_s"] for s in steps if s["env_s"]], 50), 3),
           "in_tok_per_task": round(tin / n), "out_tok_per_task": round(tout / n),
           "usd_total": round(cost, 5), "usd_per_success": round(cost / ok, 5) if ok else None,
           "wall_s_per_task_p50": round(pct([e["wall_s"] for e in eps], 50), 2),
           "failures": dict(fails), "action_source": dict(src)}
    board.append(row)
    for e in eps:
        per_task.setdefault(e["task"], {}).setdefault(name, []).append(e["success"])
# Pareto frontier on (usd_per_success low, success high)
for r in board: r["pareto"] = False
cands = sorted([r for r in board if r["usd_per_success"] and r["agent"] != "oracle"], key=lambda r: (r["usd_per_success"], -r["success"]))
best = -1
for r in cands:
    r["pareto"] = r["success"] > best
    best = max(best, r["success"])
table = {t: {k: round(sum(v)/len(v), 2) for k, v in d.items()} for t, d in per_task.items()}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump({"gpu_hour_usd": a.gpu_hour, "leaderboard": board, "per_task": table}, open(a.out, "w"), indent=1)
for r in board: print(json.dumps(r))
print(json.dumps(table, indent=1))
