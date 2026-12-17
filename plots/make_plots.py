"""Regenerate the report figures from the result files in this repo.

Usage (from the repo root):  python plots/make_plots.py
Needs matplotlib. Writes PNGs next to this script.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#c4c4bc"
BLUE, GOOD, CRIT = "#257de0", "#0aac23", "#dc3c3d"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


def titled(ax, title, sub):
    ax.set_title(f"{title}\n", loc="left", fontsize=12, fontweight="bold", pad=14)
    ax.text(0, 1.02, sub, transform=ax.transAxes, color=INK2, fontsize=9)


def track1_waterfall():
    steps = [
        ("Naive (repo path)", "v0_naive_refkernels"),
        ("+ Hub kernels", "v1_naive_hubkernels"),
        ("+ Last-position logits", "v2_letterhead"),
        ("+ Per-form batching", "v3_batched"),
        ("+ Shared-prefix reuse", "v4_prefix"),
    ]
    vals = []
    for _, f in steps:
        d = json.loads((ROOT / "track1/results" / f"{f}.json").read_text())
        vals.append(d["splits"]["demo_real"]["p50_form_s"])
    labels = [s for s, _ in steps] + ["Optimized"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, label in enumerate(labels):
        y = len(labels) - 1 - i
        if i == 0 or i == len(labels) - 1:
            v = vals[0] if i == 0 else vals[-1]
            ax.barh(y, v, color=MUTED, height=0.6)
            ax.text(v + 0.4, y, f"{v:.1f} s", va="center", fontweight="bold")
        else:
            prev, cur = vals[i - 1], vals[i]
            ax.barh(y, prev - cur, left=cur, color=GOOD, alpha=0.6, height=0.6)
            ax.text(prev + 0.4, y, f"−{prev - cur:.1f} s", va="center")
    ax.set_yticks(range(len(labels)), labels[::-1])
    ax.set_xlabel("p50 seconds per real form (A40)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlim(0, vals[0] * 1.12)
    titled(
        ax,
        f"Four changes cut Cua-S1-4B p50 latency per real form {vals[0] / vals[-1]:.1f}x",
        "Green: seconds saved by each step. Grey: total. Top-1 unchanged (0.673).",
    )
    fig.tight_layout()
    fig.savefig(OUT / "track1_latency_waterfall.png")


NAMES = {
    "qwen3.5-0.8b": "Qwen3.5-0.8B",
    "qwen3.5-2b": "Qwen3.5-2B",
    "qwen3.5-4b": "Qwen3.5-4B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.5-35b-a3b-int4": "Qwen3.5-35B-A3B Int4",
    "hybrid(s1-4b+qwen3.5-4b)": "Hybrid S1-4B + 4B",
}


def track2_cost_vs_success():
    lb = json.loads((ROOT / "track2/report/leaderboard.json").read_text())["leaderboard"]
    rows = [r for r in lb if r["agent"] in NAMES]
    ref = next(r for r in lb if r["agent"] == "oracle")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    front = sorted((r for r in rows if r["pareto"]), key=lambda r: r["success"])
    ax.plot(
        [r["success"] * 100 for r in front],
        [r["usd_per_success"] * 1000 for r in front],
        color=BLUE,
        alpha=0.45,
        lw=2,
    )
    offsets = {"qwen3.5-35b-a3b-int4": (-8, -12, "right"), "qwen3.5-4b": (-8, 0, "right"),
               "hybrid(s1-4b+qwen3.5-4b)": (-8, 4, "right"), "qwen3.5-9b": (8, -10, "left")}
    for r in rows:
        x, y = r["success"] * 100, r["usd_per_success"] * 1000
        ax.scatter(x, y, s=60, color=BLUE if r["pareto"] else MUTED, zorder=3,
                   edgecolor="white", linewidth=1.5)
        dx, dy, ha = offsets.get(r["agent"], (8, 0, "left"))
        ax.annotate(f"{NAMES[r['agent']]}  ${y:.2f}", (x, y), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center")
    ax.axvline(ref["success"] * 100, color=INK2, ls="--", lw=1)
    ax.text(ref["success"] * 100 - 0.6, 1.08, f"Reference solution {ref['success'] * 100:.1f}%",
            ha="right", color=INK2)
    ax.set_xlim(40, 100)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Success rate (%)")
    ax.set_ylabel("$ per 1,000 successful tasks")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    titled(ax, "35B-A3B Int4 is cheapest per success; 9B succeeds most often",
           "A40 at $0.44/h x model-busy time, 76 episodes per agent. Blue: cost/success frontier.")
    fig.tight_layout()
    fig.savefig(OUT / "track2_cost_vs_success.png")


def track2_task_heatmap():
    files = [("Reference", "oracle")] + [
        ("0.8B", "qwen3.5-0.8b"), ("2B", "qwen3.5-2b"), ("4B", "qwen3.5-4b"),
        ("9B", "qwen3.5-9b"), ("35B-A3B", "qwen3.5-35b-a3b-int4"), ("Hybrid", "hybrid-s1-4b"),
    ]
    table = {}
    for label, f in files:
        agg = defaultdict(lambda: [0, 0])
        for line in (ROOT / "track2/runs" / f"{f}.jsonl").read_text().splitlines():
            e = json.loads(line)
            agg[e["task"]][0] += bool(e["success"])
            agg[e["task"]][1] += 1
        table[label] = {t: 100 * s / n for t, (s, n) in agg.items()}
    tasks = sorted(table["0.8B"])
    agents = [label for label, _ in files]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for j, a in enumerate(agents):
        for i, t in enumerate(tasks):
            v = table[a].get(t, float("nan"))
            color = MUTED if a == "Reference" else BLUE
            alpha = 0.35 if a == "Reference" else 0.05 + 0.55 * v / 100
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, color=color, alpha=alpha))
            ax.text(j + 0.5, i + 0.5, f"{v:.0f}", ha="center", va="center",
                    fontweight="bold" if v >= 60 else "normal")
    ax.set_xlim(0, len(agents))
    ax.set_ylim(len(tasks), 0)
    ax.set_xticks([j + 0.5 for j in range(len(agents))], agents)
    ax.set_yticks([i + 0.5 for i in range(len(tasks))], tasks)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Right-click menus and typing split the agents\n", loc="left",
                 fontsize=12, fontweight="bold", pad=34)
    ax.text(0, 1.13, "Success by task (%), 10 to 14 episodes per cell. Darker = higher.",
            transform=ax.transAxes, color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "track2_success_by_task.png")


def track3_success_by_policy():
    pols = [("Base", "base08/eval_base", MUTED, 1.0), ("SFT", "sft08/eval_sft", BLUE, 1.0),
            ("GRPO from base", "grpo08/eval_grpo", CRIT, 0.55),
            ("SFT then GRPO", "sftgrpo08/eval_sftgrpo", BLUE, 0.4)]
    splits = [("train", "Train variants"), ("heldout_variants", "Held-out variants"),
              ("heldout_task", "Held-out task\n(toggle-switch)")]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    w = 0.2
    for k, (name, f, color, alpha) in enumerate(pols):
        d = json.loads((ROOT / "track3/runs" / f"{f}.json").read_text())
        xs = [i + (k - 1.5) * w for i in range(len(splits))]
        ys = [d[s]["success"] * 100 for s, _ in splits]
        ax.bar(xs, ys, width=w * 0.9, color=color, alpha=alpha, label=name)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.5, f"{y:.0f}", ha="center", fontsize=9,
                    fontweight="bold" if name == "SFT" else "normal")
    ax.set_xticks(range(len(splits)), [s for _, s in splits])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Success (%)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.02))
    titled(ax, "SFT takes held-out success from 38.9% to 91.7%; GRPO from base collapses",
           "Qwen3.5-0.8B, LoRA r=16, greedy decoding, 3 repeats per variant.")
    fig.tight_layout()
    fig.savefig(OUT / "track3_success_by_policy.png")


def track3_reward_curves():
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, f, color in [("GRPO from base", "grpo08", CRIT), ("SFT then GRPO", "sftgrpo08", BLUE)]:
        log = [json.loads(x) for x in (ROOT / "track3/runs" / f / "train_log.jsonl").read_text().splitlines()]
        it = [r["iter"] for r in log]
        rw = [r["reward_mean"] for r in log]
        ax.plot(it, rw, color=color, lw=2, marker="o", ms=3, alpha=0.85)
        ax.annotate(f"{name}\nmean {sum(rw) / len(rw):.2f}", (it[-1], rw[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 30)
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("Mean reward")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    titled(ax, "From base, sampled reward stayed noisy while greedy success collapsed",
           "Mean task-evaluator reward over 5 groups x 6 rollouts per iteration.")
    fig.tight_layout()
    fig.savefig(OUT / "track3_grpo_reward.png")


if __name__ == "__main__":
    track1_waterfall()
    track2_cost_vs_success()
    track2_task_heatmap()
    track3_success_by_policy()
    track3_reward_curves()
