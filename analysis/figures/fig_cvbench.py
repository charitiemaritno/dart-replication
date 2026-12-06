"""Figures 7-12: CV-Bench extension. Values are copied from analysis/report_numbers.md
(run fullg; Fig 12 also uses A-OKVQA run full). Run:  python analysis/figures/fig_cvbench.py"""
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
RED = "#ec4647"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
OURS, PAPER = BLUE, ORANGE

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
    "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "text.color": TXT, "legend.frameon": False,
})


def title(ax_or_fig, t, sub, fig=None):
    f = fig or ax_or_fig
    f.suptitle(t, x=0.02, y=0.985, ha="left", fontsize=14, fontweight="bold", color=TXT)
    f.text(0.02, 0.915, sub, ha="left", fontsize=10.5, color=TXT2)


def bar_labels(ax, bars, fmt="{:.1f}", dy=0.8):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=9.5, color=TXT)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)



YELLOW = "#f2a600"

# 7 ── CV-Bench headline, overall + per task ------------------------------------
cats = ["Overall\n(official)", "Count", "Relation", "Depth", "Distance"]
qwen = [79.34, 66.37, 89.23, 86.50, 79.00]   # exact values from report.json
r0m = [78.90, 70.43, 83.23, 87.00, 76.83]
dart = [77.99, 69.29, 86.15, 82.83, 76.67]
fig, ax = plt.subplots(figsize=(10, 4.9))
x = np.arange(len(cats)); w = 0.26
bs = [ax.bar(x + k * (w + 0.015), v, w, color=c, label=l, zorder=3)
      for k, v, c, l in [(-1, qwen, AQUA, "Best single agent (Qwen2.5-VL)"),
                         (0, r0m, ORANGE, "Round-0 majority vote"),
                         (1, dart, BLUE, "DART")]]
for b in bs: bar_labels(ax, b, dy=0.6)
for i, (d, r) in enumerate(zip(dart, r0m)):
    ax.text(x[i] + w + 0.015, 99, f"{d - r:+.1f}", ha="center", fontsize=9.5, fontweight="bold",
            color=TXT)
ax.axvline(0.5, color=GRID, lw=1.2, zorder=1)
ax.set_xticks(x, cats); ax.set_ylim(0, 104); ax.set_xlim(-0.5, 4.5); ax.set_ylabel("Accuracy (%)")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9.5)
title(None, "CV-Bench: DART is roughly neutral overall, but not within tasks",
      "n = 2,638 · overall = official score (mean of 2D and 3D) · bold numbers at top: DART minus round-0 majority", fig=fig)
fig.subplots_adjust(top=0.80)
save(fig, "7_cvbench_headline_by_task")

# 8 ── CV-Bench: tool vs no-tool items -----------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.8))
stages = ["Round-0\nmajority", "Round-1\nmajority", "DART"]
for vals, c, lab, fl in [((88.8, 88.7, 88.7), BLUE, "Agents agreed → no tools (n = 1,833)", "flips: 3 right→wrong, 1 wrong→right"),
                         ((56.1, 52.9, 54.4), RED, "Agents disagreed → tools (n = 805)", "flips: 133 right→wrong, 119 wrong→right")]:
    ax.plot(range(3), vals, color=c, lw=2, marker="o", ms=8, mec="white", mew=1.5, zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 2.2, f"{v:.1f}", ha="center", fontsize=9.5, color=TXT)
    ax.text(-0.2, vals[0] - 8, lab, fontsize=9.5, color=TXT)
    ax.text(-0.2, vals[0] - 12.5, fl, fontsize=8.5, color=TXT2)
ax.set_xticks(range(3), stages); ax.set_ylim(35, 97); ax.set_xlim(-0.3, 2.3)
ax.set_ylabel("Accuracy (%)"); ax.grid(axis="x", visible=False)
title(None, "As on A-OKVQA, all movement is on tool items",
      "CV-Bench, n = 2,638 · flips counted from round-0 majority to DART", fig=fig)
fig.subplots_adjust(top=0.82)
save(fig, "8_cvbench_tools_vs_no_tools")

# 9 ── Same tool, opposite effects ---------------------------------------------
rows = [("Relation · spatial", 55.6, 67.8, 171, 24, 45),
        ("Distance · spatial", 64.3, 63.9, 230, 36, 35),
        ("Count · detector", 47.3, 44.8, 239, 28, 22),
        ("Depth · spatial", 63.6, 44.7, 132, 40, 15)]
fig, ax = plt.subplots(figsize=(9, 4.4))
y = np.arange(len(rows))[::-1]
for yi, (lab, a, b_, n, rw, wr) in zip(y, rows):
    d = b_ - a
    ax.barh(yi, d, height=0.6, color=BLUE if d > 0 else RED, zorder=3)
    ax.text(d + (0.6 if d >= 0 else -0.6), yi, f"{d:+.1f}", va="center",
            ha="left" if d >= 0 else "right", fontsize=10, fontweight="bold", color=TXT)
    ax.text(21.5, yi, f"{a:.1f} → {b_:.1f}   ·   {wr} fixed, {rw} broken", va="center", fontsize=9, color=TXT2)
ax.set_yticks(y, [f"{l}  (n = {r[3]})" for l, r in zip([r[0] for r in rows], rows)])
ax.axvline(0, color=TXT2, lw=1); ax.set_xlim(-24, 20)
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True, color=GRID)
ax.set_xlabel("DART minus round-0 majority (points), on items that used the tool")
ax.text(21.5, len(rows) - 0.35, "accuracy  ·  answers fixed / broken", fontsize=8.5, color=TXT2)
title(None, "Same tool, opposite effects: the spatial tool helps relations, hurts depth",
      "CV-Bench · agents are told to treat tool output as factual, whether or not the tool is reliable for that judgment", fig=fig)
fig.subplots_adjust(top=0.80, right=0.70)
save(fig, "9_cvbench_tool_effect_by_task")

# 10 ── Tool routing by task ---------------------------------------------------
tasks = ["Count", "Relation", "Depth", "Distance"]
n_task = {"Count": 788, "Relation": 650, "Depth": 600, "Distance": 600}
calls = {"detector": [239, 0, 0, 0], "spatial": [22, 171, 132, 230],
         "reasoning": [21, 0, 3, 0], "grounder": [16, 0, 0, 0]}
cols = {"detector": BLUE, "spatial": ORANGE, "reasoning": AQUA, "grounder": YELLOW}
fig, ax = plt.subplots(figsize=(8.5, 4.8))
y = np.arange(len(tasks))[::-1]; left = np.zeros(len(tasks))
for t, v in calls.items():
    v = np.array(v)
    ax.barh(y, v, left=left, height=0.6, color=cols[t], label=t, zorder=3, edgecolor="white", linewidth=2)
    for yi, l, vi in zip(y, left, v):
        if vi >= 60:
            ax.text(l + vi / 2, yi, str(vi), ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
    left += v
used = {"Count": 272, "Relation": 171, "Depth": 132, "Distance": 230}
for yi, t, l in zip(y, tasks, left):
    ax.text(l + 6, yi, f"{used[t]} of {n_task[t]} items used tools ({100*used[t]/n_task[t]:.0f}%)", va="center", fontsize=9, color=TXT2)
ax.set_yticks(y, tasks); ax.set_xlim(0, 480)
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True, color=GRID); ax.set_xlabel("Tool calls")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=9.5)
title(None, "The planner routes tools sensibly by task",
      "CV-Bench, 834 tool calls on 805 disagreement items (31% of 2,638)", fig=fig)
fig.subplots_adjust(top=0.78)
save(fig, "10_cvbench_tool_routing")

# 11 ── Unanimous-but-wrong (gate misses) ---------------------------------------
uw = [("Count", 86, 516), ("Distance", 57, 370), ("Relation", 33, 479), ("Depth", 30, 468)]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
y = np.arange(len(uw))[::-1]
ax.barh(y, [w_ for _, w_, _ in uw], height=0.6, color=RED, zorder=3)
for yi, (t, w_, n) in zip(y, uw):
    ax.text(w_ + 1.5, yi, f"{w_}  ({100*w_/n:.1f}% of {n} unanimous items)", va="center", fontsize=9.5, color=TXT)
ax.set_yticks(y, [t for t, _, _ in uw]); ax.set_xlim(0, 140)
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True, color=GRID)
ax.set_xlabel("Items where all three agents agreed on a wrong answer")
title(None, "206 items where shared errors kept tools from being called",
      "CV-Bench · unanimous round-0 answers never reach the planner (disagreement gate)", fig=fig)
fig.subplots_adjust(top=0.78)
save(fig, "11_cvbench_unanimous_wrong")

# 12 ── Cross-dataset summary ----------------------------------------------------
lab = ["A-OKVQA\nofficial VQA accuracy", "A-OKVQA\nlenient (diagnostic)", "CV-Bench\nofficial (letter match)"]
val = [-6.8, -1.4, -0.9]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
x = np.arange(3)
ax.bar(x, val, 0.5, color=[RED, ORANGE, BLUE], zorder=3)
for xi, v in zip(x, val):
    ax.text(xi, v - 0.35, f"{v:+.1f}", ha="center", va="top", fontsize=10.5, fontweight="bold", color=TXT)
ax.axhline(0, color=TXT2, lw=1)
ax.set_xticks(x, lab); ax.set_ylim(-8.5, 1); ax.set_ylabel("DART minus round-0 majority (points)")
ax.tick_params(axis="x", length=0, pad=10)
ax.xaxis.set_ticks_position("top")
title(None, "Once wording is set aside, DART's effect is small on both datasets",
      "A-OKVQA n = 1,145 (as-printed run) · CV-Bench n = 2,638 · scores differ, so compare direction and size loosely", fig=fig)
fig.subplots_adjust(top=0.72)
save(fig, "12_cross_dataset_summary")
print("done")
