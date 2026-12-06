"""Figures 1-6: A-OKVQA replication. Values are copied from analysis/report_numbers.md
(runs: full = Figs 1, 2, 5, 6; full_q = Fig 3; full, full_q, full_g = Fig 4) and the paper's
Tables 1, 7, 9. Run:  python analysis/figures/fig_replication.py"""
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


# 1 ── Headline: ours vs paper ------------------------------------------------
cats = ["Qwen2.5-VL", "MiniCPM-o", "Ovis2", "Majority vote\n(after discussion)", "DART"]
paper = [61.3, 55.7, 61.0, 67.9, 68.9]
ours = [61.6, 50.3, 56.2, 53.2, 51.5]
fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(cats)); w = 0.36
b1 = ax.bar(x - w / 2 - 0.01, paper, w, color=PAPER, label="Paper", zorder=3)
b2 = ax.bar(x + w / 2 + 0.01, ours, w, color=OURS, label="Our replication", zorder=3)
bar_labels(ax, b1); bar_labels(ax, b2)
ax.axvline(2.5, color=GRID, lw=1.2, zorder=1)
ax.text(1, 75, "Single agents (round 0)", ha="center", color=TXT2, fontsize=10)
ax.text(3.5, 75, "Multi-agent", ha="center", color=TXT2, fontsize=10)
ax.set_xticks(x, cats); ax.set_ylim(0, 80); ax.set_ylabel("VQA accuracy (%)")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=10)
title(None, "A-OKVQA: single agents reproduce, DART does not",
      "Direct-answer val split · ours n = 1,145 · paper n = 1,135 (Tables 1, 7, 9)", fig=fig)
fig.subplots_adjust(top=0.82)
save(fig, "1_headline_ours_vs_paper")

# 2 ── Effect of discussion per agent ----------------------------------------
agents = {"Qwen2.5-VL": (BLUE, (61.3, 68.6), (61.6, 54.5)),
          "MiniCPM-o": (ORANGE, (55.7, 66.8), (50.3, 49.0)),
          "Ovis2": (AQUA, (61.0, 69.2), (56.2, 51.5))}
fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
for ax, key, name in [(axes[0], 1, "Paper (Table 7)"), (axes[1], 2, "Our replication")]:
    offs = {"Qwen2.5-VL": 0, "MiniCPM-o": 0, "Ovis2": 0}
    nudge = {1: {"Qwen2.5-VL": (0.7, -0.5), "Ovis2": (-0.7, 0.6), "MiniCPM-o": (0, 0)},
             2: {"Qwen2.5-VL": (0, 0), "Ovis2": (0, 0), "MiniCPM-o": (0, 0)}}[key]
    for ag, (c, p, o) in agents.items():
        v = p if key == 1 else o
        ax.plot([0, 1], v, color=c, lw=2, marker="o", ms=8, mec="white", mew=1.5, zorder=3)
        ax.text(1.06, v[1] + nudge[ag][1], f"{ag}  {v[1]:.1f}", va="center", fontsize=9.5, color=TXT)
        ax.text(-0.06, v[0] + nudge[ag][0], f"{v[0]:.1f}", va="center", ha="right", fontsize=9.5, color=TXT)
    ax.set_xticks([0, 1], ["Initial answer", "After discussion"]); ax.set_xlim(-0.35, 1.7)
    ax.set_title(name, loc="left", fontsize=11.5, color=TXT, fontweight="bold")
    ax.grid(axis="x", visible=False)
axes[0].set_ylim(44, 73); axes[0].set_ylabel("VQA accuracy (%)")
# avoid overlapping end labels in "ours" (49.0 / 51.5 close): nudge via re-draw not needed at this scale
title(None, "Discussion lifts every agent in the paper, lowers every agent in ours",
      "A-OKVQA, per-agent accuracy before and after one discussion round", fig=fig)
fig.subplots_adjust(top=0.80, wspace=0.35)
save(fig, "2_discussion_effect_per_agent")

# 3 ── Where the loss happens ------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
stages = ["Round-0\nmajority", "Round-1\nmajority", "DART"]
for vals, c, lab in [((86.4, 86.2, 85.8), BLUE, "Agents agreed → no tools (n = 390)"),
                     ((43.8, 38.2, 34.8), RED, "Agents disagreed → tools (n = 755)")]:
    a.plot(range(3), vals, color=c, lw=2, marker="o", ms=8, mec="white", mew=1.5, zorder=3)
    for i, v in enumerate(vals):
        a.text(i, v + 2.2, f"{v:.1f}", ha="center", fontsize=9.5, color=TXT)
    a.text(-0.2, vals[0] - 7 if c == BLUE else 27.5, lab, fontsize=9.5, color=TXT)
a.set_xticks(range(3), stages); a.set_ylim(25, 97); a.set_xlim(-0.3, 2.3)
a.set_ylabel("VQA accuracy (%)"); a.grid(axis="x", visible=False)
a.set_title("a  Accuracy by subset", loc="left", fontsize=11.5, fontweight="bold", color=TXT)
tools = [("detector", 5.8, 23), ("spatial", -1.9, 35), ("attribute", -3.4, 159),
         ("reasoning", -6.1, 507), ("grounder", -8.6, 225), ("ocr", -9.5, 53), ("captioning", -11.1, 9)]
y = np.arange(len(tools))[::-1]
for yi, (t, d, n) in zip(y, tools):
    small = n < 30
    b.barh(yi, d, height=0.6, color=BLUE if d > 0 else RED, alpha=0.45 if small else 1, zorder=3)
    b.text(d + (0.4 if d > 0 else -0.4), yi, f"{d:+.1f}", va="center",
           ha="left" if d > 0 else "right", fontsize=9.5, color=TXT)
b.set_yticks(y, [f"{t}  (n = {n})" for t, _, n in tools])
b.axvline(0, color=TXT2, lw=1); b.set_xlim(-14.5, 9); b.grid(axis="y", visible=False)
b.grid(axis="x", visible=True, color=GRID); b.set_xlabel("Change in majority-vote accuracy, round 0 → round 1 (points)")
b.set_title("b  Change on items that used each tool", loc="left", fontsize=11.5, fontweight="bold", color=TXT)
fig.text(0.99, -0.02, "Faded bars: n < 30, treat as anecdotal.", ha="right", fontsize=9, color=TXT2)
title(None, "The loss comes entirely from items where tools were called",
      "A-OKVQA, n = 1,145 · configuration with the question restored in discussion (full_q)", fig=fig)
fig.subplots_adjust(top=0.80, wspace=0.55)
save(fig, "3_loss_by_tool_subset")

# 4 ── Ablations don't recover it ---------------------------------------------
cfgs = ["As printed\n(paper prompts)", "+ question restored\nin discussion", "+ grounder fixed\n(83% → 5% empty)"]
r1 = [53.2, 54.5, 52.9]; dart = [51.5, 52.2, 51.4]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
x = np.arange(3); w = 0.34
bb1 = ax.bar(x - w / 2 - 0.01, r1, w, color=AQUA, label="Round-1 majority vote", zorder=3)
bb2 = ax.bar(x + w / 2 + 0.01, dart, w, color=OURS, label="DART (aggregator)", zorder=3)
bar_labels(ax, bb1); bar_labels(ax, bb2)
for yv, lab in [(68.9, "Paper DART\n68.9"), (58.3, "Our round-0\nmajority 58.3")]:
    ax.plot([-0.5, 2.5], [yv, yv], color=TXT2, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(2.58, yv, lab, ha="left", va="center", fontsize=9.5, color=TXT2)
ax.set_xlim(-0.5, 3.2)
ax.set_xticks(x, cfgs); ax.set_ylim(0, 75); ax.set_ylabel("VQA accuracy (%)")
ax.legend(loc="lower left", ncol=2, fontsize=10, bbox_to_anchor=(0, 1.0))
title(None, "Neither fix closes the gap",
      "A-OKVQA, n = 1,145 · each ablation re-runs only the affected stages on the same round-0 answers", fig=fig)
fig.subplots_adjust(top=0.82)
save(fig, "4_ablations")

# 5 ── Official vs lenient scoring ---------------------------------------------
cats = ["Round-0 majority", "Round-1 majority", "DART"]
off = [58.3, 53.2, 51.5]; len_ = [82.7, 81.4, 81.3]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
x = np.arange(3); w = 0.34
c1 = ax.bar(x - w / 2 - 0.01, off, w, color=OURS, label="Official VQA accuracy", zorder=3)
c2 = ax.bar(x + w / 2 + 0.01, len_, w, color=ORANGE, label="Lenient: contains an annotator answer (diagnostic)", zorder=3)
bar_labels(ax, c1); bar_labels(ax, c2)
ax.text(2 - w / 2 - 0.01, 51.5 + 7.5, "−6.8 vs\nround 0", ha="center", fontsize=9.5, color=TXT, fontweight="bold")
ax.text(2 + w / 2 + 0.01, 81.3 + 7.5, "−1.4 vs\nround 0", ha="center", fontsize=9.5, color=TXT, fontweight="bold")
ax.set_xticks(x, cats); ax.set_ylim(0, 100); ax.set_ylabel("Accuracy (%)")
ax.legend(loc="lower left", fontsize=9.5, bbox_to_anchor=(0, 1.0), ncol=2)
title(None, "Most of the loss is wording, not wrong answers",
      "A-OKVQA, n = 1,145 (as-printed run) · lenient score is a generous heuristic: compare gaps, not levels", fig=fig)
fig.subplots_adjust(top=0.82)
save(fig, "5_official_vs_lenient")

# 6 ── Tool usage --------------------------------------------------------------
tc = [("reasoning", 507), ("grounder", 225), ("attribute", 159), ("ocr", 53),
      ("spatial", 35), ("detector", 23), ("captioning", 9)]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
y = np.arange(len(tc))[::-1]
ax.barh(y, [n for _, n in tc], height=0.6, color=OURS, zorder=3)
for yi, (_, n) in zip(y, tc):
    ax.text(n + 6, yi, f"{n}  ({100 * n / 1011:.0f}%)", va="center", fontsize=9.5, color=TXT)
ax.set_yticks(y, [t for t, _ in tc]); ax.set_xlim(0, 600)
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True, color=GRID)
ax.set_xlabel("Tool calls")
title(None, "Tools recruited on A-OKVQA",
      "1,011 calls on 755 disagreement items (66% of 1,145) · paper: grounder and captioning most frequent", fig=fig)
fig.subplots_adjust(top=0.80)
save(fig, "6_tool_usage")
print("done")
