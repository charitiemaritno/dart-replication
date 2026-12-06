"""Figures 13-14: RQ1a (answer drift, A-OKVQA run full_g) and RQ1b (unanimous-wrong items,
CV-Bench run fullg). Values are copied from analysis/report_numbers.md.
Run:  python analysis/figures/fig_hypotheses.py"""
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



GRAY = "#c9c9c9"

# 13 ── A-OKVQA answer drift -------------------------------------------------------
rows = [("Agents agreed → no tools", 1170, (96.8, 0.8, 0.0, 2.4)),
        ("Tools used (all)", 2249, (45.0, 9.8, 2.8, 42.4)),
        ("   reasoning", 1513, (42.9, 10.3, 2.9, 43.9)),
        ("   grounder", 667, (48.4, 10.3, 3.4, 37.8)),
        ("   attribute", 473, (44.4, 10.1, 2.3, 43.1)),
        ("   ocr", 158, (47.5, 7.6, 2.5, 42.4)),
        ("   spatial", 104, (49.0, 6.7, 1.0, 43.3))]
cats = [("Same", GRAY), ("More specific", ORANGE), ("Less specific", AQUA), ("Different", BLUE)]
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.9), gridspec_kw={"width_ratios": [2.4, 1]})
y = np.arange(len(rows))[::-1]
left = np.zeros(len(rows))
for j, (name, col) in enumerate(cats):
    v = np.array([r[2][j] for r in rows])
    a.barh(y, v, left=left, height=0.62, color=col, label=name, zorder=3, edgecolor="white", linewidth=2)
    for yi, l, vi in zip(y, left, v):
        if vi >= 6:
            a.text(l + vi / 2, yi, f"{vi:.0f}%", ha="center", va="center", fontsize=9,
                   color=TXT if name == "Same" else "white", fontweight="bold")
    left += v
a.set_yticks(y, [f"{r[0]}  (n = {r[1]:,})" for r in rows]); a.set_xlim(0, 100)
a.grid(axis="y", visible=False); a.grid(axis="x", visible=True, color=GRID)
a.set_xlabel("Share of agent answers (%)")
a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=9.5)
a.set_title("a  How answers changed, round 0 → round 1", loc="left", fontsize=11.5, fontweight="bold", color=TXT, pad=30)
# panel b: what happened to the more-specific answers
b.bar([0], [147], 0.55, color=RED, zorder=3)
b.bar([1], [221 - 147], 0.55, color=GRID, zorder=3)
b.text(0, 151, "147 (67%)", ha="center", fontsize=10, fontweight="bold", color=TXT)
b.text(1, 78, "74", ha="center", fontsize=10, color=TXT)
b.set_xticks([0, 1], ["Right → scored\nwrong", "Other"]); b.set_ylim(0, 175)
b.set_ylabel("'More specific' answers (n = 221)")
b.set_title("b  Cost of becoming\n    more specific", loc="left", fontsize=11.5, fontweight="bold", color=TXT)
fig.text(0.01, -0.07, "Examples:  Afternoon → Late afternoon  ·  Peppers → Green peppers  ·  Books → books and a bust  ·  "
         "Bunt → \"The answer is ambiguous…\"\n'More specific' = keeps the round-0 answer and adds words; rewordings "
         "(chef → chef's uniform) count as 'different', so drift is a lower bound.",
         fontsize=8.8, color=TXT2, ha="left")
title(None, "After tools, answers drift away from the annotators' everyday labels",
      "A-OKVQA (main configuration, full_g) · one row per agent answer · only tool items change", fig=fig)
fig.subplots_adjust(top=0.76, wspace=0.6)
save(fig, "13_aokvqa_answer_drift")

# 14 ── CV-Bench unanimous-wrong: systematic, not random -------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
a.bar([0, 1], [63, 23], 0.55, color=[RED, GRID], zorder=3)
a.text(0, 65, "63 (73%)", ha="center", fontsize=10, fontweight="bold", color=TXT)
a.text(1, 25, "23 (27%)", ha="center", fontsize=10, color=TXT)
a.set_xticks([0, 1], ["Undercount", "Overcount"]); a.set_ylim(0, 75)
a.set_ylabel("Unanimous-wrong counting items")
a.set_title("a  Count (n = 86)", loc="left", fontsize=11.5, fontweight="bold", color=TXT)
a.text(0.5, 71, "median error −1 · p ≈ 0.00001 vs 50/50", ha="center", fontsize=8.8, color=TXT2)
tasks = [("Distance", "(B)", 86, 56, 57, "p ≈ 0.000001"),
         ("Relation", "(B)", 73, 56, 33, "p ≈ 0.04"),
         ("Depth", "(A)", 63, 53, 30, "p ≈ 0.17 (n.s.)")]
x = np.arange(len(tasks)); w = 0.34
bb = b.bar(x - w / 2 - 0.01, [t[3] for t in tasks], w, color=GRAY, label="Option is correct (base rate)", zorder=3)
bw = b.bar(x + w / 2 + 0.01, [t[2] for t in tasks], w, color=RED, label="Option chosen when all three were wrong", zorder=3)
bar_labels(b, bb, fmt="{:.0f}%"); bar_labels(b, bw, fmt="{:.0f}%")
for xi, t in zip(x, tasks):
    b.text(xi, 103, t[5], ha="center", fontsize=8.8, color=TXT2)
b.set_xticks(x, [f"{t[0]}\noption {t[1]}\n(n = {t[4]})" for t in tasks]); b.set_ylim(0, 110)
b.set_ylabel("% of items")
b.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncol=1, fontsize=9)
b.set_title("b  Preferred option (2-choice tasks)", loc="left", fontsize=11.5, fontweight="bold", color=TXT, pad=48)
fig.text(0.01, -0.13, "One-sided binomial tests; counts reconstructed from rounded percentages, treat as indicative. "
         "Option order may encode content (e.g., object order), so (B) may reflect\na content bias rather than position; "
         "counting direction may be partly limited by where the correct count sits among the options.",
         fontsize=8.8, color=TXT2, ha="left")
title(None, "When all agents agree and are wrong, the errors are systematic",
      "CV-Bench, 206 unanimous-but-wrong items (never reached tools) · consistent with shared biases, not random difficulty", fig=fig)
fig.subplots_adjust(top=0.72, wspace=0.35)
save(fig, "14_cvbench_shared_errors")
print("done")
