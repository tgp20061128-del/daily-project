# -*- coding: utf-8 -*-
"""Regenerate upgraded figures for the multi-group collusion paper.
Fig 2: (a) MST of the five hospitals + (b) dendrogram of the merge history.
Fig 3: grouped F1 bars with mean +/- std error bars (from canonical data).
All numbers verified against canonical_results_aggregated.csv and the
confirmed five-hospital case (merge sequence [0.02, 0.29, 0.32, 0.66],
MST total 1.29, cut point 0.49).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE  # figures/ directory

RED = "#C0392B"
BLUE = "#2878B5"
DGRAY = "#333333"
LGRAY = "#7F7F7F"
ORANGE = "#FF7F0E"
GREEN = "#2CA02C"
LBLUE = "#1F77B4"

plt.rcParams.update({
    "font.size": 10,
    "axes.linewidth": 0.8,
    "axes.edgecolor": DGRAY,
    "xtick.color": DGRAY,
    "ytick.color": DGRAY,
    "text.color": DGRAY,
    "axes.labelcolor": DGRAY,
})

# ---------------------------------------------------------------- fig 2
fig = plt.figure(figsize=(7.0, 2.75))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.30,
                      left=0.06, right=0.985, top=0.82, bottom=0.16)

# ---- panel (a): MST ----
ax = fig.add_subplot(gs[0, 0])
ax.set_title("(a) MST of the five hospitals", fontsize=10.5,
             fontweight="bold", color=DGRAY, pad=6)
pos = {"A": (0.0, 0.55), "B": (1.0, 0.55), "E": (2.25, 0.55),
       "D": (3.25, 1.15), "C": (3.25, -0.05)}
edges = [("A", "B", "0.02", RED, "-"),
         ("B", "E", "0.66 (cut)", RED, (0, (4, 3))),
         ("E", "D", "0.32", DGRAY, "-"),
         ("D", "C", "0.29", DGRAY, "-")]
for u, v, lab, col, ls in edges:
    x1, y1 = pos[u]
    x2, y2 = pos[v]
    ax.plot([x1, x2], [y1, y2], color=col, lw=1.6, linestyle=ls, zorder=1)
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    if (u, v) == ("B", "E"):
        ax.text(mx, my + 0.14, lab, ha="center", va="bottom",
                fontsize=9, color=RED, fontweight="bold")
    elif (u, v) == ("A", "B"):
        ax.text(mx, my + 0.14, lab, ha="center", va="bottom", fontsize=9)
    elif (u, v) == ("E", "D"):
        ax.text(mx + 0.12, my, lab, ha="left", va="center", fontsize=9)
    else:  # D-C
        ax.text(mx + 0.13, my, lab, ha="left", va="center", fontsize=9)
for n, (x, y) in pos.items():
    col = RED if n in ("A", "B") else BLUE
    ax.add_patch(Circle((x, y), 0.17, facecolor="white", edgecolor=col,
                        lw=2.0, zorder=3))
    ax.text(x, y, n, ha="center", va="center", fontsize=11,
            fontweight="bold", color=col, zorder=4)
# halos around the two clusters
ax.add_patch(FancyBboxPatch((-0.38, 0.16), 1.76, 0.78,
             boxstyle="round,pad=0.02,rounding_size=0.12",
             facecolor="none", edgecolor=RED, lw=1.1, linestyle=(0, (4, 3))))
ax.add_patch(FancyBboxPatch((1.92, -0.44), 1.76, 1.98,
             boxstyle="round,pad=0.02,rounding_size=0.12",
             facecolor="none", edgecolor=BLUE, lw=1.1, linestyle=(0, (4, 3))))
ax.text(0.5, -0.02, "{A, B}", ha="center", va="top", fontsize=9.5,
        color=RED, fontweight="bold")
ax.text(2.8, -0.62, "{C, D, E}", ha="center", va="top", fontsize=9.5,
        color=BLUE, fontweight="bold")
ax.set_xlim(-0.55, 3.85)
ax.set_ylim(-0.85, 1.55)
ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.set_aspect("equal")

# ---- panel (b): dendrogram ----
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_title("(b) Dendrogram (merge history)", fontsize=10.5,
              fontweight="bold", color=DGRAY, pad=6)
# leaf x positions: A=0, B=1, C=2, D=3, E=4
# merges (Boruvka rounds): A-B @0.02, C-D @0.29, {C,D}-E @0.32,
# {A,B}-{C,D,E} @0.66. Cluster centres (midpoint of children):
# {A,B}->0.5, {C,D}->2.5, {C,D,E}->3.25, root->1.875
LW = 1.6
# A-B branch (red)
ax2.plot([0, 0], [0, 0.02], color=RED, lw=LW)
ax2.plot([1, 1], [0, 0.02], color=RED, lw=LW)
ax2.plot([0, 1], [0.02, 0.02], color=RED, lw=LW)
# C-D branch (blue)
ax2.plot([2, 2], [0, 0.29], color=BLUE, lw=LW)
ax2.plot([3, 3], [0, 0.29], color=BLUE, lw=LW)
ax2.plot([2, 3], [0.29, 0.29], color=BLUE, lw=LW)
# {C,D}-E merge (blue)
ax2.plot([2.5, 2.5], [0.29, 0.32], color=BLUE, lw=LW)
ax2.plot([4, 4], [0, 0.32], color=BLUE, lw=LW)
ax2.plot([2.5, 4], [0.32, 0.32], color=BLUE, lw=LW)
# stems to the root + top bar (dark grey)
ax2.plot([0.5, 0.5], [0.02, 0.66], color=DGRAY, lw=LW)
ax2.plot([3.25, 3.25], [0.32, 0.66], color=DGRAY, lw=LW)
ax2.plot([0.5, 3.25], [0.66, 0.66], color=DGRAY, lw=LW)
# leaf dots
for x in range(5):
    ax2.plot([x], [0], marker="o", ms=4.5, color=DGRAY, zorder=5)
# merge-height labels
ax2.text(0.5, 0.055, "0.02", ha="center", va="bottom", fontsize=9,
         color=RED, fontweight="bold")
ax2.text(2.5, 0.315, "0.29", ha="center", va="bottom", fontsize=9,
         color=BLUE, fontweight="bold")
ax2.text(3.85, 0.345, "0.32", ha="center", va="bottom", fontsize=9,
         color=BLUE, fontweight="bold")
ax2.text(1.875, 0.685, "0.66", ha="center", va="bottom", fontsize=9,
         color=DGRAY, fontweight="bold")
# cut line at t = 0.49
ax2.axhline(0.49, color=RED, lw=1.2, linestyle=(0, (5, 3)), zorder=1)
ax2.text(-0.38, 0.515, "cut $t = 0.49$", ha="left", va="bottom",
         fontsize=9, color=RED, fontweight="bold")
# gap annotation (double arrow on the right, 0.32 -> 0.66)
ax2.annotate("", xy=(4.62, 0.66), xytext=(4.62, 0.32),
             arrowprops=dict(arrowstyle="<->", color=RED, lw=1.2))
ax2.text(4.74, 0.49, "gap 0.34", ha="left", va="center", fontsize=9,
         color=RED, fontweight="bold", rotation=90)
ax2.set_xlim(-0.45, 5.05)
ax2.set_ylim(0, 0.78)
ax2.set_xticks([0, 1, 2, 3, 4])
ax2.set_xticklabels(["A", "B", "C", "D", "E"], fontsize=10,
                    fontweight="bold")
ax2.set_yticks([0, 0.2, 0.4, 0.6])
ax2.set_yticklabels(["0", "0.2", "0.4", "0.6"], fontsize=9)
ax2.set_ylabel("Merge distance", fontsize=10)
ax2.tick_params(length=3)
for s in ["top", "right"]:
    ax2.spines[s].set_visible(False)

fig.savefig(os.path.join(OUT, "fig2_case.pdf"))
fig.savefig(os.path.join(OUT, "fig2_case.png"), dpi=150)
plt.close(fig)
print("fig2_case.pdf written")

# ---------------------------------------------------------------- fig 3
# F1 mean / std from canonical_results_aggregated.csv (5 seeds)
configs = ["A", "B", "C", "D"]
xlabels = ["A\n2 groups", "B\n3 groups", "C\nnoise", "D\n>50%"]
ours = np.array([1.0, 1.0, 0.76, 1.0])
ours_sd = np.array([0.0, 0.0, 0.21908902300206645, 0.0])
single = np.array([0.6254545454545455, 0.4131868131868132,
                   0.6254545454545455, 0.5333333333333333])
single_sd = np.array([0.05691809397272195, 0.23742367957461802,
                      0.05691809397272195, 0.2981423969999719])
thresh = np.array([1.0, 1.0, 0.76, 1.0])
thresh_sd = np.array([0.0, 0.0, 0.21908902300206645, 0.0])

fig3, ax3 = plt.subplots(figsize=(3.7, 2.95))
x = np.arange(4)
w = 0.26
b1 = ax3.bar(x - w, ours, w, yerr=ours_sd, capsize=3.5,
             label="Ours", color=LBLUE, edgecolor="white", linewidth=0.6,
             error_kw=dict(ecolor="#222222", lw=1.1, capthick=1.1))
b2 = ax3.bar(x, single, w, yerr=single_sd, capsize=3.5,
             label="Single-cut", color=ORANGE, edgecolor="white",
             linewidth=0.6,
             error_kw=dict(ecolor="#222222", lw=1.1, capthick=1.1))
b3 = ax3.bar(x + w, thresh, w, yerr=thresh_sd, capsize=3.5,
             label="Threshold 0.60", color=GREEN, edgecolor="white",
             linewidth=0.6,
             error_kw=dict(ecolor="#222222", lw=1.1, capthick=1.1))
# value labels just above mean + std
for bars, vals, sds in [(b1, ours, ours_sd), (b2, single, single_sd),
                        (b3, thresh, thresh_sd)]:
    for rect, v, s in zip(bars, vals, sds):
        ax3.text(rect.get_x() + rect.get_width() / 2, v + s + 0.045,
                 f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
ax3.set_xticks(x)
ax3.set_xticklabels(xlabels, fontsize=9)
ax3.set_ylabel("F1 score", fontsize=10)
ax3.set_ylim(0, 1.30)
ax3.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax3.tick_params(labelsize=9, length=3)
ax3.yaxis.grid(True, color="#DDDDDD", linewidth=0.7, linestyle="-")
ax3.set_axisbelow(True)
for s in ["top", "right"]:
    ax3.spines[s].set_visible(False)
ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3,
           frameon=False, fontsize=8.5)
fig3.tight_layout()
fig3.savefig(os.path.join(OUT, "fig3_f1.pdf"), bbox_inches="tight")
fig3.savefig(os.path.join(OUT, "fig3_f1.png"), dpi=150,
             bbox_inches="tight")
plt.close(fig3)
print("fig3_f1.pdf written")
