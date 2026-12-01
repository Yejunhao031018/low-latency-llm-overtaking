#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Polished accuracy-latency Pareto figure (colorblind-safe palette)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager as fm
import os

for p in ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
    fm.fontManager.addfont(p)
plt.rcParams["font.family"] = "Liberation Sans"
sns.set_context("paper", font_scale=1.0)
sns.set_style("whitegrid", {"grid.color": "#e5e7eb", "axes.edgecolor": "#9ca3af"})

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"; GRAY = "#8c8c8c"; ORANGE = "#E69F00"; GREEN = "#009E73"

models = [
    ("0.5B", 75.7, 0.86, GRAY),
    ("1.5B", 87.8, 1.08, GRAY),
    ("1.5B-short\n(ours)", 86.1, 0.59, BLUE),
    ("3B (4-bit)", 71.3, 2.02, GRAY),
    ("7B (4-bit\nzero-shot)", 69.6, 1.41, GRAY),
]
names = [m[0] for m in models]
acc = [m[1] for m in models]
lat = [m[2] for m in models]
cols = [m[3] for m in models]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=200)

bars = ax1.bar(names, lat, color=cols, edgecolor="white", linewidth=0.6, width=0.62)
for b, v in zip(bars, lat):
    ax1.text(b.get_x() + b.get_width()/2, v + 0.03, f"{v:.2f}",
             ha="center", va="bottom", fontsize=9.5, fontweight="bold",
             color="#111827")
ax1.set_ylabel("Decision latency (s)", fontsize=10)
ax1.set_title("(a) Latency", fontsize=11, fontweight="bold", pad=8)
ax1.set_ylim(0, 2.5)
ax1.tick_params(axis="x", labelsize=7.5)
ax1.tick_params(axis="y", labelsize=9)
sns.despine(ax=ax1)

# explicit annotation offsets to avoid overlap
annot = {
    "0.5B": (0.86, 75.7, 14, -8, "left"),
    "1.5B": (1.08, 87.8, 8, 6, "left"),
    "1.5B-short\n(ours)": (0.59, 86.1, -4, 12, "right"),
    "3B (4-bit)": (2.02, 71.3, -10, 8, "right"),
    "7B (4-bit\nzero-shot)": (1.41, 69.6, 4, -12, "left"),
}
for (n, a, l, c) in models:
    ax2.scatter(l, a, s=85, color=c, zorder=3, edgecolor="white", linewidth=0.7)
    x0, y0, dx, dy, ha = annot[n]
    ax2.annotate(n, (x0, y0), xytext=(dx, dy), textcoords="offset points",
                 ha=ha, fontsize=7.5, color="#374151",
                 fontweight="bold" if c == BLUE else "normal")
ax2.set_xlabel("Decision latency (s)", fontsize=10)
ax2.set_ylabel("Decision accuracy (%)", fontsize=10)
ax2.set_title("(b) Accuracy–latency Pareto", fontsize=11, fontweight="bold", pad=8)
ax2.set_xlim(0.45, 2.35)
ax2.set_ylim(66, 91)
ax2.tick_params(labelsize=9)
sns.despine(ax=ax2)

fig.tight_layout()
os.makedirs("results/media", exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"results/media/latency_superiority.{ext}",
                bbox_inches="tight", facecolor="white")
print("saved latency_superiority.png/.pdf/.svg (polished, no overlap)")
