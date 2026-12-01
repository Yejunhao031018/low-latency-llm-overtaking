#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate two PPT figures: (1) the 96%->0% collapse, (2) fair baseline bars."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# register CJK fonts
for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    fm.fontManager.addfont(p)
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

# Okabe-Ito colorblind palette
BLUE = "#0072B2"; ORANGE = "#E69F00"; GRAY = "#8c8c8c"; GREEN = "#009E73"; RED = "#D55E00"


def collapse_fig():
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=180)
    labels = ["有泄漏\n(lead_policy)", "去泄漏\n(重训)"]
    vals = [96, 0]
    cols = [BLUE, RED]
    bars = ax.bar(labels, vals, color=cols, width=0.5, edgecolor="white", linewidth=1.2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 2.5, f"{v}%",
                ha="center", va="bottom", fontsize=20, fontweight="bold",
                color="#111827")
    ax.set_ylabel("闭环超车通过率 (%)", fontsize=13)
    ax.set_ylim(0, 112)
    ax.set_title("删掉 lead_policy 字段后：96% → 0%", fontsize=15,
                 fontweight="bold", pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig("results/media/collapse.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def baseline_fig():
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=180)
    labels = ["规则\n(hand-coded)", "公平 MLP\n(13 维)", "LLM\n(1.5B-short)"]
    passes = [2, 0, 96]
    colls = [3, 26, 2]
    x = range(len(labels))
    cols = [ORANGE, GRAY, BLUE]
    b1 = ax.bar(x, passes, color=cols, width=0.42, label="通过率 (%)",
                edgecolor="white", linewidth=1.0)
    b2 = ax.bar([i + 0.42 for i in x], colls, color=cols, width=0.42,
                alpha=0.45, label="碰撞 (次)", edgecolor="white", linewidth=1.0)
    for i, (p, c) in enumerate(zip(passes, colls)):
        ax.text(i, p + 2.5, f"{p}%", ha="center", va="bottom",
                fontsize=15, fontweight="bold", color="#111827")
        ax.text(i + 0.42, c + 2.5, f"{c}", ha="center", va="bottom",
                fontsize=12, color="#4b5563")
    ax.set_xticks([i + 0.21 for i in x])
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("通过率 (%) / 碰撞 (次)", fontsize=13)
    ax.set_ylim(0, 112)
    ax.set_title("公平基线对比（同一 10 场景 × 10 seeds，N=100）",
                 fontsize=15, fontweight="bold", pad=10)
    ax.legend(fontsize=11, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig("results/media/baseline.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    collapse_fig()
    baseline_fig()
    print("saved collapse.png / baseline.png")
