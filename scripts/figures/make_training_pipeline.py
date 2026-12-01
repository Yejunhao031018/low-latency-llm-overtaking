#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training pipeline diagram (5 stages)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    fm.fontManager.addfont(p)
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1F4E79"; GOLD = "#BF9000"; GRAY = "#5A6470"; LIGHT = "#EAF1F8"

stages = [
    ("① 数据采集", "规则专家跑 CARLA 闭环\n记录决策时刻的状态"),
    ("② 反事实标注", "快照两车 → 候选动作\n短时 rollout → 代价最小为标签"),
    ("③ 数据集构建", "chat 格式\n1238 train / 212 val / 179 test"),
    ("④ LoRA 微调", "Qwen2.5-1.5B · bf16\nLoRA(r=16) · 8GB GPU"),
    ("⑤ short 输出", "删 reason 字段\n只输出决策 JSON"),
]

fig, ax = plt.subplots(figsize=(12.5, 3.0), dpi=200)
ax.set_xlim(0, 12.5); ax.set_ylim(0, 3.0)
ax.axis("off")

n = len(stages)
w = 2.05
gap = (12.5 - 0.3*2 - n*w) / (n - 1)
x = 0.3
for i, (title, desc) in enumerate(stages):
    fc = LIGHT if i < 4 else "#FDF6E3"
    tc = NAVY if i < 4 else "#7F6000"
    ax.add_patch(FancyBboxPatch((x, 0.55), w, 1.7,
                 boxstyle="round,pad=0.02,rounding_size=0.08",
                 linewidth=1.5, edgecolor=NAVY, facecolor=fc))
    ax.text(x + w/2, 1.95, title, ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=tc)
    for j, ln in enumerate(desc.split("\n")):
        ax.text(x + w/2, 1.38 - j*0.34, ln, ha="center", va="center",
                fontsize=9.5, color=GRAY)
    if i < n - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.03, 1.4), (x + w + gap - 0.03, 1.4),
                     arrowstyle="-|>", mutation_scale=16, linewidth=1.8, color=GOLD))
    x += w + gap

fig.tight_layout()
fig.savefig("results/media/training_pipeline.png", bbox_inches="tight", facecolor="white")
print("saved training_pipeline.png")
