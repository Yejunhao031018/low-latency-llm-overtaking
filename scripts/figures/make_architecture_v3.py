#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Orthogonal (Manhattan-routed) architecture diagram for defense slides.

Layout principle
----------------
* Row 1 (top lane)    : LLM tactical layer   -- low frequency
* Row 2 (bottom lane) : control layer        -- high frequency
* Observation on the far left, environment on the right, KPI at the end.
* Every connector is axis-aligned; feedback loops are routed through
  dedicated corridors that never cross a box or a lane label.
"""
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

NAVY = "#1F3864"
GOLD = "#BF9000"
GRAY = "#5A6470"
LANE_LLM = "#EAF1F8"
LANE_CTRL = "#FBF5E6"
FB_STATE = "#B08A20"
FB_PREV = "#2E7D5B"

fig, ax = plt.subplots(figsize=(12.8, 5.3), dpi=200)
ax.set_xlim(0, 12.8)
ax.set_ylim(0, 5.3)
ax.axis("off")

H = 1.06              # box height
LLM_Y = 3.18          # LLM lane
CTL_Y = 1.10          # control lane
OBS_Y = 2.10
ENV_Y = 2.10

# ---------------- geometry ----------------
OBS_X, OBS_W = 0.34, 2.30
LLM_X, LLM_W = 3.30, 3.10
CTL_X, CTL_W = 3.30, 3.10
ENV_X, ENV_W = 7.86, 2.10
KPI_X, KPI_W = 10.52, 1.86

OBS_R = OBS_X + OBS_W          # 2.64
LLM_L, LLM_R = LLM_X, LLM_X + LLM_W
ENV_L = ENV_X
ENV_R = ENV_X + ENV_W

# ---------------- lane bands ----------------
ax.add_patch(FancyBboxPatch((0.18, LLM_Y - 0.26), 12.44, H + 0.52,
             boxstyle="round,pad=0,rounding_size=0.10",
             linewidth=0, facecolor=LANE_LLM, zorder=0))
ax.add_patch(FancyBboxPatch((0.18, CTL_Y - 0.26), 12.44, H + 0.52,
             boxstyle="round,pad=0,rounding_size=0.10",
             linewidth=0, facecolor=LANE_CTRL, zorder=0))

ax.text(0.30, LLM_Y + H + 0.05, "决策层　低频 · ~1 Hz", fontsize=10.5,
        fontweight="bold", color=NAVY, va="center", ha="left", zorder=6,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LANE_LLM, edgecolor="none"))
ax.text(0.30, CTL_Y - 0.11, "执行层　高频 · 20 Hz", fontsize=10.5,
        fontweight="bold", color="#7F6000", va="center", ha="left", zorder=6,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LANE_CTRL, edgecolor="none"))

ax.text(0.18, 5.02, "系统架构：两层时间尺度 + 确定性安全兜底", fontsize=15,
        fontweight="bold", color=NAVY, va="center", ha="left")


def box(x, y, w, h, title, lines, fc="#FFFFFF", tc=NAVY, ec=NAVY, lw=1.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0,rounding_size=0.09",
                 linewidth=lw, edgecolor=ec, facecolor=fc, zorder=3))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=tc, zorder=4)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.60 - i * 0.29, ln, ha="center", va="center",
                fontsize=9.0, color=GRAY, zorder=4)


def corner(pts, color, ls="-", lw=1.7, head=True):
    for i in range(len(pts) - 1):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                color=color, linewidth=lw, linestyle=ls, zorder=2,
                solid_capstyle="butt", dash_capstyle="butt")
    if head:
        (px, py), (qx, qy) = pts[-2], pts[-1]
        ax.add_patch(FancyArrowPatch((px, py), (qx, qy), arrowstyle="-|>",
                     mutation_scale=14, linewidth=lw, color=color, zorder=5,
                     shrinkA=0, shrinkB=0))


def tag(x, y, text, color=GRAY, bg="white", rotation=0, size=8.5):
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color,
            style="italic", rotation=rotation, zorder=7,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=bg,
                      edgecolor="none", alpha=0.96))


# ---------------- boxes ----------------
box(OBS_X, OBS_Y, OBS_W, 1.66, "观测输入",
    ["本车状态：速度 · 横向位置", "前车状态：距离 · 相对速度", "道路几何：曲率 · 弯心"],
    fc="#F4F6F8", tc="#333333", ec="#8A8F98")

box(LLM_X, LLM_Y, LLM_W, H, "LLM 战术层",
    ["Qwen2.5-1.5B · LoRA · 0.59 s", "输出 overtake / hold + 偏移 + 速度因子"],
    fc="#FFFFFF", tc=NAVY)

box(CTL_X, CTL_Y, CTL_W, H, "控制层",
    ["轨迹跟踪 · 2.5 m 净空门控", "几何安全 shield（硬约束）"],
    fc="#FFFFFF", tc="#7F6000", ec=GOLD)

box(ENV_X, ENV_Y, ENV_W, 1.66, "车辆 / 环境",
    ["CARLA 闭环仿真", "环道 + 前车"],
    fc="#F4F6F8", tc="#333333", ec="#8A8F98")

box(KPI_X, ENV_Y, KPI_W, 1.66, "超车结果",
    ["通过 / 碰撞", "净空保持", "攻击时机"],
    fc="#FFFFFF", tc=NAVY)

# ---------------- row-1 forward path ----------------
# 观测 -> LLM : right, then up into the LLM left edge
obs_mid = OBS_Y + 0.98
llm_in_y = LLM_Y + 0.53
corner([(OBS_R, obs_mid), (2.98, obs_mid), (2.98, llm_in_y), (LLM_X, llm_in_y)],
       GRAY)
tag(2.98, obs_mid + 0.34, "观测向量", GRAY, "white")

# LLM -> 环境 : straight right along the row centre, then down a side corridor
llm_out_y = LLM_Y + 0.53
env_top_y = ENV_Y + 1.32
corner([(LLM_R, llm_out_y), (7.10, llm_out_y), (7.10, env_top_y), (ENV_L, env_top_y)],
       GRAY)

# ---------------- vertical: LLM -> control ----------------
column_x = LLM_X + LLM_W / 2
corner([(column_x, LLM_Y), (column_x, CTL_Y + H)], GRAY)
tag(column_x + 0.62, (LLM_Y + CTL_Y + H) / 2, "决策下发")

# ---------------- control -> environment ----------------
ctl_out_y = CTL_Y + 0.53
corner([(LLM_R, ctl_out_y), (6.62, ctl_out_y), (6.62, ENV_Y + 0.40), (ENV_L, ENV_Y + 0.40)],
       GOLD)
tag(6.62, ctl_out_y + 0.26, "控制指令 20 Hz", "#7F6000", LANE_CTRL)

# ---------------- env -> KPI ----------------
corner([(ENV_R, ENV_Y + 0.83), (KPI_X, ENV_Y + 0.83)], GRAY)

# ---------------- feedback: 状态反馈 (env -> observation) ----------------
# routed in a corridor below the control lane, far from lane labels
corr_y = 0.62
ax.plot([ENV_R - 0.70, ENV_R - 0.70], [ENV_Y, corr_y], color=FB_STATE, lw=1.4,
        ls="--", zorder=2)
ax.plot([ENV_R - 0.70, 1.49], [corr_y, corr_y], color=FB_STATE, lw=1.4, ls="--", zorder=2)
ax.plot([1.49, 1.49], [corr_y, OBS_Y], color=FB_STATE, lw=1.4, ls="--", zorder=2)
ax.add_patch(FancyArrowPatch((1.49, corr_y), (1.49, OBS_Y), arrowstyle="-|>",
             mutation_scale=13, linewidth=1.4, color=FB_STATE, zorder=5,
             shrinkA=0, shrinkB=0))
tag(5.30, corr_y, "状态反馈：ego / 前车 / 道路（20 Hz 重采样）", FB_STATE, LANE_CTRL)

# ---------------- feedback: prev_action (control -> LLM) ----------------
# corridor immediately left of the LLM/control column, outside both boxes
prev_x = 3.06
ctl_in_y = CTL_Y + H - 0.28
ax.plot([CTL_X, prev_x], [ctl_in_y, ctl_in_y], color=FB_PREV, lw=1.4, ls=":", zorder=6)
ax.plot([prev_x, prev_x], [ctl_in_y, llm_in_y], color=FB_PREV, lw=1.4, ls=":", zorder=6)
ax.add_patch(FancyArrowPatch((prev_x, llm_in_y), (LLM_X, llm_in_y), arrowstyle="-|>",
             mutation_scale=13, linewidth=1.4, color=FB_PREV, zorder=6,
             shrinkA=0, shrinkB=0))
tag(prev_x - 0.30, (ctl_in_y + llm_in_y) / 2, "prev_action", FB_PREV, "white",
    rotation=90, size=8.2)

# ---------------- dimension note ----------------
ax.text(0.18, 0.16,
        "读法：从左到右 = 数据流方向；上下两条泳道 = 决策频率。"
        "LLM 的延迟只影响「何时下发意图」，不影响「如何保持安全」。",
        fontsize=8.8, color=GRAY, ha="left", va="center")

fig.tight_layout()
fig.savefig("results/media/architecture_v3.png", bbox_inches="tight",
            facecolor="white", pad_inches=0.12)
print("saved architecture_v3.png")
