#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Orthogonal (Manhattan-routed) architecture diagram for defense slides.

Layout principle
----------------
* Top lane   : LLM tactical layer   -- low frequency (~1 Hz)
* Bottom lane: control layer         -- high frequency (20 Hz)
* Observation on the far left, environment in the middle-right, KPI at the end.

Routing rules (no connector crosses a box, no label sits on a box)
-------------------------------------------------------------------
* Every connector is a closed orthogonal polyline (never a Bezier curve).
* The observation box has two dedicated exit ports: one to the LLM, one to the
  control layer, so the two feed-forward edges never overlap.
* Feedback loops and labels live in the gutters between boxes: the vertical
  corridor above the observation box, the band between the two lanes, and the
  outer bottom corridor.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Polygon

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
FB_STATE = "#8C6D14"     # state feedback (outer loop)
FB_PREV = "#2E7D5B"      # previous action feed-forward
ARROW = "#3A4A63"

IN_W, IN_H = 12.8, 6.35
fig, ax = plt.subplots(figsize=(IN_W, IN_H), dpi=200)
ax.set_xlim(0, IN_W)
ax.set_ylim(0, IN_H)
ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)

# ---------------- geometry ----------------
H = 1.66                  # box height
LLM_Y = 3.16              # LLM box bottom
CTL_Y = 0.86              # control box bottom
OBS_W, OBS_H = 2.16, 1.84
OBS_X = 1.06
LLM_X, LLM_W = 3.34, 3.56
CTL_X, CTL_W = 3.34, 3.56
ENV_X, ENV_W = 7.50, 2.04
KPI_X, KPI_W = 10.30, 2.00

OBS_CY = (LLM_Y + H + CTL_Y) / 2.0
OBS_Y = OBS_CY - OBS_H / 2.0
OBS_YD, OBS_YU = OBS_Y, OBS_Y + OBS_H
ENV_Y = OBS_Y
ENV_CY = OBS_CY

OBS_R = OBS_X + OBS_W
LLM_L, LLM_R = LLM_X, LLM_X + LLM_W
LLM_T, LLM_B = LLM_Y + H, LLM_Y
CTL_L, CTL_R = CTL_X, CTL_X + CTL_W
CTL_T, CTL_B = CTL_Y + H, CTL_Y
ENV_L, ENV_R = ENV_X, ENV_X + ENV_W
ENV_T, ENV_B = ENV_Y + H, ENV_Y
KPI_L = KPI_X

# routing corridors
CH_BOT = 0.44             # outer corridor below the control lane
X_LEFT = 0.44             # left outer corridor (prev-action feedback)
GAP_A = 2.96              # vertical gutter between obs and the lanes
GAP_BC = 3.12             # gutter used by the obs -> control branch
PORT_OBS_UP = OBS_YU - 0.34        # obs -> LLM port
PORT_OBS_DN = OBS_YD + 0.34        # obs -> control port
PORT_LLM_IN = LLM_B + 0.40         # LLM -> obs port
Y_BELOW_LLM = LLM_Y - 0.30         # corridor under the LLM box (prev action)
Y_FB_IN = OBS_YU - 0.62            # entry port on the observation box top

# ---------------- lane bands ----------------
ax.add_patch(FancyBboxPatch((0.12, LLM_Y - 0.12), 12.56, H + 0.36,
             boxstyle="round,pad=0,rounding_size=0.10",
             linewidth=0, facecolor=LANE_LLM, zorder=0))
ax.add_patch(FancyBboxPatch((0.12, CTL_Y - 0.12), 12.56, H + 0.34,
             boxstyle="round,pad=0,rounding_size=0.10",
             linewidth=0, facecolor=LANE_CTRL, zorder=0))

ax.text(0.30, LLM_Y + H + 0.24, "决策层  低频 · ~1 Hz", fontsize=9.6,
        fontweight="bold", color=NAVY, va="center", ha="left", zorder=6)
ax.text(0.30, CTL_Y - 0.06, "执行层  高频 · 20 Hz", fontsize=9.6,
        fontweight="bold", color="#7F6000", va="center", ha="left", zorder=6)
ax.text(0.30, IN_H - 0.26, "系统架构：低频决策 + 高频执行", fontsize=14.5,
        fontweight="bold", color=NAVY, va="center", ha="left", zorder=6)


def box(x, y, w, h, title, lines, fc="#FFFFFF", tc=NAVY, ec=NAVY, lw=1.5,
        sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0,rounding_size=0.08",
                 linewidth=lw, edgecolor=ec, facecolor=fc, zorder=3))
    n = len(lines) + (1 if sub else 0)
    pitch = min(0.32, (h - 0.80) / max(n, 1))
    top = y + h - 0.30
    ax.text(x + w / 2, top, title, ha="center", va="center",
            fontsize=12.4, fontweight="bold", color=tc, zorder=4)
    yy = top - 0.40
    if sub:
        ax.text(x + w / 2, yy, sub, ha="center", va="center",
                fontsize=9.2, color=GOLD, fontweight="bold", zorder=4)
        yy -= pitch + 0.06
    for ln in lines:
        ax.text(x + w / 2, yy, ln, ha="center", va="center",
                fontsize=9.5, color="#2C3E5B", zorder=4)
        yy -= pitch


# ---------------- boxes ----------------
box(OBS_X, OBS_Y, OBS_W, OBS_H, "观测输入", [
    "本车：速度 · 横向偏移",
    "前车：间距 · 相对速度",
    "道路：曲率 · 距弯心距离",
], fc="#F4F7FB", sub="每 0.5 s 采样")

box(LLM_X, LLM_Y, LLM_W, H, "LLM 战术层（决策）", [
    "Qwen2.5-1.5B + LoRA · 单次 0.59 s",
    "输出 overtake / hold",
    "内偏量 + 速度因子",
], sub="~1 Hz 低频")

box(CTL_X, CTL_Y, CTL_W, H, "控制层（执行）", [
    "轨迹跟踪 · 2.5 m 净空门控",
    "几何 shield",
    "门控不满足 → 强制 hold",
], sub="20 Hz 高频")

box(ENV_X, ENV_Y, ENV_W, H, "车辆 / 仿真环境", [
    "CARLA Town04",
    "本车 + 前车",
    "真实物理执行",
], fc="#F4F7FB", sub="闭环回放")

box(KPI_X, ENV_Y, KPI_W, H, "结果评估", [
    "通过 / 碰撞",
    "最小净空",
    "发起时机",
], sub="每 episode 记录")


# ---------------- orthogonal connector helpers ----------------
def route(points, color=ARROW, lw=1.9, ls="-", z=2, head=0.15):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z,
            solid_capstyle="butt", solid_joinstyle="miter")
    (x0, y0), (x1, y1) = points[-2], points[-1]
    if abs(x1 - x0) > 1e-6:                       # horizontal head
        s = 1 if x1 > x0 else -1
        tri = [(x1, y1), (x1 - s * head, y1 + head * 0.60),
               (x1 - s * head, y1 - head * 0.60)]
    else:                                          # vertical head
        s = 1 if y1 > y0 else -1
        tri = [(x1, y1), (x1 + head * 0.60, y1 - s * head),
               (x1 - head * 0.60, y1 - s * head)]
    ax.add_patch(Polygon(tri, closed=True, facecolor=color, edgecolor=color,
                         zorder=z + 1))


def label(x, y, text, color=GRAY, ha="center", va="center", size=9.0,
          weight="normal"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color,
            fontweight=weight, zorder=8,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white",
                      edgecolor="none", alpha=0.95))


# A. observation -> LLM   (upper port, then up the gutter into the LLM's
#                          bottom edge; the port sits left of the kink, so the
#                          arrow never passes through the box)
X_UP = LLM_L + 1.20
route([(OBS_R, PORT_OBS_UP + 0.30), (X_UP, PORT_OBS_UP + 0.30),
       (X_UP, LLM_B)])
label(GAP_A + 0.02, PORT_OBS_UP + 0.30 + 0.22, "观测向量", size=8.6)

# B. observation -> control   (lower port, down the gutter, into the left edge)
route([(OBS_R, PORT_OBS_DN), (GAP_BC, PORT_OBS_DN),
       (GAP_BC, CTL_Y + 0.55), (CTL_L, CTL_Y + 0.55)])

# C. LLM -> control   (straight down inside the overlapping columns)
XMID = LLM_X + LLM_W / 2
route([(XMID, LLM_B), (XMID, CTL_T)])
label(XMID + 0.20, (LLM_B + CTL_T) / 2 - 0.10, "意图下发", ha="left", size=8.6)

# D. control -> env   (right out of the control box, up, into env's left edge)
route([(CTL_R, CTL_Y + 0.58), (7.10, CTL_Y + 0.58),
       (7.10, ENV_Y + 0.58), (ENV_L, ENV_Y + 0.58)])
label(7.10, LLM_Y - 0.22, "控制指令 20 Hz", size=8.8)

# E. LLM -> env   (out of the right edge, down the corridor left of the env box)
XD = ENV_L - 0.22
route([(LLM_R, LLM_T - 0.34), (XD, LLM_T - 0.34),
       (XD, ENV_Y + 1.10), (ENV_L, ENV_Y + 1.10)])
label((LLM_R + XD) / 2 + 0.02, LLM_T - 0.13, "目标轨迹", size=8.8)

# F. env -> KPI
route([(ENV_R, ENV_CY), (KPI_L, ENV_CY)])

# G. env -> observation   (state feedback: outer bottom corridor)
Y_FB = CH_BOT
XF = ENV_L + 0.52
route([(XF, ENV_B), (XF, Y_FB), (OBS_X + 0.80, Y_FB),
       (OBS_X + 0.80, OBS_YD)], color=FB_STATE, lw=1.7, ls=(0, (6, 3)))
label((OBS_R + XF) / 2.0 + 0.10, Y_FB, "状态反馈：本车 / 前车 / 道路（20 Hz 重采样）",
      color=FB_STATE, size=8.8)

# H. LLM -> observation   (previous action: up the gap, then left along the
#                          band above the observation box, down into its top)
X_PREV = LLM_L + 0.30
route([(X_PREV, LLM_B), (X_PREV, Y_BELOW_LLM),
       (OBS_X + 0.62, Y_BELOW_LLM), (OBS_X + 0.62, OBS_YU)],
      color=FB_PREV, lw=1.6, ls=(0, (2, 2.2)))
ax.text(X_PREV + 0.14, Y_BELOW_LLM - 0.13, "上一拍动作", fontsize=8.4, color=FB_PREV,
        ha="left", va="center", zorder=8,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white",
                  edgecolor="none", alpha=0.95))

# ---------------- legend ----------------
LX, LY = 3.34, 0.12
ax.plot([LX, LX + 0.42], [LY, LY], color=ARROW, lw=1.9)
ax.text(LX + 0.52, LY, "前向数据流", fontsize=9, color=GRAY, va="center")
ax.plot([LX + 2.20, LX + 2.62], [LY, LY], color=FB_STATE, lw=1.7, ls=(0, (6, 3)))
ax.text(LX + 2.72, LY, "状态反馈（20 Hz 重采样）", fontsize=9, color=GRAY,
        va="center")
ax.plot([LX + 5.40, LX + 5.82], [LY, LY], color=FB_PREV, lw=1.6, ls=(0, (2, 2.2)))
ax.text(LX + 5.92, LY, "上一拍动作（会话记忆）", fontsize=9, color=GRAY,
        va="center")

fig.savefig("results/media/architecture_v3.png", dpi=200,
            bbox_inches="tight", pad_inches=0.06, facecolor="white")
print("saved results/media/architecture_v3.png")
