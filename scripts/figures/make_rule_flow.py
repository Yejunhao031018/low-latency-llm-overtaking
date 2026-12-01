#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Flowchart of the hand-coded rule baseline (StubBackend.decide).

Mirrors llm_decision.py:80-126 exactly:

    every decision (1 Hz)
      if attacking:                     # sticky until the manoeuvre ends
          if ahead > 10 or d_apex > 150 or d_apex < -300 -> hold, attacking = False
          else                                          -> overtake 3.5 / 1.05
      else:
          d_apex < -220              -> hold  (too far from the corner)
          gap > 60                   -> hold  (catch up first)
          gap < 6                    -> hold  (too close, avoid contact)
          |kappa| > 1/120            -> hold  (still inside a sharp bend)
          otherwise                  -> overtake 3.5 / 1.05, attacking = True

Layout: one vertical spine (start -> decisions -> conditions -> action); every
"是" branch leaves to the RIGHT into a single rail that feeds the HOLD box.
All connectors are orthogonal and only run in the gutters between rows.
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
GRAY = "#5A6470"
RED = "#C0392B"
GREEN = "#1E7D32"
ARROW = "#3A4A63"
DEC_FC = "#EEF3F9"
ACT_FC = "#FBF5E6"

IN_W, IN_H = 13.2, 7.55
fig, ax = plt.subplots(figsize=(IN_W, IN_H), dpi=200)
ax.set_xlim(0, IN_W)
ax.set_ylim(0, IN_H)
ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)

# ---------------- columns ----------------
SPINE = 2.86
CW = 3.90
RAIL = 6.26                 # shared "是" rail (right of the spine column)
COND_CX = 9.26
COND_W = 4.30
HOLD_CX = 11.86
HOLD_W = 2.66
HOLD_Y = 4.34          # above the condition rows, clear of the rail

ax.text(0.24, 7.22, "规则基线：手写阈值 + 滞回状态机", fontsize=15.0,
        fontweight="bold", color=NAVY, va="center", ha="left")



def box(cx, cy, w, h, text, fc="#FFFFFF", ec=NAVY, tc=NAVY, size=10.4,
        bold=True, lw=1.4, ha="center", pad=0.34):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                 boxstyle="round,pad=0,rounding_size=0.08",
                 linewidth=lw, edgecolor=ec, facecolor=fc, zorder=3))
    x = cx if ha == "center" else cx - w / 2 + pad
    ax.text(x, cy, text, ha=ha, va="center", fontsize=size,
            fontweight="bold" if bold else "normal", color=tc, zorder=4,
            linespacing=1.40)


def diamond(cx, cy, w, h, text, size=10.0, inset=0.42):
    """Diamond with text kept inside its inscribed square (no edge overlap)."""
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy),
                          (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, facecolor=DEC_FC, edgecolor=NAVY,
                         linewidth=1.4, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=size,
            fontweight="bold", color=NAVY, zorder=4, linespacing=1.35,
            bbox=dict(boxstyle="square,pad=0.30", facecolor=DEC_FC,
                      edgecolor="none"))


def arrow(points, color=ARROW, lw=1.7, head=0.14, z=2):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs, ys, color=color, lw=lw, zorder=z,
            solid_capstyle="butt", solid_joinstyle="miter")
    (x0, y0), (x1, y1) = points[-2], points[-1]
    if abs(x1 - x0) > 1e-6:                       # horizontal head
        s = 1 if x1 > x0 else -1
        tri = [(x1, y1), (x1 - s * head, y1 + head * 0.60),
               (x1 - s * head, y1 - head * 0.60)]
    else:                                         # vertical head
        s = 1 if y1 > y0 else -1
        tri = [(x1, y1), (x1 + head * 0.60, y1 - s * head),
               (x1 - head * 0.60, y1 - s * head)]
    ax.add_patch(Polygon(tri, closed=True, facecolor=color, edgecolor=color,
                         zorder=z + 1))


def tag(x, y, text, color=GRAY, size=8.8, ha="center", weight="bold"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color,
            fontweight=weight, zorder=8,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                      edgecolor="none", alpha=0.97))


# ---------------- row grid (top -> bottom) ----------------
Y_START = 6.36
Y_D1 = 5.56
Y_G1 = 5.02          # gutter between the two decisions
Y_D2 = 4.38
Y_C0 = 3.58          # first condition
DYC = 0.56           # condition pitch
Y_ACT = 1.62
Y_HOLD = HOLD_Y
DH = 0.80
CH = 0.44

# ---- start ----
box(SPINE, Y_START, 3.90, 0.46, "每 0.5 s 收到一次观测", fc="#F4F7FB", size=10.2)
arrow([(SPINE, Y_START - 0.23), (SPINE, Y_D1 + DH / 2)])

# ---- ① attacking? ----
diamond(SPINE, Y_D1, CW + 0.56, DH, "①  当前处于攻击状态？")
arrow([(SPINE + (CW + 0.56) / 2, Y_D1), (RAIL, Y_D1), (RAIL, Y_HOLD),
       (HOLD_CX - HOLD_W / 2, Y_HOLD)])
tag(SPINE + (CW + 0.56) / 2 + 0.28, Y_D1 + 0.15, "是", color=RED, ha="left")

# ① no -> ②
arrow([(SPINE, Y_D1 - DH / 2), (SPINE, Y_D2 + DH / 2)])
tag(SPINE, Y_G1, "否 · 尚未攻击")

# ---- ② finished? ----
diamond(SPINE, Y_D2, CW + 0.56, DH, "②  超车已结束？\n（已超前 10 m 或 离开弯道）",
        size=9.4)

# ② yes -> straight up the rail into the HOLD box's bottom edge
arrow([(SPINE + (CW + 0.56) / 2, Y_D2), (RAIL, Y_D2), (RAIL, Y_HOLD),
       (HOLD_CX - HOLD_W / 2, Y_HOLD)])
tag(SPINE + (CW + 0.56) / 2 + 0.28, Y_D2 + 0.15, "是", color=RED, ha="left")

# ---- ② no -> first condition (down the spine, then right) ----
arrow([(SPINE, Y_D2 - DH / 2), (SPINE, Y_C0), (COND_CX - COND_W / 2, Y_C0)])
tag(SPINE + 0.30, Y_C0 + 0.30, "否 · 依次判断四条不出手条件", color=GRAY,
    ha="left", size=8.4)

# ---- four hold conditions ----
COND = [
    "③  距弯心 < −220 m ？",
    "④  间距 > 60 m ？",
    "⑤  间距 < 6 m ？",
    "⑥  |曲率| > 1/120 ？",
]
for i, t in enumerate(COND):
    y = Y_C0 - i * DYC
    box(COND_CX, y, COND_W, CH, t, ec=NAVY, tc="#2C3E5B", size=9.8,
        bold=False, lw=1.2)
    # "是" -> rail
    arrow([(COND_CX + COND_W / 2, y), (RAIL, y)])
    tag((COND_CX + COND_W / 2 + RAIL) / 2, y + 0.16, "是", color=RED)
    if i < len(COND) - 1:
        arrow([(COND_CX, y - CH / 2), (COND_CX, y - DYC + CH / 2)])
    else:
        # last "否" -> down, then left *right of* the rail, into the action box
        # (the rail ends above this corridor, so the two never cross)
        X_DOWN = RAIL + 0.34
        arrow([(COND_CX, y - CH / 2), (COND_CX, y - CH / 2 - 0.30),
               (X_DOWN, y - CH / 2 - 0.30), (X_DOWN, Y_ACT),
               (SPINE + 4.10 / 2, Y_ACT)])
        tag(COND_CX + 0.34, y - CH / 2 - 0.20, "否 · 四条都放行",
            ha="left")

# single rail: joins the four condition rows, then feeds HOLD
Y_RAIL_LO = Y_C0 - 2 * DYC        # rail collects ③④⑤ only
ax.plot([RAIL, RAIL], [Y_RAIL_LO, Y_HOLD], color=ARROW, lw=1.7, zorder=2)

# ---- HOLD ----
box(HOLD_CX, Y_HOLD, HOLD_W, 1.10, "保持跟车　hold\n内偏 0 m · 速度 ×1.0",
    fc="#F7F8FA", ec=GRAY, tc="#4A5563", size=9.2)
ax.text(HOLD_CX, Y_HOLD + 0.74, "任一条件成立 → hold", ha="center", va="center",
        fontsize=8.6, color=RED, fontweight="bold", zorder=7,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white",
                  edgecolor="none", alpha=0.97))

# ---- ACTION ----
box(SPINE, Y_ACT, 4.10, 0.84,
    "发起超车\n内偏 +3.5 m · 速度 ×1.05\n置 attacking = True",
    fc=ACT_FC, size=10.0)

# ---------------- notes (bottom band, right of the action box) ----------------
ax.text(7.10, 0.98, "为什么它几乎不出手", ha="left", va="center",
        fontsize=9.8, fontweight="bold", color=RED, zorder=7)
ax.text(7.10, 0.78,
        "四条都是绝对阈值，与弯道半径、前车行为无关；换一个场景阈值就失配：\n"
        "弯内又窄又慢时它判「曲率太大」而持续跟车，等真正放行时超车窗口往往\n"
        "已经过去；放行之后也不再预判，只会在 ① 锁存后一路冲到底。",
        ha="left", va="top", fontsize=8.6, color="#5A6470", zorder=7,
        linespacing=1.58)

ax.text(0.30, 0.28,
        "滞回保证不抖动：攻击一经发起就锁存，直到「已超前 10 m」才解除；\n"
        "解除后若间距仍 < 6 m，会被 ⑤ 拦住，不会来回切。\n"
        "对照 LLM：同样输入下，它把「何时出手」学成随弯道与\n"
        "前车行为自适应的判断。",
        ha="left", va="bottom", fontsize=8.6, color=GREEN, zorder=7,
        linespacing=1.55,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F1F8F3",
                  edgecolor=GREEN, linewidth=1.0))

fig.savefig("results/media/fig_rule_flow.png", dpi=200,
            bbox_inches="tight", pad_inches=0.08, facecolor="white")
print("saved results/media/fig_rule_flow.png")
