#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PPT-style technical-route architecture figure.

Three-part flow (Challenge -> Method -> Result), with the parallel two-lane
architecture in the middle and a real CARLA bird's-eye snapshot integrated.
Bold, competition-style, text integrated with graphics.
"""
import glob
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

for p in ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
    fm.fontManager.addfont(p)
plt.rcParams["font.family"] = "Liberation Sans"

fig, ax = plt.subplots(figsize=(11.0, 7.4), dpi=170)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

BLUE = "#0072B2"; TEAL = "#009E73"; RED = "#D55E00"; GRAY = "#64748b"
DARK = "#1f2937"; LIGHT = "#6b7280"

def rbox(x, y, w, h, fc, ec, lw=1.3, r=2.4, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2, alpha=alpha)
    ax.add_patch(p); return p

def badge(x, y, s, fc, tc="white", size=11):
    c = Circle((x, y), 2.4, facecolor=fc, edgecolor="white", linewidth=1.0, zorder=5)
    ax.add_patch(c)
    ax.text(x, y, s, fontsize=size, color=tc, ha="center", va="center", zorder=6, fontweight="bold")

def txt(x, y, s, color=DARK, size=9.5, bold=False, ha="center", va="center", z=4, rotation=0, style="normal"):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=z,
            fontweight="bold" if bold else "normal", rotation=rotation, style=style)

def arr(x1, y1, x2, y2, color=GRAY, lw=2.0, style="-|>", ms=15):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms,
                        linewidth=lw, color=color, zorder=1)
    ax.add_patch(a); return a

# ============ title ============
txt(50, 96.5, "Low-Latency Edge LLM for High-Speed Overtaking  —  Technical Route",
    color="#111827", size=14, bold=True)

# ============ ① Challenge ============
badge(4, 84, "1", RED)
rbox(10, 78, 80, 11, "#fef2f2", RED, lw=1.3)
txt(50, 85.6, "Challenge", RED, size=11.5, bold=True)
txt(50, 81.4, "High-speed overtaking: at 108 km/h, a cloud LLM's multi-second decision arrives 100 m late — the scene it describes no longer exists.",
    DARK, size=8.6)

# ============ ② Method (parallel lanes) ============
badge(4, 58, "2", BLUE)
rbox(10, 40, 80, 28, "#f0f7fb", "#bcd8e8", lw=1.2)
txt(50, 65.5, "Method — two-timescale parallel architecture", BLUE, size=11.5, bold=True)

# state fan-out
txt(50, 62.5, "state (parallel to both lanes)", GRAY, size=8.2)
arr(50, 61.2, 28, 55.5, color=GRAY)
arr(50, 61.2, 72, 55.5, color=GRAY)

# LLM lane
rbox(12, 47, 34, 9, "#eff6ff", BLUE, lw=1.4)
txt(29, 53.4, "Tactical Layer · LLM", BLUE, size=9.6, bold=True)
txt(29, 49.6, "1 Hz · 0.59 s", GRAY, size=8.0)

# control lane
rbox(54, 47, 34, 9, "#ecfdf5", TEAL, lw=1.4)
txt(71, 53.4, "Control Layer", TEAL, size=9.6, bold=True)
txt(71, 49.6, "pure-pursuit + shield · 20 Hz", GRAY, size=8.0)

# intent
arr(46, 51.5, 54, 51.5, color=BLUE)
txt(50, 53.8, "intent (held)", BLUE, size=7.6, bold=True)

# actuation
arr(71, 47, 71, 43.2, color=TEAL)
txt(73, 45.0, "steering · throttle · brake", TEAL, size=7.8, bold=True)

# car snapshot (integrated)
try:
    snap = sorted(glob.glob("frames_race/bird_*.png"))[40]
    oi = OffsetImage(plt.imread(snap), zoom=0.115)
    ab = AnnotationBbox(oi, (16, 58.3), frameon=True,
                        bboxprops=dict(edgecolor="#9ca3af", linewidth=1.0))
    ax.add_artist(ab)
    txt(24.5, 58.3, "ego (blue)\novertakes\nlead (red)", size=7.0, color=DARK, ha="left")
except Exception:
    pass

# feedback
arr(90, 51.5, 90, 62.5, color=RED, lw=1.6)
arr(90, 62.5, 86, 62.5, color=RED, lw=1.6)
txt(88, 57, "state\nfeedback", size=6.8, color=RED, rotation=90, bold=True)

# ============ ③ Result ============
badge(4, 32, "3", TEAL)
rbox(10, 8, 80, 18, "#f0fdf4", "#a7d8c0", lw=1.3)
txt(50, 22.5, "Result", TEAL, size=11.5, bold=True)

# metric chips
chips = [("0.59 s", "decision latency"), ("96%", "pass rate (100 runs)"),
         ("0", "collision (8/10 scenarios)"), ("10", "scenarios, zero-shot")]
xw = 80 / len(chips)
for i, (v, k) in enumerate(chips):
    cx = 10 + xw*(i + 0.5)
    rbox(cx - xw/2 + 1.2, 9.5, xw - 2.4, 11, "white", "#d1e7dd", lw=1.0, r=2.0)
    txt(cx, 17.2, v, TEAL, size=11, bold=True)
    txt(cx, 12.6, k, LIGHT, size=6.6)

# arrows between sections
arr(50, 78, 50, 68.5, color=GRAY, lw=2.2)
arr(50, 40, 50, 26.5, color=GRAY, lw=2.2)

fig.tight_layout(pad=0.4)
os.makedirs("results/media", exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"results/media/architecture.{ext}", bbox_inches="tight", facecolor="white")
print("saved architecture.png/.pdf/.svg (PPT technical route)")
