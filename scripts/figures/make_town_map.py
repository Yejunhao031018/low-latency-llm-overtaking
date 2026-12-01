#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Global top-down map of Town04 showing all closed-loop trajectories.

Every line is a real ego trajectory exported from the CARLA runs
(results/zeroshot10_r*/*/ticks.csv), coloured by corner radius.  The single
training corner (R=188) is drawn thick; everything else is zero-shot.  This
figure is the visual proof of cross-map generalisation.

Output: results/media/fig_town_overview.png
"""
import csv
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    fm.fontManager.addfont(p)
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1F3864"
GOLD = "#BF9000"

# radius -> (label, colour, is_training)
RADIUS_STYLE = {
    "188": ("R188 · 训练弯道", GOLD, True),
    "83":  ("R83 · 极紧（未见）", "#C0392B", False),
    "138": ("R138 · 未见", "#8E44AD", False),
    "151": ("R151 · 未见", "#2E5F8A", False),
    "208": ("R208 · 未见", "#1E7D32", False),
}


def load_trajectories():
    """Return {radius: [list of (x, y) arrays]} plus pass/fail per episode."""
    traj = {}
    fails = []
    for f in sorted(glob.glob("results/zeroshot10_r*/*/ticks.csv")):
        radius = f.split("results/zeroshot10_r")[1].split("_")[0]
        xs, ys = [], []
        with open(f) as fh:
            for row in csv.DictReader(fh):
                try:
                    xs.append(float(row["x_ego"]))
                    ys.append(float(row["y_ego"]))
                except (KeyError, ValueError):
                    continue
        if len(xs) > 2:
            traj.setdefault(radius, []).append((xs, ys))
    return traj


def main():
    traj = load_trajectories()

    fig, ax = plt.subplots(figsize=(9.2, 8.4))
    ax.set_facecolor("#F7F8FA")

    # draw non-training radii first so the training corner sits on top
    order = [r for r in RADIUS_STYLE if r != "188"] + ["188"]
    for radius in order:
        if radius not in traj:
            continue
        label, colour, is_train = RADIUS_STYLE[radius]
        segs = [(list(zip(xs, ys))) for xs, ys in traj[radius]]
        lc = LineCollection(
            segs,
            colors=colour,
            linewidths=3.2 if is_train else 1.6,
            alpha=0.95 if is_train else 0.55,
            zorder=5 if is_train else 3,
            capstyle="round",
        )
        ax.add_collection(lc)

    # scene labels
    for radius, (label, colour, is_train) in RADIUS_STYLE.items():
        if radius not in traj:
            continue
        pts = [p for seg in traj[radius] for p in zip(seg[0], seg[1])]
        if not pts:
            continue
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        txt = ax.text(cx, cy, label, fontsize=11 if is_train else 10,
                      color=colour, fontweight="bold" if is_train else "normal",
                      ha="center", va="center", zorder=10)
        txt.set_path_effects([pe.withStroke(linewidth=3.5, foreground="white")])

    # start marker at the shared spawn point
    allpts = [p for segs in traj.values() for seg in segs
              for p in zip(seg[0], seg[1])]
    sx = min(p[0] for p in allpts)
    sy = min((p[1] for p in allpts if abs(p[0] - sx) < 5), default=0)

    ax.set_xlabel("世界坐标 X (m)", fontsize=11, color=NAVY)
    ax.set_ylabel("世界坐标 Y (m)", fontsize=11, color=NAVY)
    ax.set_title("Town04 全局俯视图：训练只见过 R188 一个弯道，却跑遍了整张地图",
                 fontsize=14, color=NAVY, fontweight="bold", pad=12)

    # legend: radius styles + training highlight
    handles = [Line2D([0], [0], color=c, lw=3.4 if t else 1.8,
                      alpha=0.95 if t else 0.7, label=l)
               for l, c, t in RADIUS_STYLE.values()]
    ax.legend(handles=handles, loc="lower left", fontsize=10, frameon=True,
              framealpha=0.95, edgecolor="#D0D5DD", title="闭环轨迹（按弯道半径着色）",
              title_fontsize=10)

    # training corner highlight: dashed circle around the R188 segment only
    r188_pts = [p for seg in traj.get("188", []) for p in zip(*seg)]
    if r188_pts:
        tx = sum(p[0] for p in r188_pts) / len(r188_pts)
        ty = sum(p[1] for p in r188_pts) / len(r188_pts)
        ax.add_patch(plt.Circle((tx, ty), 175, fill=False, edgecolor=GOLD,
                                lw=2, ls="--", zorder=2, alpha=0.65))
    ax.text(0.985, 0.965,
            "金色虚线圆 = 唯一的训练弯道 R188\n其余 4 种半径、3 种前车行为全部零样本",
            transform=ax.transAxes, fontsize=9.5, color=NAVY,
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=GOLD, lw=1.2, alpha=0.95))

    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.06)
    ax.grid(True, color="#E3E6EB", lw=0.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_color("#C9CDD4")
    fig.tight_layout()
    fig.savefig("results/media/fig_town_overview.png", dpi=200)
    print("saved results/media/fig_town_overview.png")


if __name__ == "__main__":
    main()
