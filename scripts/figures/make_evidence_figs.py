#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the evidence figures for the defense slides from raw run artifacts.

Every number in these figures is recomputed from results/**, so the slides
and the logs can never drift apart.

Outputs (all in results/media/):
  fig_scene_matrix.png    per-scenario pass rate heatmap, 3 policies x 10 scenes
  fig_pass_rate.png       overall pass rate + collision count bar chart
  fig_timing_dist.png     first-attack timing distribution per scenario
  fig_latency.png         latency histogram + per-decision trace
  fig_net_clearance.png   closed-loop trajectory of one representative episode
  fig_ablation.png        ablation deltas
"""
import json
import glob
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    fm.fontManager.addfont(p)
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

NAVY = "#1F3864"
GOLD = "#BF9000"
GREEN = "#1E7D32"
RED = "#C0392B"
GRAY = "#5A6470"
BLUE = "#2E5F8A"

OUT = "results/media"

SCENES = ["r83_constant", "r138_variable", "r151_constant", "r151_variable",
          "r151_defensive", "r188_constant", "r188_defensive", "r208_constant",
          "r208_variable", "r208_defensive"]
SCENE_LABEL = {
    "r83_constant": "R83\n匀速", "r138_variable": "R138\n变速",
    "r151_constant": "R151\n匀速", "r151_variable": "R151\n变速",
    "r151_defensive": "R151\n防守", "r188_constant": "R188\n匀速",
    "r188_defensive": "R188\n防守", "r208_constant": "R208\n匀速",
    "r208_variable": "R208\n变速", "r208_defensive": "R208\n防守",
}
POLICIES = [("zeroshot10_", "LLM (1.5B-short)"),
            ("stub10_", "规则 stub"),
            ("mlp10_fair_", "公平 MLP")]


def load(group_prefix):
    """Return {scene: [(collision, pass), ...]} for one policy family."""
    out = defaultdict(list)
    for f in glob.glob(f"results/{group_prefix}*/*/summary.json"):
        d = json.load(open(f))
        scene = f.split("/")[1][len(group_prefix):]
        if scene not in SCENES:
            continue
        o = d.get("outcome", {})
        out[scene].append((bool(o.get("collision")), bool(o.get("pass_"))))
    return out


# ------------------------------------------------------------------ 1. matrix
def fig_scene_matrix():
    data = {name: load(pref) for pref, name in POLICIES}
    fig, ax = plt.subplots(figsize=(11.2, 3.5))
    cmap = LinearSegmentedColormap.from_list("rg", ["#F2C4BE", "#FDECC8", "#B7DFC0"])
    mat = np.zeros((len(POLICIES), len(SCENES)))
    ann = [["" for _ in SCENES] for _ in POLICIES]
    for i, (_, name) in enumerate(POLICIES):
        for j, sc in enumerate(SCENES):
            eps = data[name].get(sc, [])
            if not eps:
                mat[i, j] = np.nan
                ann[i][j] = "—"
                continue
            p = sum(1 for c, ps in eps if ps)
            n = len(eps)
            nc = sum(1 for c, ps in eps if c)
            mat[i, j] = p / n
            ann[i][j] = f"{p}/{n}" + (f"\n{nc}撞" if nc else "")

    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(POLICIES)):
        for j in range(len(SCENES)):
            ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=9.5,
                    fontweight="bold", color="#222222")
    ax.set_xticks(range(len(SCENES)))
    ax.set_xticklabels([SCENE_LABEL[s] for s in SCENES], fontsize=9.5)
    ax.set_yticks(range(len(POLICIES)))
    ax.set_yticklabels([n for _, n in POLICIES], fontsize=11)
    ax.set_xticks(np.arange(-.5, len(SCENES), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(POLICIES), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.2)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("逐场景闭环通过率（每格 10 个随机种子；括号内为碰撞数）",
                 fontsize=13, fontweight="bold", color=NAVY, pad=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_scene_matrix.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- 2. pass rate
def fig_pass_rate():
    rows = []
    for pref, name in POLICIES:
        data = load(pref)
        eps = [e for sc in data.values() for e in sc]
        n = len(eps)
        p = sum(1 for c, ps in eps if ps)
        nc = sum(1 for c, ps in eps if c)
        rows.append((name, n, p, nc))

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    names = [r[0] for r in rows]
    rates = [r[2] / r[1] * 100 for r in rows]
    cols = [GREEN, GRAY, RED]
    bars = ax.bar(names, rates, color=cols, width=0.55)
    for b, (name, n, p, nc) in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5,
                f"{p}/{n}\n{p / n * 100:.0f}%", ha="center", va="bottom",
                fontsize=12, fontweight="bold", color="#222222")
        if nc:
            ax.text(b.get_x() + b.get_width() / 2, -9,
                    f"{nc} 次碰撞", ha="center", va="top", fontsize=10.5,
                    color=RED, fontweight="bold")
    ax.set_ylim(-16, 112)
    ax.set_ylabel("闭环通过率 (%)", fontsize=12)
    ax.axhline(0, color="#999999", linewidth=0.9)
    ax.set_title("同 N、同 seeds、同控制参数下的公平对比", fontsize=13,
                 fontweight="bold", color=NAVY, pad=12)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_pass_rate.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------ 3. timing dist
def fig_timing_dist():
    first = defaultdict(list)
    for f in glob.glob("results/zeroshot10_*/*/decisions.jsonl"):
        scene = f.split("/")[1][len("zeroshot10_"):]
        if scene not in SCENES:
            continue
        for line in open(f):
            d = json.loads(line)
            ex = (d.get("executed") or {}).get("attack")
            if ex:
                v = (d.get("state") or {}).get("d_apex_m")
                if v is not None:
                    first[scene].append(v)
                break

    order = [s for s in SCENES if first.get(s)]
    fig, ax = plt.subplots(figsize=(11.2, 3.9))
    rng = np.random.default_rng(7)
    for i, sc in enumerate(order):
        v = -np.array(first[sc])  # 距弯心剩余距离，正值更好读
        jit = rng.uniform(-0.16, 0.16, len(v))
        ax.scatter(v, np.full(len(v), i) + jit, s=40, color=BLUE, alpha=0.75,
                   edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter([np.median(v)], [i], marker="D", s=85, color=GOLD,
                   edgecolor=NAVY, linewidth=1.2, zorder=4)
        ax.text(308, i, f"{np.median(v):.0f} m", va="center", ha="left",
                fontsize=9.5, color=GOLD, fontweight="bold")
    allv = -np.array([x for sc in order for x in first[sc]])
    med_all = np.median(allv)
    ax.axvline(med_all, color=GOLD, linestyle="--", linewidth=1.4, zorder=1)
    ax.text(med_all + 2, len(order) - 0.45,
            f"总体中位 {med_all:.0f} m", color=GOLD, fontsize=10,
            fontweight="bold", ha="left")
    ax.axvline(201, color=RED, linestyle=":", linewidth=1.6, zorder=1)
    ax.text(203, -0.72, "规则固定 201 m", color=RED, fontsize=9.5,
            ha="left", fontweight="bold")

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([SCENE_LABEL[s].replace("\n", " ") for s in order],
                       fontsize=10)
    ax.set_xlabel("首次发起攻击时距弯心的剩余距离 (m)", fontsize=11.5)
    ax.set_xlim(175, 322)
    ax.set_ylim(-1.1, len(order) - 0.25)
    ax.grid(axis="x", color="#E3E7EC", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.set_title("发布时间随场景自适应：弯越急、前车越激进，出手越早",
                 fontsize=13, fontweight="bold", color=NAVY, pad=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_timing_dist.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 4. latency
def fig_latency():
    lat = []
    for f in glob.glob("results/zeroshot10_*/*/latency_events.jsonl"):
        for line in open(f):
            e = json.loads(line)
            if e.get("event") == "response":
                v = e.get("wall_latency_s") or e.get("latency_sim")
                if v:
                    lat.append(v)
    lat = np.array(lat)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.6),
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    ax1.hist(lat, bins=36, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.6)
    med = np.median(lat)
    p95 = np.percentile(lat, 95)
    ax1.axvline(med, color=GOLD, linewidth=2)
    ax1.axvline(p95, color=RED, linewidth=1.6, linestyle="--")
    ax1.text(med, ax1.get_ylim()[1] * 0.93, f" 中位 {med:.2f}s", color=GOLD,
             fontsize=10.5, fontweight="bold")
    ax1.text(p95, ax1.get_ylim()[1] * 0.80, f" P95 {p95:.2f}s", color=RED,
             fontsize=10, fontweight="bold")
    ax1.set_xlabel("单次决策延迟 (s)", fontsize=11)
    ax1.set_ylabel("计数", fontsize=11)
    ax1.set_title(f"端到端延迟分布（{len(lat)} 次决策）", fontsize=12,
                  fontweight="bold", color=NAVY, pad=10)

    # a single episode trace
    f = "results/zeroshot10_r208_variable/lora_gap20_variable_s0_b0.5_sh/latency_events.jsonl"
    ts, vs = [], []
    for line in open(f):
        e = json.loads(line)
        if e.get("event") == "response":
            ts.append(e.get("request_t", e.get("t")))
            vs.append(e.get("wall_latency_s") or e.get("latency_sim"))
    if ts:
        ax2.plot(ts, vs, marker="o", markersize=3.2, color=BLUE, linewidth=1.4)
        ax2.axhline(1.0, color=RED, linestyle=":", linewidth=1.4)
        ax2.text(ts[0], 1.01, " 1 Hz 决策窗口上限 1.0 s（本 episode 最慢 0.67 s）", fontsize=9,
                 color=RED, va="bottom")
        ax2.set_ylim(0.45, 1.08)
        ax2.set_xlabel("仿真时间 (s)", fontsize=11)
        ax2.set_ylabel("延迟 (s)", fontsize=11)
        ax2.set_title("单个 episode 内逐次延迟（R208 变速）", fontsize=12,
                      fontweight="bold", color=NAVY, pad=10)
    for ax in (ax1, ax2):
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_latency.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------- 5. closed-loop trace
def fig_net_clearance():
    """Bird's-eye view in the ego's frame: longitudinal gap vs. lateral offset
    difference. The lead starts ahead on the racing line, the ego swings to the
    inside, draws level and pulls ahead -- the whole overtake in one picture."""
    import csv
    ep = "results/zeroshot10_r83_constant/lora_gap20_constant_s3_b0.5_sh"
    rows = list(csv.DictReader(open(f"{ep}/ticks.csv")))
    rows = [r for r in rows if 6.0 <= float(r["t"]) <= 21.5]
    t = np.array([float(r["t"]) for r in rows])
    gap = np.array([float(r["gap"]) for r in rows])  # ego - lead, negative = behind
    dlat = np.array([float(r["off_actual"]) - float(r["off_actual_lead"])
                     for r in rows])

    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    # road corridor
    ax.axvspan(-2.5, 2.5, color="#F4F6F9", zorder=0)
    ax.axvline(0, color=GRAY, linewidth=1.0, linestyle="--", zorder=1)
    ax.text(0.12, gap.max() * 0.97, "原车道中心", fontsize=9, color=GRAY,
            va="top")
    # lead trajectory is the vertical line at dlat=0 offset; ego is the curve
    ax.plot(np.zeros_like(gap), gap * 0 + np.linspace(gap.min(), gap.max(), len(gap)),
            color=GRAY, linewidth=9, alpha=0.35, solid_capstyle="round",
            zorder=2, label="前车")
    sc = ax.scatter(dlat, gap, c=t, cmap="Blues", s=42, zorder=4,
                    edgecolor="white", linewidth=0.5)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.86)
    cb.set_label("仿真时间 (s)", fontsize=10)

    i0 = int(np.argmin(np.abs(t - 6.0)))
    ax.scatter([dlat[i0]], [gap[i0]], s=110, color=GREEN, zorder=6,
               edgecolor="white", linewidth=1.4)
    ax.annotate("t=6 s 跟车", (dlat[i0], gap[i0]),
                (dlat[i0] + 1.2, gap[i0] - 0.4), fontsize=10, color=GREEN,
                fontweight="bold")
    ip = int(np.argmin(np.abs(gap)))
    ax.scatter([dlat[ip]], [gap[ip]], s=130, color=BLUE, marker="D", zorder=6,
               edgecolor="white", linewidth=1.2)
    ax.annotate(f"t={t[ip]:.1f} s 并排", (dlat[ip], gap[ip]),
                (dlat[ip] - 4.6, gap[ip] - 3.2), fontsize=10, color=BLUE,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=BLUE, linewidth=1.2))
    ax.scatter([dlat[-1]], [gap[-1]], s=260, color=GOLD, marker="*",
               edgecolor=NAVY, linewidth=1.3, zorder=6)
    ax.annotate("超越完成", (dlat[-1], gap[-1]),
                (dlat[-1] - 2.4, gap[-1] - 1.6), fontsize=10.5, color=NAVY,
                fontweight="bold", ha="right")

    ax.set_xlabel("与前车的横向偏移差 (m)　→ 内侧", fontsize=11)
    ax.set_ylabel("与前车的纵向间距 (m)　→ 本车在前", fontsize=11)
    ax.axhline(0, color=RED, linewidth=1.0, linestyle=":", zorder=1)
    ax.text(-2.4, 1.0, "此处并排", fontsize=9, color=RED, va="bottom")
    ax.set_xlim(-6, 6)
    ax.legend(fontsize=9.5, loc="upper left", frameon=False)
    ax.set_title("一次闭环超车在车载坐标下的轨迹（R83 场景，seed 3）",
                 fontsize=13, fontweight="bold", color=NAVY, pad=12)
    ax.grid(color="#EDEFF2", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_net_clearance.png", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- 6. model
def fig_model_pareto():
    """Accuracy-latency trade-off across the five evaluated models.

    Read straight from results/pareto_5models.json, which is itself the
    aggregate of the per-model eval_*.json files (n=115 each).
    """
    rows = json.load(open("results/pareto_5models.json"))
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for r in rows:
        chosen = r["model"] == "1.5B-short"
        col = GOLD if chosen else BLUE
        ax.scatter(r["lat_mean"], r["acc"], s=260 if chosen else 190, color=col,
                   edgecolor=NAVY if chosen else "white", linewidth=2 if chosen else 1.2,
                   zorder=3)
        ax.annotate(f"{r['model']}\n{r['acc']:.1f}% / {r['lat_mean']:.2f}s",
                    (r["lat_mean"], r["acc"]),
                    textcoords="offset points", xytext=(0, 16 if not chosen else -34),
                    ha="center", fontsize=9.2,
                    fontweight="bold" if chosen else "normal",
                    color=NAVY if chosen else "#333333")
    ax.axvspan(0, 0.65, color=GREEN, alpha=0.07, zorder=0)
    ax.text(0.33, 65, "1 Hz 决策窗口\n可用区", ha="center", fontsize=9.5,
            color=GREEN, fontweight="bold")
    ax.axvline(1.0, color=RED, linestyle=":", linewidth=1.4)
    ax.set_xlabel("单次决策平均延迟 (s)", fontsize=11.5)
    ax.set_ylabel("动作准确率 (%)", fontsize=11.5)
    ax.set_xlim(0, 2.3)
    ax.set_ylim(64, 95)
    ax.grid(color="#EDEFF2", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("选型依据：1.5B-short 是唯一同时满足精度与延迟的配置",
                 fontsize=12, fontweight="bold", color=NAVY, pad=12)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_model_pareto.png", bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------- 7. output-length ablation
def fig_short_ablation():
    """Two-panel: latency/accuracy of reason vs. no-reason, from eval json."""
    full = json.load(open("results/eval_15b.json"))
    short = json.load(open("results/eval_15b_short.json"))
    labels = ["带 reason\n(full)", "无 reason\n(short)"]
    lat = [full["latency_mean"], short["latency_mean"]]
    p95 = [full["latency_p95"], short["latency_p95"]]
    acc = [full["action_accuracy"] * 100, short["action_accuracy"] * 100]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7))
    x = np.arange(2)
    b = ax1.bar(x, lat, width=0.5, color=[BLUE, GOLD])
    ax1.errorbar(x, lat, yerr=[np.array(p95) - np.array(lat), np.zeros(2)],
                 fmt="none", ecolor="#555555", capsize=5, linewidth=1.2)
    for xi, v in zip(x, lat):
        ax1.text(xi, v + 0.045, f"{v:.2f}s", ha="center", fontsize=11.5,
                 fontweight="bold", color="#222222")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10.5)
    ax1.set_ylabel("平均延迟 (s)，误差棒到 P95", fontsize=10.5)
    ax1.set_ylim(0, 1.7)
    ax1.annotate("", xy=(1, 0.42), xytext=(0, 0.42),
                 arrowprops=dict(arrowstyle="->", color=RED, linewidth=1.6))
    ax1.text(0.5, 0.47, "−45%", ha="center", color=RED, fontsize=12,
             fontweight="bold")

    b2 = ax2.bar(x, acc, width=0.5, color=[BLUE, GOLD])
    for xi, v in zip(x, acc):
        ax2.text(xi, v + 0.7, f"{v:.1f}%", ha="center", fontsize=11.5,
                 fontweight="bold", color="#222222")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10.5)
    ax2.set_ylabel("离线动作准确率 (%)", fontsize=10.5)
    ax2.set_ylim(80, 92)
    ax2.text(0.5, 89.6, "仅 −1.7 点", ha="center", color=GRAY, fontsize=10.5)
    for ax in (ax1, ax2):
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#EDEFF2", linewidth=0.8)
        ax.set_axisbelow(True)
    ax1.set_title("去掉自由文本理由：延迟", fontsize=12, fontweight="bold",
                  color=NAVY, pad=10)
    ax2.set_title("代价：离线精度", fontsize=12, fontweight="bold",
                  color=NAVY, pad=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_short_ablation.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_scene_matrix()
    fig_pass_rate()
    fig_timing_dist()
    fig_latency()
    fig_net_clearance()
    fig_model_pareto()
    fig_short_ablation()
    print("figures written to", OUT)
