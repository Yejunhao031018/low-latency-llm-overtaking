#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Attack-timing figure (Sec. Attack Timing).

(a) distribution of first-overtake distance-to-apex for the LLM vs the rule stub
    (and optionally the fair MLP), and
(b) per-scenario median first-attack distance, showing that the LLM adapts its
    timing while the rule threshold is fixed.

Usage:
    python scripts/figures/make_timing_fig.py [--mlp results/mlp10_fair_*]
"""
import argparse
import glob
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import seaborn as sns

for p in ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
    fm.fontManager.addfont(p)
plt.rcParams["font.family"] = "Liberation Sans"
sns.set_context("paper", font_scale=1.0)
sns.set_style("whitegrid", {"grid.color": "#e5e7eb", "axes.edgecolor": "#9ca3af"})

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"; ORANGE = "#E69F00"; GRAY = "#8c8c8c"; GREEN = "#009E73"


def first_attack(dirpath):
    """Return list of first-attack d_apex_m (None if never attacked)."""
    vals = []
    idx = os.path.join(dirpath, "index.jsonl")
    if not os.path.exists(idx):
        return vals
    for line in open(idx):
        rec = json.loads(line)
        eid = rec.get("episode_id")
        dec = os.path.join(dirpath, eid, "decisions.jsonl")
        if not os.path.exists(dec):
            for sub in os.listdir(dirpath):
                sp = os.path.join(dirpath, sub, "decisions.jsonl")
                if os.path.exists(sp):
                    try:
                        s = json.load(open(os.path.join(dirpath, sub, "summary.json")))
                        if s.get("episode_id") == eid:
                            dec = sp
                            break
                    except Exception:
                        continue
        if not os.path.exists(dec):
            continue
        for l in open(dec):
            r = json.loads(l)
            ex = r.get("executed") or {}
            if ex.get("attack"):
                vals.append(r.get("state", {}).get("d_apex_m"))
                break
    return vals


def load_scenario_medians(prefix):
    """{scene_label: median_first_attack} across all *_<prefix> dirs."""
    out = {}
    for d in sorted(glob.glob(f"results/{prefix}_*")):
        vals = first_attack(d)
        if vals:
            scene = os.path.basename(d).replace(prefix + "_", "")
            out[scene] = statistics.median(vals)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlp", nargs="*", default=[])
    args = ap.parse_args()

    llm = first_attack_all("results/zeroshot10_*")
    stub = first_attack_all("results/stub10_*")
    mlp = first_attack_all(args.mlp) if args.mlp else []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1), dpi=200)

    # (a) histograms
    bins = range(-320, -180, 10)
    ax1.hist(llm, bins=bins, alpha=0.55, color=BLUE, label="LLM (1.5B-short)",
             density=True, edgecolor="white")
    ax1.hist(stub, bins=bins, alpha=0.55, color=ORANGE, label="Rule stub",
             density=True, edgecolor="white")
    if mlp:
        ax1.hist(mlp, bins=bins, alpha=0.55, color=GREEN, label="Fair MLP",
                 density=True, edgecolor="white")
    med_llm = statistics.median(llm)
    med_stub = statistics.median(stub)
    ax1.axvline(med_llm, color=BLUE, ls="--", lw=1.4)
    ax1.axvline(med_stub, color=ORANGE, ls="--", lw=1.4)
    ax1.axvline(0, color=GRAY, ls=":", lw=1.0)
    ax1.text(0, ax1.get_ylim()[1] * 0.97, "apex", rotation=90, va="top",
             ha="right", fontsize=7.5, color="#374151")
    ax1.annotate(f"{med_llm:.0f}", (med_llm, 0.9), xytext=(6, 0),
                 textcoords="offset points", fontsize=8, color=BLUE,
                 fontweight="bold")
    ax1.annotate(f"{med_stub:.0f}", (med_stub, 0.9), xytext=(6, 0),
                 textcoords="offset points", fontsize=8, color=ORANGE,
                 fontweight="bold")
    ax1.set_xlabel("First-overtake $d_{\\mathrm{apex}}$ (m)", fontsize=10)
    ax1.set_ylabel("Density", fontsize=10)
    ax1.set_title("(a) Attack timing", fontsize=11, fontweight="bold", pad=8)
    ax1.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax1.tick_params(labelsize=8.5)
    sns.despine(ax=ax1)

    # (b) per-scenario medians
    llm_sc = load_scenario_medians("zeroshot10")
    stub_sc = load_scenario_medians("stub10")
    # order scenes by LLM median (adaptive), descending (most negative first)
    scenes = sorted(llm_sc, key=lambda s: llm_sc[s])
    labels = [s.replace("r", "R=").replace("_", "\n") for s in scenes]
    y = range(len(scenes))
    lv = [llm_sc[s] for s in scenes]
    sv = [stub_sc.get(s) for s in scenes]
    h = 0.38
    ax2.barh([i + h/2 for i in y], lv, height=h, color=BLUE, label="LLM")
    ax2.barh([i - h/2 for i in y], sv, height=h, color=ORANGE, label="Rule stub")
    ax2.set_yticks(list(y))
    ax2.set_yticklabels(labels, fontsize=7.5)
    ax2.set_xlabel("Median first-overtake $d_{\\mathrm{apex}}$ (m)", fontsize=10)
    ax2.set_title("(b) Per-scenario median", fontsize=11, fontweight="bold", pad=8)
    ax2.axvline(0, color=GRAY, ls=":", lw=1.0)
    ax2.invert_xaxis()
    ax2.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax2.tick_params(labelsize=8.5)
    sns.despine(ax=ax2)

    fig.tight_layout()
    os.makedirs("results/media", exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"results/media/attack_timing.{ext}",
                    bbox_inches="tight", facecolor="white")
    print("saved attack_timing.png/.pdf/.svg")
    print(f"aggregate median: LLM={med_llm:.1f}  stub={med_stub:.1f}  "
          f"gap={med_llm - med_stub:.1f}m")


def first_attack_all(pattern):
    vals = []
    if isinstance(pattern, str):
        dirs = glob.glob(pattern)
    else:
        dirs = pattern
    for d in dirs:
        vals += first_attack(d)
    return vals


if __name__ == "__main__":
    main()
