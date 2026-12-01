#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build ablation datasets from the no-leak short dataset.

Ablation A (0-label): drop ALL 13 source=planner counterfactual labels.
Ablation B (4-label): drop only the 4 early overtake labels (d_apex < -240).

These test whether the planner labels (esp. the 4 early ones) are the causal
source of the LLM's early-attack timing (Sec. Attack Timing).

    python scripts/make_ablations.py

Outputs (mirroring dataset/sft_noleak_short/{train,val,test}.jsonl):
    dataset/sft_abl0_short/   (no planner labels)
    dataset/sft_abl4_short/   (no early-4 labels)
"""
import json
import os

SRC = "dataset/sft_noleak_short"


def load(name):
    return [json.loads(l) for l in open(os.path.join(SRC, name + ".jsonl"))]


def is_early(rec):
    """True if this row is one of the 4 early overtake labels."""
    try:
        obs = json.loads(rec["messages"][1]["content"])
        act = json.loads(rec["messages"][2]["content"])
    except Exception:
        return False
    return (act.get("action") == "overtake"
            and obs.get("d_apex_m", 0) < -240)


def write(outdir, rows_by_split):
    os.makedirs(outdir, exist_ok=True)
    for split, rows in rows_by_split.items():
        with open(os.path.join(outdir, split + ".jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{outdir}/{split}.jsonl: {len(rows)}")


def main():
    splits = {s: load(s) for s in ("train", "val", "test")}

    # counts
    for name in splits:
        n_planner = sum(1 for r in splits[name]
                        if r.get("meta", {}).get("source") == "planner")
        n_early = sum(1 for r in splits[name] if is_early(r))
        print(f"src {name}: {len(splits[name])} rows, "
              f"{n_planner} planner, {n_early} early")

    # Ablation A: drop all planner
    abl0 = {s: [r for r in splits[s]
                if r.get("meta", {}).get("source") != "planner"]
            for s in splits}
    write("dataset/sft_abl0_short", abl0)

    # Ablation B: drop only early-4
    abl4 = {s: [r for r in splits[s] if not is_early(r)] for s in splits}
    write("dataset/sft_abl4_short", abl4)

    print("\nNOTE: val/test are kept unchanged from source; only train is "
          "ablated (the planner/early labels are all in train).")


if __name__ == "__main__":
    main()
