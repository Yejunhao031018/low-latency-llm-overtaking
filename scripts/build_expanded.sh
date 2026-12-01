#!/usr/bin/env bash
# Build the expanded-action-space dataset (inside/outside + early/normal/late).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=/home/yjh/venv-racingllm/bin/python

echo "=== 1) convert pilot + pilot_left + blocked ==="
$PY finetune/convert.py --dataset dataset/pilot        --out dataset/sft_exp_r 2>&1 | tail -2
$PY finetune/convert.py --dataset dataset/pilot_left   --out dataset/sft_exp_l 2>&1 | tail -2
$PY finetune/convert.py --dataset dataset/blocked_test  --out dataset/sft_exp_b 2>&1 | tail -2

echo "=== 2) merge ==="
$PY - <<'PY'
import json, os
NEUTRAL = ("You are a racing tactical planner for a car approaching a corner. "
           "Answer ONLY a JSON object with keys: action (overtake|hold), "
           "extra_inside_m (float, -3.5..3.5; positive = pass on the inside, negative = pass on the outside, 0 = racing line), "
           "speed_factor (float, 0.9..1.1; <1.0 = brake earlier, >1.0 = brake later), reason (short text). "
           "A pass requires |extra_inside_m| >= 3.0 m.")
os.makedirs("dataset/sft_exp", exist_ok=True)
for split in ("train","val","test"):
    rows=[]
    for src in ("dataset/sft_exp_r","dataset/sft_exp_l","dataset/sft_exp_b"):
        p=f"{src}/{split}.jsonl"
        if os.path.exists(p):
            for l in open(p):
                r=json.loads(l); r["messages"][0]["content"]=NEUTRAL; rows.append(r)
    with open(f"dataset/sft_exp/{split}.jsonl","w") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(split, len(rows))
n=neg=0
for l in open("dataset/sft_exp/train.jsonl"):
    r=json.loads(l); a=json.loads(r["messages"][-1]["content"])
    n+=1
    if float(a.get("extra_inside_m",0))<0: neg+=1
print("train rows:", n, "| outside-attack labels:", neg)
PY

echo "=== 3) augment + short ==="
$PY finetune/augment_init.py --data dataset/sft_exp --out dataset/sft_exp_aug 2>&1 | tail -1
$PY finetune/make_short.py --in dataset/sft_exp_aug --out dataset/sft_exp_short 2>&1 | tail -3

echo "=== done. next: train ==="
