#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inspect a dataset split: size, action balance, and one sample record."""
import json
import sys
import collections

split = sys.argv[1] if len(sys.argv) > 1 else "dataset/sft_exp_aug"
for part in ("train", "val", "test"):
    path = f"{split}/{part}.jsonl"
    try:
        rows = [json.loads(l) for l in open(path) if l.strip()]
    except FileNotFoundError:
        continue
    acts = collections.Counter()
    for r in rows:
        cont = [m for m in r.get("messages", []) if m["role"] == "assistant"]
        if not cont:
            acts["(none)"] += 1
            continue
        txt = cont[0]["content"].strip()
        txt = txt.strip("`").replace("json", "", 1).strip()
        try:
            acts[json.loads(txt).get("action")] += 1
        except Exception:
            acts["parse_fail"] += 1
    print(f"{split}/{part}: {len(rows)} samples  {dict(acts)}")

rows = [json.loads(l) for l in open(f"{split}/train.jsonl") if l.strip()]
print("\n=== first record ===")
print(json.dumps(rows[0], ensure_ascii=False, indent=1)[:2000])
