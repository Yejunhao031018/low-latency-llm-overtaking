#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract the first-attack apex distance (d_apex_m) for every episode in a set
of result directories, for the attack-timing figure (Sec. Attack Timing).

For each episode we find the earliest decision whose executed.attack == True and
record its d_apex_m (negative = before the apex). Episodes that never attack are
reported as None.

Usage:
    python scripts/first_attack.py results/zeroshot10_r208_constant \
                                    results/mlp10_fair_r208_constant \
                                    results/stub10_r208_constant
"""
import json
import os
import sys
import statistics


def first_attack(dirpath):
    """Return list of (episode_id, first_attack_d_apex_or_None)."""
    out = []
    idx = os.path.join(dirpath, "index.jsonl")
    if not os.path.exists(idx):
        return out
    for line in open(idx):
        rec = json.loads(line)
        eid = rec.get("episode_id")
        # locate the episode subdir by episode_id
        edir = os.path.join(dirpath, eid)
        dec_path = os.path.join(edir, "decisions.jsonl")
        if not os.path.exists(dec_path):
            # fall back: search any subdir whose summary.json matches eid
            dec_path = None
            for sub in os.listdir(dirpath):
                sp = os.path.join(dirpath, sub, "decisions.jsonl")
                if os.path.exists(sp):
                    try:
                        s = json.load(open(os.path.join(dirpath, sub, "summary.json")))
                        if s.get("episode_id") == eid:
                            dec_path = sp
                            break
                    except Exception:
                        continue
            if dec_path is None:
                continue
        fa = None
        for line in open(dec_path):
            r = json.loads(line)
            ex = r.get("executed") or {}
            if ex.get("attack"):
                fa = r.get("state", {}).get("d_apex_m")
                break
        out.append((eid, fa))
    return out


def summarize(name, pairs):
    vals = [v for _, v in pairs if v is not None]
    n_attacked = len(vals)
    n = len(pairs)
    if vals:
        med = statistics.median(vals)
        mean = statistics.mean(vals)
        lo = min(vals)
        hi = max(vals)
    else:
        med = mean = lo = hi = None
    print(f"{name}: {n_attacked}/{n} attacked | "
          f"first-attack d_apex median={med} mean={mean} "
          f"min={lo} max={hi}")
    return vals


def main():
    dirs = sys.argv[1:]
    if not dirs:
        print(__doc__)
        return
    for d in dirs:
        pairs = first_attack(d)
        summarize(os.path.basename(d.rstrip("/")), pairs)


if __name__ == "__main__":
    main()
