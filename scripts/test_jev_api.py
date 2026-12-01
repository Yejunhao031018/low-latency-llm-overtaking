#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test the Jev (TypeSafe "System One" model) API on our driving states.

There are TWO distinct services:
  1. jevai.org  (community hub, "Not the official TypeSafe AI product site")
     -> key prefix `jev_...`; endpoints /api/v1/decisions* and /api/mcp.
        NOTE: this community key authenticates but currently returns
        "model access rejected" for every decision call.
  2. api.typesafe.ai  (OFFICIAL product API)
     -> endpoint POST https://api.typesafe.ai/v1/systemone
        model name: "jev-latest" (aliases e.g. jev-1.14.0)
        key from https://console.typesafe.ai/keys  (TYPESAFE_API_KEY)

Usage:
    TYPESAFE_API_KEY=tsk_... python scripts/test_jev_api.py   # official API
    JEV_API_KEY=jev_...      python scripts/test_jev_api.py   # community (fallback)

The official API call: state + typed questions -> {answers, usage}.
Choice -> choice/probabilities/confidence; Noul -> 0..1; Score -> 0..N.
"""
import json
import os
import time
import urllib.request

OFFICIAL_BASE = "https://api.typesafe.ai"
COMMUNITY_BASE = "https://www.jevai.org"

def post(url, body=None, key=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data,
        headers={"Authorization": "Bearer " + (key or ""),
                 "Content-Type": "application/json",
                 "User-Agent": "race-overtake-eval/0.1"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read().decode())
        return time.perf_counter() - t0, out
    except urllib.error.HTTPError as e:
        return time.perf_counter() - t0, {"_http_error": e.code,
                                          "_body": e.read().decode()[:300]}

# representative near-apex decision states from our benchmark
STATES = [
    {"ego_speed_mps": 30.0, "lead_speed_mps": 26.8, "gap_m": 20.0,
     "distance_to_apex_m": -236.0, "curvature_1pm": 0.0053,
     "ttc_s": 6.0, "lateral_separation_m": 0.0, "inside_side": "right"},
    {"ego_speed_mps": 31.0, "lead_speed_mps": 27.0, "gap_m": 12.0,
     "distance_to_apex_m": -90.0, "curvature_1pm": 0.0060,
     "ttc_s": 4.0, "lateral_separation_m": 1.2, "inside_side": "right"},
    {"ego_speed_mps": 29.0, "lead_speed_mps": 28.0, "gap_m": 30.0,
     "distance_to_apex_m": -400.0, "curvature_1pm": 0.0,
     "ttc_s": 15.0, "lateral_separation_m": 0.0, "inside_side": "right"},
]

def build_questions():
    return {
        "action": {
            "type": "choice",
            "instructions": ("The ego car approaches a corner at highway speed. "
                             "Decide whether to overtake the lead car now or hold "
                             "behind it, given the lateral clearance needed for a "
                             "safe inside pass."),
            "criteria": {
                "overtake": "Move to the inside and pass the lead before the apex.",
                "hold": "Stay behind the lead and keep a safe following distance.",
            },
        },
        "safe_now": {
            "type": "noul",
            "instructions": "It is currently safe to start the overtake.",
        },
    }

def main():
    official_key = os.environ.get("TYPESAFE_API_KEY", "")
    community_key = os.environ.get("JEV_API_KEY", "")

    if official_key:
        # 1) list models (official)
        lat, models = post(f"{OFFICIAL_BASE}/v1/models", key=official_key)
        if "_http_error" not in models:
            print("models:", [m["name"] for m in models.get("models", [])])
        else:
            print("list-models HTTP", models["_http_error"], models["_body"][:120])
        # 2) systemone decisions
        for i, st in enumerate(STATES):
            body = {"model": "jev-latest", "state": st,
                    "questions": build_questions()}
            lat, out = post(f"{OFFICIAL_BASE}/v1/systemone", body, official_key)
            if "_http_error" in out:
                print(f"[{i}] HTTP {out['_http_error']} in {lat:.3f}s: {out['_body'][:100]}")
            else:
                a = out.get("answers", {}).get("action", {})
                n = out.get("answers", {}).get("safe_now", {})
                print(f"[{i}] {lat:.3f}s  action={a.get('choice')} "
                      f"conf={a.get('confidence')} probs={a.get('probabilities')} "
                      f"safe={n.get('noul')}  tok={out.get('usage')}")
        return

    if community_key:
        print("Only community key present (jev_...). This key authenticates on "
              "jevai.org but currently returns 'model access rejected' for "
              "decisions. See README: use a TYPESAFE_API_KEY from "
              "console.typesafe.ai/keys for the official API.")
        for i, st in enumerate(STATES):
            body = {"state": st, "questions": build_questions()}
            lat, out = post(f"{COMMUNITY_BASE}/api/v1/decisions", body, community_key)
            if "_http_error" in out:
                print(f"[{i}] HTTP {out['_http_error']} in {lat:.3f}s: {out['_body'][:100]}")
            else:
                print(f"[{i}] {lat:.3f}s  {json.dumps(out)[:160]}")
        return

    print("set TYPESAFE_API_KEY or JEV_API_KEY")

if __name__ == "__main__":
    main()
