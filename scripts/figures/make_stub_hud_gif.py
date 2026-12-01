#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stub (rule baseline) overtake GIF with a 'rule-based' HUD label."""
import csv
import glob
import os
from PIL import Image, ImageDraw, ImageFont

FRAME_DT = 0.3

rows = list(csv.DictReader(open("telemetry_race.csv")))
def phase_at(t):
    ph = ""
    for r in rows:
        if float(r["t"]) <= t + 1e-6:
            ph = r.get("phase", "")
        else:
            break
    return ph

try:
    font_big = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 26)
    font_sm = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 18)
except Exception:
    font_big = ImageFont.load_default(); font_sm = ImageFont.load_default()

frames = sorted(glob.glob("frames_race/bird_*.png"))
start_i = int(8 / FRAME_DT); end_i = int(24 / FRAME_DT)
selected = frames[start_i:end_i:2]

imgs = []
for i, f in enumerate(selected):
    t = (start_i + 2*i) * FRAME_DT
    im = Image.open(f).convert("RGB").resize((480, 360))
    d = ImageDraw.Draw(im)
    ph = phase_at(t)
    inside = (ph == "INSIDE")
    d.rectangle([0, 300, 480, 360], fill=(10, 18, 34, 235))
    col = (148, 163, 184)
    d.text((10, 306), "RULE BASELINE (stub)  ·  t=%.1f s" % t, font=font_big, fill=(255, 255, 255))
    d.text((10, 332), "OVERTAKE  extra=3.5 m (fixed rule)", font=font_big, fill=(148, 163, 184))
    d.text((10, 349), "zero inference latency  ·  no learning", font=font_sm, fill=(143, 163, 200))
    imgs.append(im)

out = "results/media/overtake_stub_hud.gif"
imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=140, loop=0, optimize=False)
print("saved", out, f"({len(imgs)} frames)")
