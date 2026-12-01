#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data-scaling curve for the MLP: does accuracy keep rising with more data?"""
import sys, os, json
import numpy as np
sys.path.insert(0, "finetune")
from train_mlp import load, MLP, eval_split

DATA = "dataset/sft_short_lr"
Xtr, ytr, _ = load(os.path.join(DATA, "train.jsonl"))
Xte, yte, _ = load(os.path.join(DATA, "test.jsonl"))
mean = Xtr.mean(0); std = Xtr.std(0) + 1e-6
Xtrn = (Xtr - mean) / std
Xten = (Xte - mean) / std

print(f"full train={len(Xtrn)}, test={len(Xten)}")
print("frac   n_train   test_acc")
for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
    n = int(len(Xtrn) * frac)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Xtrn), size=n, replace=False)
    Xs, ys = Xtrn[idx], ytr[idx]
    # class weights
    counts = np.bincount(ys, minlength=5).astype(float)
    cw = np.where(counts > 0, len(ys) / (5.0 * np.maximum(counts, 1)), 0.0)
    model = MLP(Xs.shape[1], h=64, seed=0)
    model.fit(Xs, ys, cw, epochs=500)
    pred = model.predict(Xten)
    acc = float((pred == yte).mean())
    print(f"{frac:4.2f}   {n:5d}     {acc:.3f}")
