"""Collect repeated training runs of the same model into two small files.

    py -3.13 scripts/compare_models.py data/feat_used_win.csv --folds 24 --only bilstm --seed 1 --out RUNS/p_bilstm_s1.csv
    py -3.13 scripts/collect_runs.py RUNS

Reads RUNS/p_<model>_s<seed>.csv and writes
    data/runs_events.csv   one row per model, seed and clip: marked and predicted events (blank = not found)
    data/runs_frames.csv   one row per model and seed: per-frame accuracy and macro F1
"""
import glob
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

folder = sys.argv[1]
ev, fr = [], []
for path in sorted(glob.glob(os.path.join(folder, "p_*_s*.csv"))):
    model, seed = re.match(r"p_(\w+)_s(\d+)\.csv", os.path.basename(path)).groups()
    out = os.path.join(folder, f"ev_{model}_s{seed}.csv")
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(path):
        subprocess.run([sys.executable, "scripts/extract_events.py", path, "--model", model, "--out", out],
                       check=True, stdout=subprocess.DEVNULL)
    e = pd.read_csv(out)
    keep = ["video"] + [f"{a}_{b}" for b in ("bfc", "ffc", "release") for a in ("true", "pred")]
    e = e[keep].copy()
    for c in keep[1:]:
        e[c] = e[c].astype("Int64")
    e.insert(0, "seed", int(seed)); e.insert(0, "model", model)
    ev.append(e)
    p = pd.read_csv(path, usecols=["phase", f"pred_{model}"]); y, q = p.phase, p[f"pred_{model}"]
    f1 = np.mean([2 * ((y == k) & (q == k)).sum() / ((y == k).sum() + (q == k).sum()) for k in y.unique()])
    fr.append((model, int(seed), (y == q).mean(), f1))
ev = pd.concat(ev); fr = pd.DataFrame(fr, columns=["model", "seed", "accuracy", "macro_f1"])
ev.to_csv("data/runs_events.csv", index=False)
fr.round(5).to_csv("data/runs_frames.csv", index=False)
for k in ("release", "ffc", "bfc"):
    ev[k] = 100 * ((ev[f"pred_{k}"] - ev[f"true_{k}"]).abs() <= 3).fillna(False).astype(float)
r = ev.groupby(["model", "seed"])[["release", "ffc", "bfc"]].mean().round(1).reset_index()
print(r.merge(fr.round(3)).to_string(index=False)); print(ev.groupby("model")[["release", "ffc", "bfc"]].mean().round(1).to_string())
