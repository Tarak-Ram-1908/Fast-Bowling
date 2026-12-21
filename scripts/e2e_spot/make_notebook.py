"""Writes scripts/e2e_spot/kaggle_e2e_spot.ipynb.  py -3.13 scripts/e2e_spot/make_notebook.py"""
import json
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})
md("""
# E2E-Spot on our bowling clips

Trains E2E-Spot (Hong et al., ECCV 2022, https://github.com/jhong93/spot) on the 6 bowler folds made by `make_labels.py`, and saves
each fold's per-frame test scores for `score_e2e.py`.

**Before running:** Settings → Accelerator → GPU (T4 x2 or P100); Internet on. Add the private dataset that holds `frames/` and `data/`.
Upload the bowlers' frames only after their signed consent covers processing on cloud computers.

1. First time: keep `SMOKE = True` and run all cells (a few minutes). It checks that everything works.
2. Then set `SMOKE = False`, choose `FOLDS`, and use **Save Version → Save & Run All (commit)** so it runs with the browser closed.
3. If a session ends before a fold finishes, add this notebook's output as a second input: training continues from the last epoch.
""")
code("""
# ---- settings ----
FOLDS = [0]                  # folds to run in this session (0 to 5); default schedule: about one fold per T4 session
SMOKE = True                 # True: tiny 2-epoch run to check the setup; False: the real run
EPOCH_NUM_FRAMES = 500000    # E2E-Spot default; 100000 = short schedule (about 5x faster)
NUM_EPOCHS = 50              # E2E-Spot default
BATCH_SIZE, ACC_GRAD = 8, 1  # if the GPU runs out of memory: 8, 2
SPOT_COMMIT = "edec4201471beed631bed374bd0b95fcdc8a2f4f"   # E2E-Spot code version used
""")
code("""
import os, glob, json, shutil, subprocess, sys, torch
def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    hits = [h for h in hits if os.path.isdir(h)]
    return hits[0] if hits else None
FRAMES, DATA = find("frames"), find("data")
assert FRAMES and DATA, "add the dataset with frames/ and data/ as an input"
print("frames:", FRAMES, "| labels:", DATA, "| GPUs:", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
W = "/kaggle/working"; SPOT = f"{W}/spot"
if not os.path.exists(SPOT):
    subprocess.run(["git", "clone", "-q", "https://github.com/jhong93/spot.git", SPOT], check=True)
    subprocess.run(["git", "-C", SPOT, "checkout", "-q", SPOT_COMMIT], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "tabulate"], check=True)
# small patches: add our datasets, make the epoch size a setting, let new PyTorch load the saved optimiser state
p = f"{SPOT}/util/dataset.py"; t = open(p).read()
if "cricket_f0" not in t:
    t = t.replace("DATASETS = [", "DATASETS = [" + "".join(f"'cricket_f{k}', " for k in range(6)), 1); open(p, "w").write(t)
p = f"{SPOT}/train_e2e.py"; t = open(p).read()
if "E2E_EPOCH_FRAMES" not in t:
    t = t.replace("EPOCH_NUM_FRAMES = 500000", "EPOCH_NUM_FRAMES = int(os.environ.get('E2E_EPOCH_FRAMES', 500000))", 1)
    t = t.replace("import torch\\n", "import torch\\nimport functools\\ntorch.load = functools.partial(torch.load, weights_only=False)\\n", 1)
    open(p, "w").write(t)
for d in glob.glob(f"{DATA}/cricket_f*"):
    shutil.copytree(d, f"{SPOT}/data/{os.path.basename(d)}", dirs_exist_ok=True)
# check every labelled clip has all its frames
bad = []
for f in glob.glob(f"{SPOT}/data/cricket_f0/*.json"):
    for e in json.load(open(f)):
        n = len(glob.glob(f"{FRAMES}/{e['video']}/*.jpg"))
        if n != e["num_frames"]: bad.append((e["video"], n, e["num_frames"]))
print("clips with missing frames:", bad[:5] if bad else "none"); assert not bad
# continue earlier runs if a previous output was added as an input
for old in glob.glob("/kaggle/input/**/runs/fold*", recursive=True):
    dst = f"{W}/runs/{os.path.basename(old)}"
    if not os.path.exists(dst): shutil.copytree(old, dst); print("continuing from", old)
""")
code("""
import time
for k in FOLDS:
    save = f"{W}/runs/fold{k}" + ("_smoke" if SMOKE else "")
    if glob.glob(f"{save}/pred-test.*.score.json.gz"): print(f"fold {k}: already done"); continue
    cmd = [sys.executable, "train_e2e.py", f"cricket_f{k}", FRAMES, "-m", "rny002_gsm", "-s", save, "--crop_dim", "0",
           "--batch_size", str(BATCH_SIZE), "-ag", str(ACC_GRAD), "-j", "4"]
    if SMOKE: cmd += ["--num_epochs", "2", "--warm_up_epochs", "1", "--start_val_epoch", "0"]
    else: cmd += ["--num_epochs", str(NUM_EPOCHS)]
    if torch.cuda.device_count() > 1: cmd += ["-mgpu"]
    if glob.glob(f"{save}/checkpoint_*.pt"): cmd += ["--resume"]
    env = dict(os.environ, E2E_EPOCH_FRAMES=str(2000 if SMOKE else EPOCH_NUM_FRAMES))
    t0 = time.time(); print("running:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=SPOT, env=env)
    print(f"fold {k}: exit {r.returncode}, {(time.time()-t0)/3600:.2f} h", flush=True); assert r.returncode == 0
""")
code("""
# keep the test scores, the training log and the best checkpoint; drop the other checkpoints to save space
for d in sorted(glob.glob(f"{W}/runs/fold*")):
    if not glob.glob(f"{d}/pred-test.*.score.json.gz"): print(os.path.basename(d), "not finished"); continue
    best = int(glob.glob(f"{d}/pred-test.*.score.json.gz")[0].split("pred-test.")[1].split(".")[0])
    for c in glob.glob(f"{d}/checkpoint_*.pt") + glob.glob(f"{d}/optim_*.pt"):
        if not c.endswith(f"checkpoint_{best:03d}.pt"): os.remove(c)
    out = f"{W}/results/{os.path.basename(d)}"; os.makedirs(out, exist_ok=True)
    for f in glob.glob(f"{d}/pred-test.*") + [f"{d}/loss.json", f"{d}/config.json"]: shutil.copy(f, out)
    print(os.path.basename(d), "best epoch", best, "-> results/", os.path.basename(d))
print("Download the results folder (Output tab) and run score_e2e.py on it.")
""")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("scripts/e2e_spot/kaggle_e2e_spot.ipynb", "w"), indent=1); print("notebook written")
