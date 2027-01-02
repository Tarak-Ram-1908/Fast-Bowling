"""Writes scripts/e2e_spot/kaggle_e2e_spot.ipynb.  py -3.13 scripts/e2e_spot/make_notebook.py [--out FILE] [--fold K] [--mode smoke|real] [--stop-after N] [--leave-out CLIP ...]"""
import json, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="scripts/e2e_spot/kaggle_e2e_spot.ipynb"); ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--mode", default="smoke", choices=["smoke", "real"]); ap.add_argument("--stop-after", type=int, default=0); ap.add_argument("--hours", type=float, default=6.5)
ap.add_argument("--leave-out", nargs="*", default=[], help="clips taken out of this fold's train, val and test lists"); O = ap.parse_args()
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})
md("""
# E2E-Spot on our bowling clips

Trains E2E-Spot (Hong et al., ECCV 2022, https://github.com/jhong93/spot) on the 6 bowler folds made by `make_labels.py`, and saves
each fold's per-frame test scores for `score_e2e.py`.

**Before running:** Settings → Accelerator → GPU T4 x2; Internet on. Add the private dataset that holds `frames/` and `data/`.
Upload the bowlers' frames only after their signed consent covers processing on cloud computers.

1. First time: keep `SMOKE = True` and run all cells (a few minutes). It checks that everything works.
2. Then set `SMOKE = False`, choose `FOLDS`, and use **Save Version → Save & Run All (commit)** so it runs with the browser closed.
3. If a session ends before a fold finishes, add this notebook's output as a second input: training continues from the last epoch.
""")
code("""
# ---- settings ----
FOLDS = [@FOLD@]                  # folds to run in this session (0 to 5)
SMOKE = @SMOKE@                 # True: tiny 4-epoch run to check the setup; False: the real run
EPOCH_NUM_FRAMES = 500000    # E2E-Spot default; 100000 = short schedule (about 5x faster)
NUM_EPOCHS = 50              # E2E-Spot default
BATCH_SIZE, ACC_GRAD = 8, 1  # if the GPU runs out of memory: 8, 2
SESSION_HOURS = @HOURS@          # stop cleanly after about this long; the next session carries on from the last finished epoch
STOP_AFTER = @STOP@               # only for testing the stop: end the session after this many epochs (0 = off)
LEAVE_OUT = @LEAVE@               # clips taken out of the lists of the folds above (they stay in the uploaded data, unused)
RESTART_EVERY = 3            # memory use grows a little every epoch, so start a fresh process after this many (it carries on exactly)
SPOT_COMMIT = "edec4201471beed631bed374bd0b95fcdc8a2f4f"   # E2E-Spot code version used
""")
code("""
import os, glob, json, shutil, subprocess, sys, time, torch
SESSION_START = time.time()
def find(name, base="/kaggle/input", depth=6):
    # all folders with this name, without walking into the frame folders
    out = []
    for root, dirs, _ in os.walk(base):
        if name in dirs: out.append(os.path.join(root, name))
        deep = root[len(base):].count("/") >= depth
        dirs[:] = [] if deep else [d for d in dirs if d not in ("frames", "spot", name)]
    return sorted(out)
FRAMES = (find("frames") or [None])[0]
DATA = next((d for d in find("data") if os.path.exists(f"{d}/cricket_f0/train.json")), None)
assert FRAMES and DATA, "add the dataset with frames/ and data/ as an input"
assert torch.cuda.is_available(), "turn on a GPU: Settings, Accelerator, GPU T4 x2"
if not os.path.exists("/tmp/frames_ok"):                       # Kaggle's input folder is slow for many small files
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time(); clips = sorted({e["video"]: e["num_frames"] for s in ("train", "val", "test") for e in json.load(open(f"{DATA}/cricket_f0/{s}.json"))}.items())
    files = [(v, i) for v, n in clips for i in range(n)]; [os.makedirs(f"/tmp/frames/{v}", exist_ok=True) for v, _ in clips]
    def copy(x): shutil.copyfile(f"{FRAMES}/{x[0]}/{x[1]:06d}.jpg", f"/tmp/frames/{x[0]}/{x[1]:06d}.jpg")
    with ThreadPoolExecutor(64) as ex:
        for i, _ in enumerate(ex.map(copy, files, chunksize=50), 1):
            if i % 10000 == 0: print(f"copied {i} of {len(files)} frames, {time.time() - t0:.0f} s", flush=True)
    open("/tmp/frames_ok", "w").close(); print(f"all {len(files)} frames copied in {time.time() - t0:.0f} s", flush=True)
FRAMES = "/tmp/frames"
print("frames:", FRAMES, "| labels:", DATA, "| GPUs:", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
W = "/kaggle/working"; SPOT = f"{W}/spot"
if not os.path.exists(SPOT):
    subprocess.run(["git", "clone", "-q", "https://github.com/jhong93/spot.git", SPOT], check=True)
    subprocess.run(["git", "-C", SPOT, "checkout", "-q", SPOT_COMMIT], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabulate"], check=True)
# E2E-Spot needs the timm of its time: newer ones renamed the layer it puts its temporal part into
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "timm==0.6.13"], check=True)
# small patches: add our datasets, make the epoch size a setting, let new PyTorch and numpy run it, stop cleanly when the session time is used
p = f"{SPOT}/util/dataset.py"; t = open(p).read()
if "cricket_f0" not in t:
    t = t.replace("DATASETS = [", "DATASETS = [" + "".join(f"'cricket_f{k}', " for k in range(6)), 1); open(p, "w").write(t)
p = f"{SPOT}/dataset/frame.py"; t = open(p).read()
if "_whole_numbers" not in t:
    open(f"{SPOT}/dataset/frame_orig.py", "w").write(t.replace("np.int)", "np.int64)"))
    def swap(a, b):
        global t
        assert t.count(a) == 1, (t.count(a), a); t = t.replace(a, b)
    swap("np.int)", "np.int64)")                              # np.int left numpy in 1.24
    # pass pictures between processes as whole numbers (a quarter of the memory) and turn them into decimals on the GPU: same values
    swap("img = torchvision.io.read_image(frame_path).float() / 255", "img = torchvision.io.read_image(frame_path)")
    swap("    img_transform = torch.jit.script(nn.Sequential(*img_transforms))", "    img_transform = torch.jit.script(nn.Sequential(*img_transforms)) if img_transforms else nn.Identity()")
    swap("defer_transform=self._gpu_transform is not None)", "defer_transform=True)")
    swap("same_transform=True, multi_crop=multi_crop)", "same_transform=True, multi_crop=multi_crop, defer_transform=True)")
    swap("        # Always pad start, but only pad end if requested", "        self.pad = torch.tensor([n_pad_start, n_pad_end if pad else 0])")
    swap('''        return {'frame': frames, 'contains_event':''', '''        return {'frame': frames, 'pad': self._frame_reader.pad, 'contains_event':''')
    swap('''            if self._gpu_transform is None:
                ret['frame'] = l * ret['frame'] + (1. - l) * mix['frame']
            else:
                ret['mix_frame'] = mix['frame']
                ret['mix_weight'] = l''', '''            ret['mix_frame'], ret['mix_pad'], ret['mix_weight'] = mix['frame'], mix['pad'], l''')
    swap('''                'frame': frames}''', '''                'frame': frames, 'pad': self._frame_reader.pad}

    def load_frame_gpu(self, batch, device):
        return _load_frame_eval(batch, device)''')
    swap("            frame = batch['frame'].to(device)", "            frame = _load_frame_eval(batch, device)")
    swap("    frame = batch['frame'].to(device)", "    frame = _whole_numbers(batch['frame'], device)")
    swap("frame_mix[i].to(device))", "_whole_numbers(frame_mix[i], device))")
    swap("def _load_frame_deferred(", '''def _whole_numbers(x, device):
    return x.to(device, non_blocking=True).float().div_(255)


def _load_frame_eval(batch, device):
    def ready(x, pad):
        x = _whole_numbers(x, device)
        x = (x - torch.tensor(IMAGENET_MEAN, device=device)[:, None, None]) / torch.tensor(IMAGENET_STD, device=device)[:, None, None]
        for i, (a, b) in enumerate(pad.tolist()):       # padding is added after normalising, as in the original
            if a: x[i, :a] = 0
            if b: x[i, -b:] = 0
        return x
    frame = ready(batch['frame'], batch['pad'])
    if 'mix_weight' in batch:
        weight = batch['mix_weight'].to(device).float()[:, None, None, None, None]
        frame = weight * frame + (1. - weight) * ready(batch['mix_frame'], batch['mix_pad'])
    return frame


def _load_frame_deferred(''')
    open(p, "w").write(t)
subprocess.run([sys.executable, "-m", "py_compile", p], check=True)
p = f"{SPOT}/train_e2e.py"; t = open(p).read()
if "E2E_EPOCH_FRAMES" not in t:
    t = t.replace("EPOCH_NUM_FRAMES = 500000", "EPOCH_NUM_FRAMES = int(os.environ.get('E2E_EPOCH_FRAMES', 500000))", 1)
    t = t.replace("import torch\\n", "import torch\\nimport functools\\ntorch.load = functools.partial(torch.load, weights_only=False)\\n", 1)
    a = "    for epoch in range(epoch, num_epochs):\\n"; assert t.count(a) == 1
    t = t.replace(a, "    import sys, time\\n    first_epoch = epoch\\n" + a + "        epoch_start = time.time()\\n")
    a = '''            store_config(os.path.join(args.save_dir, 'config.json'),
                            args, num_epochs, classes)
'''; assert t.count(a) == 1
    t = t.replace(a, a + '''        took = time.time() - epoch_start
        print('Epoch {} took {:.0f} s, learning rate now {:.8f}'.format(epoch, took, optimizer.param_groups[0]['lr']), flush=True)
        stop_at, stop_after = float(os.environ.get('E2E_STOP_AT', 0)), int(os.environ.get('E2E_STOP_AFTER', 0))
        if epoch + 1 < num_epochs and ((stop_at and time.time() + 1.2 * took > stop_at) or (stop_after and epoch + 1 - first_epoch >= stop_after)):
            print('SESSION TIME USED: stopping cleanly after epoch {}'.format(epoch), flush=True)
            sys.exit(75)
        restart = int(os.environ.get('E2E_RESTART_EVERY', 0))
        if epoch + 1 < num_epochs and restart and epoch + 1 - first_epoch >= restart:
            print('FRESH PROCESS after epoch {}'.format(epoch), flush=True)
            sys.exit(76)
''')
    # with two GPUs PyTorch forgets the result of this search after every step and repeats it: 4 times slower, same calculations
    a = "torch.backends.cudnn.benchmark = True"; assert t.count(a) == 1; t = t.replace(a, "torch.backends.cudnn.benchmark = False")
    a = "model.predict(clip['frame'])"; assert t.count(a) == 1; t = t.replace(a, "model.predict(dataset.load_frame_gpu(clip, model.device))")
    assert "E2E_EPOCH_FRAMES" in t and "weights_only=False" in t
    open(p, "w").write(t)
subprocess.run([sys.executable, "-m", "py_compile", p], check=True)
for d in glob.glob(f"{DATA}/cricket_f*"):
    shutil.copytree(d, f"{SPOT}/data/{os.path.basename(d)}", dirs_exist_ok=True)
# take out the clips in LEAVE_OUT
subprocess.run(["chmod", "-R", "u+rwX", f"{SPOT}/data"], check=True)      # copies of Kaggle's input can be read-only
for k in FOLDS:
    gone = []
    for s in ("train", "val", "test"):
        f = f"{SPOT}/data/cricket_f{k}/{s}.json"; E = json.load(open(f)); keep = [e for e in E if e["video"] not in LEAVE_OUT]
        gone += [(s, e["video"]) for e in E if e["video"] in LEAVE_OUT]; json.dump(keep, open(f, "w"), indent=1); print(f"fold {k} {s}: {len(E)} clips, {len(keep)} used")
    print(f"fold {k} left out:", gone); assert sorted(v for _, v in gone) == sorted(LEAVE_OUT)
# check every labelled clip has all its frames
bad = []
for f in glob.glob(f"{SPOT}/data/cricket_f0/*.json"):
    for e in json.load(open(f)):
        n = len(glob.glob(f"{FRAMES}/{e['video']}/*.jpg"))
        if n != e["num_frames"]: bad.append((e["video"], n, e["num_frames"]))
print("clips with missing frames:", bad[:5] if bad else "none"); assert not bad
# continue earlier runs if a previous output was added as an input
for old in [f for r in find("runs") for f in sorted(glob.glob(f"{r}/fold*")) if f.endswith("_smoke") == SMOKE]:
    dst = f"{W}/runs/{os.path.basename(old)}"
    if not os.path.exists(dst):
        shutil.copytree(old, dst); subprocess.run(["chmod", "-R", "u+rwX", dst], check=True); print("continuing from", old)
""")
code("""
import threading
low = [1e9]                                                    # least free memory seen, to warn before a session is killed
def watch():
    while True:
        low[0] = min(low[0], int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1e6); time.sleep(1)
threading.Thread(target=watch, daemon=True).start()
for k in FOLDS:
    save = f"{W}/runs/fold{k}" + ("_smoke" if SMOKE else "")
    if glob.glob(f"{save}/pred-test.*.score.json.gz"): print(f"fold {k}: already done"); continue
    cmd = [sys.executable, "train_e2e.py", f"cricket_f{k}", FRAMES, "-m", "rny002_gsm", "-s", save, "--crop_dim", "0",
           "--batch_size", str(BATCH_SIZE), "-ag", str(ACC_GRAD), "-j", "4"]
    if SMOKE: cmd += ["--num_epochs", "4", "--warm_up_epochs", "1", "--start_val_epoch", "2", "--criterion", "map"]
    else: cmd += ["--num_epochs", str(NUM_EPOCHS)]
    if torch.cuda.device_count() > 1: cmd += ["-mgpu"]
    done = sorted(int(c[-6:-3]) for c in glob.glob(f"{save}/checkpoint_*.pt")); print("finished epochs so far:", len(done))
    env = dict(os.environ, E2E_EPOCH_FRAMES=str(20000 if SMOKE else EPOCH_NUM_FRAMES),
               E2E_STOP_AT=str(SESSION_START + SESSION_HOURS * 3600), E2E_STOP_AFTER=str(STOP_AFTER), E2E_RESTART_EVERY=str(RESTART_EVERY))
    t0 = time.time(); print("running:", " ".join(cmd), flush=True)
    killed = 0
    while True:
        now = json.load(open(f"{save}/loss.json"))[-1]["epoch"] + 1 if os.path.exists(f"{save}/loss.json") else 0
        low[0] = 1e9; r = subprocess.run(cmd + (["--resume"] if now else []), cwd=SPOT, env=env)
        print(f"started at epoch {now}, exit {r.returncode}, least free memory {low[0]:.1f} GB", flush=True)
        if r.returncode == 76: continue
        if r.returncode == -9 and killed < 3: killed += 1; print("KILLED, carrying on from the last finished epoch", flush=True); time.sleep(10); continue
        break
    print(f"fold {k}: exit {r.returncode}, {(time.time()-t0)/3600:.2f} h", flush=True); assert r.returncode in (0, 75)
    ep = [x["epoch"] for x in json.load(open(f"{save}/loss.json"))]; want = 4 if SMOKE else NUM_EPOCHS
    assert ep == list(range(len(ep))), f"epochs missing or repeated: {ep}"
    if r.returncode == 75: print(f"PART DONE: {len(ep)} of {want} epochs. Run the next session with this output as an input."); break
    assert len(ep) == want
    got = json.load(__import__("gzip").open(glob.glob(f"{save}/pred-test.*.score.json.gz")[0], "rt")); test = json.load(open(f"{SPOT}/data/cricket_f{k}/test.json"))
    assert {v: len(s) for v, s in got.items()} == {e["video"]: e["num_frames"] for e in test}, "test scores incomplete"
    print(f"FOLD {k} COMPLETE: {len(ep)} epochs, scores for all {len(test)} test clips")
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
shutil.rmtree(SPOT, ignore_errors=True)
print("Download the results folder (Output tab) and run score_e2e.py on it.")
""")
for c in cells: c["source"] = c["source"].replace("@FOLD@", str(O.fold)).replace("@SMOKE@", str(O.mode == "smoke")).replace("@STOP@", str(O.stop_after)).replace("@HOURS@", str(O.hours)).replace("@LEAVE@", json.dumps(O.leave_out))
for i, c in enumerate(cells): c["id"] = f"cell{i}"
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(O.out, "w"), indent=1); print("notebook written")
