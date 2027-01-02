"""Train the three frozen models of paper/new_bowler_protocol.md (M0, M1, M2) once on all current bowlers, and write their fingerprints.
    py -3.13 scripts/new_bowler_test/freeze.py                                   (from the project folder, before any new bowler is filmed)
    py -3.13 scripts/new_bowler_test/freeze.py --leave-out Junior5 --seeds 0,1 --out DIR     (rehearsal: one current bowler plays the new one)
Same functions, settings and training frames as scripts/foot_pictures/ (the paper's foot table); the only difference is that no bowler is held out.
The models go to new_bowlers/frozen/ (not in git, too large).  frozen_models.json, next to this script, is in git: it holds the SHA-256 of every
model and of every file the test uses, so anyone can see that nothing was changed after the new bowlers were filmed."""
import os, sys, json, time, argparse, datetime, gc, inspect
import common as C
ap = argparse.ArgumentParser(); ap.add_argument("--leave-out"); ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--out"); ap.add_argument("--jobs", type=int, default=7); ap.add_argument("--no-manifest", action="store_true", help="train only; run again without it to write frozen_models.json")
ap.add_argument("--data", default=C.ROOT + "/experiments/leak_test", help="folder with dense_feat.csv and img/"); O = ap.parse_args()
OUT = os.path.abspath(O.out or C.FROZEN); real = not (O.leave_out or O.out); SEEDS = [int(s) for s in O.seeds.split(",")]
if real and os.path.exists(C.MANIFEST): sys.exit("frozen_models.json already exists. The models are frozen; they are not trained again.")
os.makedirs(OUT, exist_ok=True); T = C.paper_code(C.ROOT, O.data + "/dense_feat.csv", O.data)
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
T.images(); D, F, hyb = T.D, T.F, T.hyb; tr = sorted(v for v in D if D[v]["b"] != O.leave_out); rest = sorted({D[v]["b"] for v in tr}); t0 = time.time()
mask = lambda f: np.concatenate([f(v)[D[v]["mask"]] for v in tr]); y = mask(lambda v: D[v]["y"]); print(len(tr), "clips,", len(rest), "bowlers,", len(y), "training frames", flush=True)
if real: assert (len(tr), len(rest)) == (266, 24)
say = lambda *a: print(f"{(time.time() - t0) / 60:5.1f} min", *a, flush=True)
def model_of(pred): return dict(zip(pred.__code__.co_freevars, (c.cell_contents for c in pred.__closure__)))     # the fitted parts inside probe()'s answer
def save(obj, name): joblib.dump(obj, f"{OUT}/{name}.joblib", compress=3); say("saved", name)
# what the paper's forest is, read from its own code, so the settings here cannot drift from it
src = inspect.getsource(hyb.fit_forest); assert 'RandomForestClassifier(trees, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=1)' in src
def forest(X, seed, name):
    if os.path.exists(f"{OUT}/{name}.joblib"): return say("already there", name)
    m = RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=O.jobs).fit(X, y); m.n_jobs = 1; save(m, name); del m; gc.collect()
W = {v: T.windows(D[v]["X"]) for v in D}; X0 = mask(W.get)
for s in SEEDS: forest(X0, s, f"M0_s{s}")
XF = {v: T.windows(F[v]) for v in D}; X1 = np.concatenate([X0, mask(XF.get)], 1); del X0
for s in SEEDS: forest(X1, s, f"M1_s{s}")
if not os.path.exists(OUT + "/S.npz"):
    S = {}
    for g in range(5):                                                   # the forest learns from picture answers made for bowlers the picture part had not seen
        h = set(rest[g::5]); q = T.probe([v for v in tr if D[v]["b"] not in h]); S.update({v: q(v) for v in tr if D[v]["b"] in h}); say("picture part, group", g + 1, "of 5")
    q = T.probe(tr); p = model_of(q); save({"m": p["m"], "mu": p["mu"], "sd": p["sd"]}, "pictures"); np.savez(OUT + "/S.tmp.npz", **S); os.replace(OUT + "/S.tmp.npz", OUT + "/S.npz"); del q, p
z = np.load(OUT + "/S.npz"); S = {v: z[v] for v in z.files}; X2 = np.concatenate([X1, mask(lambda v: T.windows(S[v]))], 1); del X1; gc.collect()
for s in SEEDS: forest(X2, s, f"M2_s{s}")
if real and not O.no_manifest:
    names = ["pictures"] + [f"{m}_s{s}" for m in ("M0", "M1", "M2") for s in SEEDS]
    json.dump({"frozen": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "trained_on": f"{len(tr)} clips of {len(rest)} bowlers, {len(y)} frames",
               "versions": C.versions(), "models": {n: C.sha(f"{OUT}/{n}.joblib") for n in names}, "files": C.file_hashes()}, open(C.MANIFEST, "w"), indent=1)
say("ALL DONE")
