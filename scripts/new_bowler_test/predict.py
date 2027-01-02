"""Run the frozen models on the new clips.  Started by run_test.py, not by hand.   predict.py FOLDER FROZEN
It never sees the hand marks: FOLDER/data/labels.csv, made by run_test.py, has 0 in place of every mark."""
import os, sys, json, glob
import common as C
folder, frozen = (os.path.abspath(x).replace("\\", "/") for x in sys.argv[1:3]); T = C.paper_code(folder, folder + "/dense_feat.csv", folder)
import numpy as np, pandas as pd, joblib
lab = pd.read_csv(folder + "/data/labels.csv"); assert (lab[["bfc", "ffc", "release", "runup_start", "ft_end"]] == 0).all().all(), "marks must be hidden"
T.images(); D, F, E = T.D, T.F, T.E; z = joblib.load(frozen + "/pictures.joblib"); rows = []; X = {}
def proba(m, A, kind=float): p = np.zeros((len(A), 5), kind); p[:, m.classes_] = m.predict_proba(A); return p
for v in D:
    S = proba(z["m"], (T.ctx(v) - z["mu"]) / z["sd"], np.float32); a = T.windows(D[v]["X"]); b = T.windows(F[v]); X[v] = {"M0": a, "M1": np.concatenate([a, b], 1), "M2": np.concatenate([a, b, T.windows(S)], 1)}
for path in sorted(glob.glob(frozen + "/M?_s*.joblib")):
    name, seed = os.path.basename(path)[:-7].split("_s"); m = joblib.load(path)
    for v in lab.video:
        ev = T.events(D[v]["fr"], proba(m, X[v][name])) if v in D else [None] * 3      # no pose at all: every event is missing, and counts as wrong
        rows.append([v, name, int(seed)] + ev)
    print("done", name, seed, flush=True); del m
pd.DataFrame(rows, columns=["video", "model", "seed", "bfc", "ffc", "release"]).astype({k: "Int64" for k in ("bfc", "ffc", "release")}).to_csv(folder + "/events.csv", index=False)
