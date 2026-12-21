"""Does seeing the foot help?  py -3.13 ../scripts/foot_pictures/feet_img_test.py .. dense_feat.csv feet_img --workers 5   (run inside work/)
Adds, to the 16 body features and 24 foot columns, what a frozen DINOv2-small network sees in a picture cut out around each foot (feet_images.py).
For each held-out bowler, a logistic regression turns the two 384-number descriptions at frames -4, 0 and +4 into five phase probabilities.
The forest is trained on probabilities made for bowlers the regression had not seen (5 groups of bowlers), so nothing about the held-out bowler
is used. One design and one penalty (C = 0.001), both fixed before the run. Same forest settings, training frames and scoring as feet_test.py.
Also saved: events from the pictures alone (the regression's own probabilities)."""
import os, json, time, glob
import feet_test as ft
from feet_test import hyb, A, D, F, windows, events, feet
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
E = {}
def images():
    feet()
    for v in D: E[v] = np.load(f"img/{v}.npy").astype(np.float32).reshape(len(D[v]["fr"]), 768)
def ctx(v):
    X = E[v]; n = len(X); i = np.arange(n); return np.concatenate([X[np.clip(i + d, 0, n - 1)] for d in (-4, 0, 4)], 1)
def probe(tr):
    from sklearn.linear_model import LogisticRegression
    X = np.concatenate([ctx(v)[D[v]["mask"]] for v in tr]); y = np.concatenate([D[v]["y"][D[v]["mask"]] for v in tr]); mu, sd = X.mean(0), X.std(0) + 1e-6
    m = LogisticRegression(C=0.001, class_weight="balanced", max_iter=300).fit((X - mu) / sd, y)
    def pred(v):
        p = np.zeros((len(E[v]), 5), np.float32); p[:, m.classes_] = m.predict_proba((ctx(v) - mu) / sd); return p
    return pred
def run(job):
    b, seed = job; path = f"{A.out}/img_s{seed}_{b}.json"
    if os.path.exists(path): return 0
    t0 = time.time(); tr = [v for v in D if D[v]["b"] != b]; te = [v for v in D if D[v]["b"] == b]; S = {}; rest = sorted({D[v]["b"] for v in tr})
    for g in range(5):
        h = set(rest[g::5]); q = probe([v for v in tr if D[v]["b"] not in h]); S.update({v: q(v) for v in tr if D[v]["b"] in h})
    q = probe(tr); S.update({v: q(v) for v in te}); X = lambda v: np.concatenate([windows(D[v]["X"]), windows(F[v]), windows(S[v])], 1)
    p = hyb.fit_forest(np.concatenate([X(v)[D[v]["mask"]] for v in tr]), np.concatenate([D[v]["y"][D[v]["mask"]] for v in tr]), seed, 400); out = {}
    for v in te:
        r = p(X(v)); out[v] = {"dense": events(D[v]["fr"], r), "acc": float((r.argmax(1) == D[v]["y"]).mean()), "pictures_only": events(D[v]["fr"], S[v].astype(float))}
    json.dump(out, open(path + ".tmp", "w")); os.replace(path + ".tmp", path); return time.time() - t0
def score():
    lab = pd.read_csv(A.proj + "/data/labels.csv").set_index("video"); EV = ["bfc", "ffc", "release"]
    def get(pat): r = {}; [r.update(json.load(open(p))) for p in glob.glob(pat)]; return r
    new = get(A.out + "/img_s0_*.json"); old = get("feet/feet_s0_*.json"); idx = sorted(old); assert len(new) == len(idx); own = lab.bowler.loc[idx].values; H = {}
    for n, r, k in (("heel/toe", old, "dense"), ("pictures only", new, "pictures_only"), ("heel/toe + pictures", new, "dense")):
        e = np.array([[np.nan if q is None else q - lab.loc[v, x] for q, x in zip(r[v][k], EV)] for v in idx], float); H[n] = h = (np.abs(e) <= 3).astype(float)
        print(f"{n:22s} BFC {100*h[:,0].mean():.1f}  FFC {100*h[:,1].mean():.1f}  release {100*h[:,2].mean():.1f}  both {100*(h[:,0]*h[:,1]).mean():.1f}  BFC MAE {np.nanmean(abs(e[:,0])):.2f}  missing {int(np.isnan(e).any(1).sum())}")
    g = [np.flatnonzero(own == b) for b in sorted(set(own))]; J = np.random.default_rng(0).integers(0, len(g), (20000, len(g))); z = np.array([len(i) for i in g])
    for j, x in enumerate(EV):
        d = H["heel/toe + pictures"][:, j] - H["heel/toe"][:, j]; s = np.array([d[i].sum() for i in g]); q = 100 * s[J].sum(1) / z[J].sum(1)
        print(f"  adding pictures {x:8s}{100*d.mean():+6.1f} pts [{np.percentile(q,2.5):+.1f}, {np.percentile(q,97.5):+.1f}]   bowlers better/worse {int((s>0).sum())}/{int((s<0).sum())}")
    print(pd.DataFrame({"b": own, "heel_toe": H["heel/toe"][:, 0], "pictures_only": H["pictures only"][:, 0], "both": H["heel/toe + pictures"][:, 0]}).groupby("b").agg(["sum"]).astype(int).to_string())
if __name__ == "__main__":
    images(); os.makedirs(A.out, exist_ok=True); t0 = time.time()
    with ProcessPoolExecutor(A.workers, initializer=images) as ex:
        for i, f in enumerate(as_completed([ex.submit(run, (b, 0)) for b in sorted({d["b"] for d in D.values()})]), 1): print(i, f"{f.result():.0f}s {(time.time()-t0)/60:.1f}m", end="  ", flush=True)
    print(); score()
