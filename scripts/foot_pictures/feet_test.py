"""Do heel and toe points help?  py -3.13 ../scripts/foot_pictures/feet_test.py .. dense_feat.csv feet --workers 6   (run inside work/, see README.md)
The published 16 features never include the heel or toe points. This adds 24 foot columns (position relative to hip and ground, and
frame-to-frame motion, for ankle, heel and toe of the front and back foot) with the same +-5 window, and repeats the every-frame
leave-one-bowler-out test with the same forest settings, training frames and scoring. One feature set, fixed before this run; it was
first tried in a simpler test near the hand marks on the same clips, so the result is exploratory until repeated on new bowlers."""
import os, json, time, glob
import hyb
from hyb import A, D, windows, events, load
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
F = {}
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0").split(",")]      # SEEDS=1,2,3,4 repeats the run with other random seeds
def feet():
    load()
    use = ["video", "frame", "width", "height"] + [a + str(i) for i in (11, 12, 23, 24, 27, 28, 29, 30, 31, 32) for a in "xy"]
    for v, q in pd.read_csv(A.proj + "/data/keypoints_all.csv", usecols=use).groupby("video"):
        if v not in D: continue
        q = q.set_index("frame").reindex(D[v]["fr"]); W = (q.width / q.height).values
        P = lambda i: np.column_stack([q[f"x{i}"].values * W, q[f"y{i}"].values])
        hip = (P(23) + P(24)) / 2; T = np.nanmedian(np.linalg.norm((P(11) + P(12)) / 2 - hip, axis=1)); hx = np.nan_to_num(hip[:, 0])
        s = np.sign(np.polyfit(np.arange(len(hx)), hx, 1)[0])
        a = [np.nan_to_num(P(i) / T * [s, 1]) for i in (27, 28, 29, 30, 31, 32)]; lead = (a[0][:, 0] >= a[1][:, 0])[:, None]
        r = np.concatenate([np.where(lead, a[0], a[1]), np.where(lead, a[2], a[3]), np.where(lead, a[4], a[5]),
                            np.where(lead, a[1], a[0]), np.where(lead, a[3], a[2]), np.where(lead, a[5], a[4])], 1)
        pos = r.copy(); pos[:, 1::2] -= np.percentile(np.concatenate([a[4][:, 1], a[5][:, 1]]), 95); pos[:, 0::2] -= hx[:, None] * s / T
        F[v] = np.concatenate([pos, np.gradient(r, axis=0) * 10], 1).astype(np.float32)
def run(job):
    b, seed = job; path = f"{A.out}/feet_s{seed}_{b}.json"
    if os.path.exists(path): return 0
    t0 = time.time(); X = lambda v: np.concatenate([windows(D[v]["X"]), windows(F[v])], 1)
    tr = [v for v in D if D[v]["b"] != b]; te = [v for v in D if D[v]["b"] == b]
    p = hyb.fit_forest(np.concatenate([X(v)[D[v]["mask"]] for v in tr]), np.concatenate([D[v]["y"][D[v]["mask"]] for v in tr]), seed, 400); out = {}
    for v in te: q = p(X(v)); out[v] = {"dense": events(D[v]["fr"], q), "acc": float((q.argmax(1) == D[v]["y"]).mean())}
    json.dump(out, open(path + ".tmp", "w")); os.replace(path + ".tmp", path); return time.time() - t0
def score():
    lab = pd.read_csv(A.proj + "/data/labels.csv").set_index("video"); EV = ["bfc", "ffc", "release"]
    def get(pat): r = {}; [r.update(json.load(open(p))) for p in glob.glob(pat)]; return r
    sets = {"published forest": get("fits/forest_sparse_s0_*_-1.json"), "forest, 16 features": get("fits/forest_dense_s0_*_-1.json"), "forest, 16 + heel/toe": get(A.out + "/feet_s0_*.json")}
    idx = sorted(sets["published forest"]); own = lab.bowler.loc[idx].values; H = {}
    for n, r in sets.items():
        assert len(r) == len(idx), (n, len(r)); e = np.array([[np.nan if q is None else q - lab.loc[v, x] for q, x in zip(r[v]["dense"], EV)] for v in idx], float)
        h = np.abs(e) <= 3; H[n] = np.column_stack([h, h[:, 0] & h[:, 1]]).astype(float)
        print(f"{n:24s} BFC {100*h[:,0].mean():.1f}  FFC {100*h[:,1].mean():.1f}  release {100*h[:,2].mean():.1f}  both {100*H[n][:,3].mean():.1f}  acc {100*np.mean([r[v]['acc'] for v in idx]):.1f}  BFC MAE {np.nanmean(abs(e[:,0])):.2f}  no block {int(np.isnan(e).any(1).sum())}")
    g = [np.flatnonzero(own == b) for b in sorted(set(own))]; J = np.random.default_rng(0).integers(0, len(g), (20000, len(g)))
    for base in ("published forest", "forest, 16 features"):
        for j, x in enumerate(EV + ["both"]):
            d = H["forest, 16 + heel/toe"][:, j] - H[base][:, j]; s = np.array([d[i].sum() for i in g]); z = np.array([len(i) for i in g]); q = 100 * s[J].sum(1) / z[J].sum(1)
            print(f"  heel/toe - {base:22s}{x:8s}{100*d.mean():+6.1f} pts [{np.percentile(q,2.5):+.1f}, {np.percentile(q,97.5):+.1f}]   bowlers better/worse {int((s>0).sum())}/{int((s<0).sum())}")
if __name__ == "__main__":
    feet(); os.makedirs(A.out, exist_ok=True); bs = sorted({d["b"] for d in D.values()}); t0 = time.time()
    with ProcessPoolExecutor(A.workers, initializer=feet) as ex:
        for i, f in enumerate(as_completed([ex.submit(run, (b, s)) for s in SEEDS for b in bs]), 1): f.result(); print(i, f"{(time.time()-t0)/60:.1f}m", end="  ", flush=True)
    print(); score()
