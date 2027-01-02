"""Score E2E-Spot's test predictions the same way as the forest.  Run from the project folder:
    py -3.13 scripts/e2e_spot/score_e2e.py work/e2e RESULTS [--forest work/feet_img6]
RESULTS holds fold0 ... fold5, each with the pred-test.<epoch>.score.json.gz that train_e2e.py saved (the notebook copies them).
Each clip has exactly one of each event, so an event is the frame where its score is highest ("argmax").  Also shown: the best
ordered triple (back foot before front foot before release).  Correct = within 3 frames of the hand mark, as for the forest.
With --forest, the forest's five-run results on the same clips are shown beside it, with the change and a 95% interval over
bowlers.  Use the folder from forest_6fold.py (f6_s*.json): same 6 folds, 20 bowlers for both methods (E2E-Spot trains on 17 of them and
picks its epoch on 3).  The leave-one-bowler-out folder (img_s*.json, 23 bowlers) also works, but favours the forest."""
import os, sys, glob, gzip, json, argparse
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("e2e"); ap.add_argument("results"); ap.add_argument("--forest"); A = ap.parse_args()
EV = ["bfc", "ffc", "release"]; lab = pd.read_csv("data/labels.csv").set_index("video")
clips = json.load(open(f"{A.e2e}/clips.json")); folds = json.load(open(f"{A.e2e}/folds.json"))

def ordered(S):
    """Best b < f < r by summed log score."""
    L = np.log(np.clip(S[:, 1:4], 1e-9, 1)); n = len(L); best = (-np.inf, None)
    pb = np.maximum.accumulate(L[:, 0]); pbi = np.array([int(np.argmax(L[:i + 1, 0])) for i in range(n)])
    sr = np.maximum.accumulate(L[::-1, 2])[::-1]; sri = np.array([i + int(np.argmax(L[i:, 2])) for i in range(n)])
    for f in range(1, n - 1):
        s = pb[f - 1] + L[f, 1] + sr[f + 1]
        if s > best[0]: best = (s, (pbi[f - 1], f, sri[f + 1]))
    return list(best[1])

P = {"argmax": {}, "ordered": {}}
for fd in folds:
    k = fd["fold"]; f = sorted(glob.glob(f"{A.results}/fold{k}/pred-test.*.score.json.gz"))
    if not f: print(f"fold {k}: no results yet"); continue
    assert len(f) == 1, f; sc = json.load(gzip.open(f[0], "rt"))
    for v, s in sc.items():
        S = np.array(s, float); c = clips[v]; assert len(S) == c["num_frames"], v
        P["argmax"][c["file"]] = [int(np.argmax(S[:, j])) + c["first"] for j in (1, 2, 3)]
        P["ordered"][c["file"]] = [int(x) + c["first"] for x in ordered(S)]
V = sorted(v for v in P["argmax"] if lab.usable[v] == 1)     # clips left out of our final data are not scored
print(len(V), "clips scored from", len({clips[k]["bowler"] for k in clips if clips[k]["file"] in V}), "bowlers")
if not V: sys.exit()
own = lab.bowler.loc[V].values; g = [np.flatnonzero(own == b) for b in sorted(set(own))]
J = np.random.default_rng(0).integers(0, len(g), (20000, len(g))); z = np.array([len(i) for i in g])
def hits(pred): e = np.array([[np.nan if p is None else p - lab.loc[v, x] for p, x in zip(pred[v], EV)] for v in V], float); h = (abs(e) <= 3); return np.column_stack([h, h[:, 0] & h[:, 1]]).astype(float), e
def show(n, h, e): print(f"{n:28s} BFC {100*h[:,0].mean():.1f}  FFC {100*h[:,1].mean():.1f}  release {100*h[:,2].mean():.1f}  both {100*h[:,3].mean():.1f}  MAE frames " + " ".join(f"{np.nanmean(abs(e[:, j])):.2f}" for j in range(3)))
H = {}
for n in P: H["E2E-Spot " + n], e = hits(P[n]); show("E2E-Spot " + n, H["E2E-Spot " + n], e)
if A.forest:
    R = []
    for s in range(5):
        r = {}; [r.update(json.load(open(p))) for p in glob.glob(f"{A.forest}/f6_s{s}_*.json") or glob.glob(f"{A.forest}/img_s{s}_*.json")]; R.append(r)
    R = [r for r in R if r]; hs = [hits({v: r[v]["dense"] for v in V}) for r in R]; H["forest"] = np.mean([h for h, _ in hs], 0)
    show(f"forest, heel/toe + pictures ({len(R)})", H["forest"], np.mean([abs(e) for _, e in hs], 0))
    for n in ("E2E-Spot argmax", "E2E-Spot ordered"):
        for j, x in enumerate(EV + ["both"]):
            d = H[n][:, j] - H["forest"][:, j]; s = np.array([d[i].sum() for i in g]); q = 100 * s[J].sum(1) / z[J].sum(1)
            print(f"  {n} minus forest {x:8s}{100*d.mean():+6.1f} [{np.percentile(q,2.5):+.1f}, {np.percentile(q,97.5):+.1f}]  bowlers better/worse {(s>1e-9).sum()}/{(s<-1e-9).sum()}")
t = pd.DataFrame({"b": own, **{n: H[n][:, 0] for n in H}}).groupby("b").mean().mul(100).round(0).astype(int)
print("BFC per bowler (%):"); print(t.T.to_string())
