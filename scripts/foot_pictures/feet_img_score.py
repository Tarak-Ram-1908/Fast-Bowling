"""Foot pictures, five runs (seeds 0-4), against the heel/toe model with the same seeds.  py -3.13 ../scripts/foot_pictures/feet_img_score.py [PROJECT] [SECOND_MARKS]   (run inside work/; PROJECT defaults to ..)
SECOND_MARKS: the second annotator's labels_second.csv, if you have it (not in the repository)."""
import sys, os, json, glob, numpy as np, pandas as pd
P = sys.argv[1] if len(sys.argv) > 1 else ".."; L = ""; lab = pd.read_csv(P + "/data/labels.csv").set_index("video"); EV = ["bfc", "ffc", "release"]
sec = pd.read_csv(sys.argv[2]).set_index("video") if len(sys.argv) > 2 else None
def get(p):
    r = {}; [r.update(json.load(open(f))) for f in glob.glob(L + p)]; return r
def err(r, V, k, ref=lab): return np.array([[np.nan if q is None else q - ref.loc[v, e] for q, e in zip(r[v][k], EV)] for v in V], float)
def hit(e): h = abs(e) <= 3; return np.column_stack([h, h[:, 0] & h[:, 1]]).astype(float)
R_old = [get(f"feet/feet_s{s}_*.json") for s in range(5)]; R_new = [get(f"feet_img/img_s{s}_*.json") for s in range(5)]
V = sorted(R_old[0]); assert all(len(r) == len(V) for r in R_old + R_new); own = lab.bowler.loc[V].values
S = {"heel/toe": (R_old, "dense"), "pictures only": (R_new, "pictures_only"), "heel/toe + pictures": (R_new, "dense")}; H = {}; E = {}
for n, (R, k) in S.items():
    E[n] = [err(r, V, k) for r in R]; per = [hit(e) for e in E[n]]; H[n] = np.mean(per, 0); m = 100 * H[n].mean(0)
    print(f"{n:22s} BFC {m[0]:.1f}  FFC {m[1]:.1f}  release {m[2]:.1f}  both {m[3]:.1f}  | BFC per run {[round(100*p[:,0].mean(),1) for p in per]}  MAE frames " + " ".join(f"{np.mean([np.nanmean(abs(e[:, j])) for e in E[n]]):.2f}" for j in range(3)) + f"  missing {sum(int(np.isnan(e).any(1).sum()) for e in E[n])}")
g = [np.flatnonzero(own == b) for b in sorted(set(own))]; J = np.random.default_rng(0).integers(0, len(g), (20000, len(g))); z = np.array([len(i) for i in g])
for j, x in enumerate(EV + ["both"]):
    d = H["heel/toe + pictures"][:, j] - H["heel/toe"][:, j]; s = np.array([d[i].sum() for i in g]); q = 100 * s[J].sum(1) / z[J].sum(1)
    print(f"  adding pictures {x:8s}{100*d.mean():+6.1f} [{np.percentile(q,2.5):+.1f}, {np.percentile(q,97.5):+.1f}]  bowlers better/worse {(s>1e-9).sum()}/{(s<-1e-9).sum()}")
pr = [100 * (hit(b)[:, 0].mean() - hit(a)[:, 0].mean()) for a, b in zip(E["heel/toe"], E["heel/toe + pictures"])]; print("  BFC gain in each run:", [round(x, 1) for x in pr])
T = [] if sec is None else [v for v in sec.index if v in V]; print(len(T), "clips marked twice")
for n, (R, k) in (S.items() if T else []): print(f"  {n:22s} against first, then second annotator:", *[" ".join(f"{100*np.mean([hit(err(r, T, k, ref))[:, j].mean() for r in R]):.1f}" for j in range(3)) for ref in (lab, sec)], sep="  ")
t = pd.DataFrame({"b": own, "clips": 1, "heel_toe": H["heel/toe"][:, 0], "pictures_only": H["pictures only"][:, 0], "both": H["heel/toe + pictures"][:, 0]}).groupby("b").agg({"clips": "sum", "heel_toe": "mean", "pictures_only": "mean", "both": "mean"})
print((t.assign(**{c: 100 * t[c] for c in ["heel_toe", "pictures_only", "both"]})).round(0).astype(int).T.to_string())
weak = ["Anirudh", "Jaswanth", "Junior4", "Jyothir"]; k = ~np.isin(own, weak)
for n in S: print(f"  {n:22s} four weak bowlers {100*H[n][~k,0].mean():.1f}   other 20 {100*H[n][k,0].mean():.1f}")
