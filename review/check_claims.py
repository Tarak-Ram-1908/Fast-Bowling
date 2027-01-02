"""Recomputes the paper's numbers from saved raw files and compares them with the text of paper/paper.tex.
Run from the project folder:  py -3.13 review/check_claims.py
MATCH = the printed number equals the recomputed one at the paper's own rounding (bootstrap limits: within 0.6).
ATTACK = it does not, or the sentence is no longer in the paper."""
import re, json, glob, sys, functools
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
T = re.sub(r"\s+", " ", open("paper/paper.tex", encoding="utf8").read())
N = r"([+-]?[\d.]+)"; bad = 0; tot = 0
def chk(name, pat, vals, tol=None):
    """pat: literal text with # where a number stands."""
    global bad, tot
    vals = [float(v) for v in np.atleast_1d(np.array(vals, float))]
    rx = re.sub(r"\s+", " ", pat); rx = re.escape(rx).replace(r"\#", N).replace(r"\ ", r"\s*")
    m = re.search(rx, T); tot += 1
    if not m: bad += 1; print(f"ATTACK  {name}: sentence not found | recomputed {np.round(vals,2).tolist()}"); return
    g = m.groups(); assert len(g) == len(vals), (name, g, vals); out = []
    for s, v in zip(g, vals):
        s = s.rstrip("."); d = len(s.split(".")[1]) if "." in s else 0
        out.append(abs(float(s) - v) <= (tol if tol is not None else 0.5 * 10**-d + 1e-6))
    ok = all(out); bad += not ok
    print(f"{'MATCH ' if ok else 'ATTACK'}  {name}: paper {[x.rstrip('.') for x in g]} | recomputed {np.round(vals,3).tolist()}")
rng = np.random.default_rng(7); E = ["bfc", "ffc", "release"]
L = pd.read_csv("data/labels.csv"); LV = L.set_index("video"); own = LV.bowler
def boot(d, b, B=20000):
    g = pd.DataFrame({"b": np.asarray(b), "d": np.asarray(d, float)}).groupby("b").d.agg(["sum", "size"]).values
    j = rng.integers(0, len(g), (B, len(g))); return np.percentile(100 * g[j, 0].sum(1) / g[j, 1].sum(1), [2.5, 97.5]).tolist()
def hits(f, t=3):
    h = pd.DataFrame({e: ((f[f"pred_{e}"] - f[f"true_{e}"]).abs() <= t).astype(float) for e in E}); h["both"] = h.bfc * h.ffc; return h

print("\n== Data set")
u = L[L.usable == 1]; x = L[L.usable != 1]; c = x.bowler.value_counts(); one = x[x.bowler == c.index[0]]
chk("clips", r"The dataset has # clips of # bowlers", [len(L), L.bowler.nunique()]); chk("clips used", r"We use # clips and left out #.", [len(u), len(x)])
fr = pd.read_csv("data/features.csv", usecols=["video", "bowler"]); FL = pd.read_csv("data/frame_labels.csv", usecols=["video"])
print("  reasons saved:", int(x.notes.notna().sum()), "| most from one bowler:", int(c.iloc[0]), "| of these release before FFC:", int((one.release < one.ffc).sum()), "| used clips with that order:", int((u.release < u.ffc).sum()))
f = pd.read_csv("data/events_forest.csv"); H = hits(f); n = len(f); used = set(f.video); xb = set(x.bowler)
chk("all left-out clips as failures", r"from #\%, #\% and #\% to #\%, #\% and #\%", [100*H.release.mean(), 100*H.ffc.mean(), 100*H.bfc.mean()] + [100*H[e].sum()/(n+len(x)) for e in ("release", "ffc", "bfc")])
lg = pd.read_csv("data/legality.csv"); print("  legal rows:", len(lg), lg.legal.value_counts().to_dict(), "| same clips as usable:", set(lg.video) == set(u.video))
chk("legal", r"All # deliveries were judged legal", [(lg.legal == 1).sum()])
try:
    R = pd.read_csv("work/review/gaps.csv"); R["video"] = "VID" + R.video.astype(str) + ".mp4"; g = R[R.gaps > 0]; fp = pd.to_numeric(LV.fps)[g.video]
    chk("missing frames", r"clips have # to # frames missing, which lowers their mean rate to #--#\,fps", [g.frames_lost.min(), g.frames_lost.max(), fp.min(), fp.max()]); print("  clips with missing frames:", len(g))
    I = set(R[(R.gaps_in_delivery > 0) & R.video.isin(used)].video); print("  evaluated clips with a jump inside the delivery:", len(I)); K = H[~f.video.isin(I)]
    chk("without these clips", r"Table~\ref{tab:events} are #\%, #\% and #\%", [100*K.release.mean(), 100*K.ffc.mean(), 100*K.bfc.mean()])
except FileNotFoundError: print("  gaps.csv missing: run work/review/gaps.py (reads the videos)")
al = pd.read_csv("data/predictions_all.csv"); P = al
print("  labelled frames in frame_labels.csv:", len(FL), "| paper 33{,}254 |", "MATCH" if len(FL) == 33254 else "ATTACK"); print("  training frames (24 bowlers):", len(P), "| paper 27{,}644 |", "MATCH" if len(P) == 27644 else "ATTACK")

print("\n== Table events, text, simple rule")
for lab_, e in (("Release", "release"), ("FFC", "ffc"), ("BFC", "bfc")):
    d = (f[f"pred_{e}"] - f[f"true_{e}"]).abs(); chk("Table I " + lab_, lab_ + r" & # & # & #\% & #\% & #\% \\", [d.mean(), d.mean() / .12] + [100 * (d <= t).mean() for t in (1, 3, 5)])
chk("both contacts", r"both contacts fall within 3 frames on #\% (# of #)", [100 * H.both.mean(), H.both.sum(), n])
for e, pat in (("bfc", r"a 95\% interval of #\% to #\%. Three"), ("release", r"intervals are #\% to #\% for release"), ("ffc", r"for release and #\% to #\% for FFC")): chk("interval " + e, pat, boot(H[e], f.bowler), .6)
z = H.bfc.groupby(f.bowler).agg(["sum", "size"]); z0 = z[z["sum"] == 0]; chk("no BFC bowlers", r"Three bowlers (# clips) have no BFC within 3 frames, while the other # reach #\%", [z0["size"].sum(), 24 - len(z0), 100 * z["sum"].sum() / (z["size"].sum() - z0["size"].sum())])
def rule(e):
    gap = {b: (f[f.bowler != b].true_release - f[f.bowler != b][f"true_{e}"]).median() for b in f.bowler.unique()}; return ((f.pred_release - f.bowler.map(gap) - f[f"true_{e}"]).abs() <= 3).astype(float)
rb, rf = rule("bfc"), rule("ffc"); chk("simple rule", r"finds FFC on #\% of deliveries against #\% for the forest, but BFC on #\% against #\% (a difference of $#$ points, 95\% interval over bowlers $#$ to $#$)", [100*rf.mean(), 100*H.ffc.mean(), 100*rb.mean(), 100*H.bfc.mean(), 100*(H.bfc-rb).mean()] + boot(H.bfc - rb, f.bowler), .6)

print("  bowlers with no BFC within 3 frames:", len(z0), "(paper: three)")
chk("abstract, forest", r"of the hand mark on #\% of deliveries and FFC on #\%, but BFC on only #\%, little better than the #\% of", [100*H.release.mean(), 100*H.ffc.mean(), 100*H.bfc.mean(), 100*rb.mean()])
chk("conclusion, forest", r"25\,ms on #\% of deliveries and FFC on #\%, with", [100*H.release.mean(), 100*H.ffc.mean()]); chk("conclusion, BFC", r"weak event at #\%, close to", [100*H.bfc.mean()])
chk("results text", r"is found within 3 frames on #\% of deliveries with a mean error of #\,ms, and FFC on #\%. BFC reaches #\%", [100*H.release.mean(), (f.pred_release - f.true_release).abs().mean()/.12, 100*H.ffc.mean(), 100*H.bfc.mean()])
print("\n== Two annotators")
S = pd.read_csv("experiments/second_annotator/labels_second.csv").set_index("video"); v = [q for q in S.index if q in used]; fi = f.set_index("video").loc[v]
print("  clips", len(v), "bowlers", own[v].nunique())
for nm, e in (("Release", "release"), ("FFC", "ffc"), ("BFC", "bfc")):
    d = (S.loc[v, e] - LV.loc[v, e]).abs(); q = (fi[f"pred_{e}"] - LV.loc[v, e]).abs() <= 3; q2 = (fi[f"pred_{e}"] - S.loc[v, e]).abs() <= 3
    chk("Table II " + nm, nm + r" & #\% & #\% & #\% & # & #\% \\", [100*(d == 0).mean(), 100*(d <= 1).mean(), 100*(d <= 3).mean(), d.mean(), 100*q.mean()]); print(f"    {nm}: against second annotator {100*q2.mean():.1f}%, differences above 2 frames: {sorted(d[d > 2].tolist())}")

db_, fb_ = (S.loc[v, "bfc"] - LV.loc[v, "bfc"]).abs(), (fi.pred_bfc - LV.loc[v, "bfc"]).abs() <= 3
chk("agreement text", r"agree on BFC within 3 frames on #\% of clips and within one frame on #\%, nearly as often as on FFC, while the forest reaches #\%", [100*(db_ <= 3).mean(), 100*(db_ <= 1).mean(), 100*fb_.mean()])
chk("agreement, abstract", r"agree on BFC within 3 frames on #\% of clips, so the marks", [100*(db_ <= 3).mean()]); chk("agreement, conclusion", r"agree on BFC within 3 frames on #\% of clips, so there", [100*(db_ <= 3).mean()]); chk("the separate run", r"gives it #\% because that is a separate run", [100*fb_.mean()])
print("\n== Window ablation and seven models (sampled frames)")
A = pd.read_csv("data/ev_nostack.csv"); HA = hits(A); Q = pd.read_csv("data/pred_nostack.csv"); ms = lambda y: (y.pred_release - y.true_release).abs().mean() / .12
chk("accuracy", r"Per-frame accuracy & #\% & \textbf{#\%}", [100*(Q.phase == Q.pred_forest).mean(), 100*(P.phase == P.pred_forest).mean()])
for nm, e in (("Release within 3 frames", "release"), ("FFC within 3 frames", "ffc"), ("BFC within 3 frames", "bfc"), ("Both contacts within 3 frames", "both")): chk(nm, nm + r" & #\% & \textbf{#\%}", [100*HA[e].mean(), 100*H[e].mean()])
chk("release ms", r"Mean release error (ms) & # & \textbf{#}", [ms(A), ms(f)]); nob = lambda y: y[[f"pred_{e}" for e in E]].isna().any(axis=1).sum(); chk("no block", r"Clips with no block found & # & \textbf{#}", [nob(A), nob(f)])
fr_ = lambda y: y.note.fillna("").str.startswith("fragmented").sum()
chk("clips with a split phase block", r"Clips with a split phase block & # & \textbf{#}", [fr_(A), fr_(f)]); chk("split, text", r"clips with such a block fall from # to #", [fr_(A), fr_(f)]); chk("split, introduction", r"which cuts the clips with a split phase block from # to #", [fr_(A), fr_(f)])
assert (A.video == f.video).all(); d = H.bfc - HA.bfc; db = H.both - HA.both
chk("both contacts, introduction", r"raises the rate at which both contacts are found by # percentage points", [100*db.mean()])
chk("ablation gain BFC", r"clear for BFC ($#$ points, 95\% interval $#$ to $#$)", [100*d.mean()] + boot(d, f.bowler), .6); chk("ablation gain both", r"both contacts ($#$, $#$ to $#$)", [100*db.mean()] + boot(db, f.bowler), .6)
print("  release and FFC gains (paper: not clear):", [np.round([100*(H[e]-HA[e]).mean()] + boot(H[e]-HA[e], f.bowler), 1).tolist() for e in ("release", "ffc")])
MB = {"bilstm": r"Bidirectional LSTM$^{5\dagger}$", "hgb": "Gradient boosting", "forest": "Random forest", "extratrees": "Extra trees", "mlp": "MLP", "tcn": "TCN", "logreg": "Logistic regression"}
T0 = T; T = T.replace(r"\textbf{", "").replace("}", "}"); T = re.sub(r"\\%\}", r"\\%", T); T = re.sub(r"(\d)\}(?= &| \\\\)", r"\1", T)
RE, RF = pd.read_csv("data/runs_events.csv"), pd.read_csv("data/runs_frames.csv")
for k in E: RE["h_" + k] = ((RE["pred_" + k] - RE["true_" + k]).abs() <= 3).astype(float)
for m, nm in MB.items():
    if m in set(RF.model):
        q = RE[RE.model == m].groupby("seed")[["h_release", "h_ffc", "h_bfc"]].mean() * 100; assert len(q) == 5; w = RF[RF.model == m]
        chk("Table models " + m, (nm if m == "bilstm" else nm + "$^5$") + r" & # & # & #\% & #\% & #\% \\", [w.accuracy.mean(), w.macro_f1.mean(), *q.mean()]); print("    BFC over the five runs:", q.h_bfc.round(1).tolist()); continue
    y, p_ = P.phase, P[f"pred_{m}"]; F1 = np.mean([2 * ((y == k) & (p_ == k)).sum() / ((y == k).sum() + (p_ == k).sum()) for k in y.unique()]); h = hits(pd.read_csv(f"data/events_{m}.csv"))
    chk("Table models " + m, nm + r" & # & # & #\% & #\% & #\% \\", [(y == p_).mean(), F1, 100*h.release.mean(), 100*h.ffc.mean(), 100*h.bfc.mean()])

print("\n== Every-frame tables, from the saved fits")
W = "experiments/leak_test/"
@functools.lru_cache(None)
def load(pat):
    r = {}
    for p in glob.glob(W + pat): r.update(json.load(open(p)))
    return r
V = sorted(load("fits/forest_sparse_s0_*_-1.json")); OB = own[V].values; print("  clips", len(V))
def err(r, ref=LV, vs=None, var="dense"): vs = vs or V; return np.array([[np.nan if q is None else q - ref.loc[k, e] for q, e in zip(r[k][var], E)] for k in vs], float)
def hit(e): h = abs(e) <= 3; return np.column_stack([h, h[:, 0] & h[:, 1]]).astype(float)
def runs(k, c, ns, var="dense"): d = "fits" if k in ("forest", "lstm") else "fits5"; return [load(f"{d}/{k}_{c}_s{s}_*_-1.json") for s in range(ns)]
G = {}
for c, block in (("sparse", 0), ("dense", 1)):
    seg = T.split("Trained on sampled frames")[1].split("Retrained on every-frame features")[block].split(r"\end{tabular}")[0]; keep = T
    for k, nm, ns in (("forest", "Random forest", 5 if block else 1), ("hgb", "Gradient boosting", 5), ("extratrees", "Extra trees", 1), ("mlp", "MLP", 5), ("tcn", "TCN", 5), ("logreg", "Logistic regression", 1), ("lstm", "LSTM", 5)):
        R_ = runs(k, c, ns); X = np.mean([hit(err(r)) for r in R_], 0); G[k, c] = X; acc = 100 * np.mean([[r[q]["acc"] for q in V] for r in R_]); T = seg
        chk(f"every frame, {c}, {k}", nm + ("$^5$" if ns == 5 else "") + r" & #\% & #\% & #\% & #\% & #\% \\", [acc] + [100 * X[:, j].mean() for j in (2, 1, 0, 3)]); T = keep
ch = max(abs(100 * (np.mean([hit(err(r)) for r in runs(k, "sparse", ns)], 0) - np.mean([hit(err(r, var="g12")) for r in runs(k, "sparse", ns)], 0))[:, :2].mean(0)).max() for k, ns in (("forest", 1), ("hgb", 5), ("extratrees", 1), ("mlp", 5), ("tcn", 5), ("logreg", 1)))
print(f"  largest change at a contact, six models, every frame against sampled: {ch:.2f} | paper: at most 1.2 | {'MATCH' if round(ch, 1) <= 1.2 else 'ATTACK'}")
sg = lambda k, ns, g: np.mean([np.nanmean(err(r, var=f"g{g}")[:, 0]) for r in runs(k, "sparse", ns)])
chk("LSTM follows sampling", r"mean BFC error was $#$, $#$ and $#$ frames", [sg("lstm", 5, g) for g in (6, 12, 24)]); print("  forest signed error by start:", [round(sg("forest", 1, g), 2) for g in (6, 9, 12, 16, 20, 24)], "| hit rate:", [round(100 * hit(err(load("fits/forest_sparse_s0_*_-1.json"), var=f"g{g}"))[:, 0].mean(), 1) for g in (6, 9, 12, 16, 20, 24)])
print("  range of signed error over starts 6-24:", {k: round(np.ptp([sg(k, ns, g) for g in (6, 9, 12, 16, 20, 24)]), 2) for k, ns in (("hgb", 5), ("extratrees", 1), ("mlp", 5), ("tcn", 5), ("logreg", 1), ("lstm", 5))}, "| paper: at most 1.3, LSTM 7.0")
chk("like for like", r"(#\% against #\% for a forest trained on the same frames) and still finds FFC far less often (#\% against #\%)", [100 * np.mean([[r[q]["acc"] for q in V] for r in runs(k, "dense", 5)]) for k in ("lstm", "forest")] + [100 * G[k, "dense"][:, 1].mean() for k in ("lstm", "forest")])
hf = [100 * hit(err(load("fits/forest_sparse_s0_*_-1.json"), var=f"g{g}"))[:, 0].mean() for g in (6, 12, 24)]; chk("forest at 6 frames", r"was #\% at 6 frames and #\% at 12 and 24", hf[:2]); print("  at 24:", round(hf[2], 1))
chk("LSTM not retrained", r"its BFC rate falls to #\%", [100 * G["lstm", "sparse"][:, 0].mean()])
F0 = G["forest", "sparse"]; d = G["lstm", "dense"][:, 0] - F0[:, 0]; chk("LSTM BFC lead", r"advantage shrinks to # points, with a 95\% interval over bowlers of $#$ to $#$", [100 * d.mean()] + boot(d, OB), .6)
def inner(k, b): return np.concatenate([err(r, vs=sorted(r)) for r in [json.load(open(f"{W}fits/{k}_dense_s0_{b}_{j}.json")) for j in range(4)]])
Lr, Fr = [err(r) for r in runs("lstm", "dense", 5)], [err(r) for r in runs("forest", "dense", 5)]; nest = [q.copy() for q in Fr]; cnt = []
for b in sorted(set(OB)):
    a, o = inner("lstm", b), inner("forest", b); w = OB == b
    for j in range(3):
        key = lambda e: ((abs(e[:, j]) <= 3).mean(), -np.minimum(np.nan_to_num(abs(e[:, j]), nan=30), 30).mean())
        if key(a) > key(o): cnt.append((b, j)); [q.__setitem__((w, j), l[w, j]) for q, l in zip(nest, Lr)]
hy = np.mean([hit(q) for q in nest], 0)[:, 3]; fd = G["forest", "dense"][:, 3]
chk("hybrid", r"found on #\% of deliveries against #\% for a forest trained on the same every-frame features (difference $#$ points, $#$ to $#$)", [100*hy.mean(), 100*fd.mean(), 100*(hy-fd).mean()] + boot(hy - fd, OB), .6)
fx = np.mean([hit(np.column_stack([l[:, 0], err(load("fits/forest_sparse_s0_*_-1.json"))[:, 1:]])) for l in Lr], 0)[:, 3]; d = fx - F0[:, 3]
chk("fixed hybrid", r"gives #\% against #\% for the original forest ($#$ points, $#$ to $#$)", [100*fx.mean(), 100*F0[:, 3].mean(), 100*d.mean()] + boot(d, OB), .6)

print("\n== Fewer bowlers")
C = {(k, m): np.mean([hit(err(load(f"curve/{k}_n{m}_d{j}_*.json"))) for j in range(3)], 0) for k in ("forest", "lstm", "tcn") for m in (6, 12, 18)}
C.update({("forest", 23): F0, ("lstm", 23): G["lstm", "dense"], ("tcn", 23): G["tcn", "dense"]})
for m in (6, 12, 18, 23): chk(f"curve {m}", rf"{m} & #\% & #\% & #\% & #\% & #\% & #\% \\", [100 * C[k, m][:, j].mean() for j in (1, 0) for k in ("forest", "lstm", "tcn")])
d1, d2 = (C[k, 23][:, 0] - C[k, 6][:, 0] for k in ("forest", "lstm")); chk("curve gains", r"rises by # points for the forest (95\% interval $#$ to $#$) and # for the LSTM ($#$ to $#$)", [100*d1.mean()] + boot(d1, OB) + [100*d2.mean()] + boot(d2, OB), .7)
chk("LSTM against forest, BFC, 6 and 23", r"goes from # points behind the forest to # ahead", [100 * (C["forest", 6] - C["lstm", 6])[:, 0].mean(), 100 * (C["lstm", 23] - C["forest", 23])[:, 0].mean()])
d = (C["lstm", 23] - C["forest", 23] - C["lstm", 6] + C["forest", 6])[:, 1]; chk("FFC gap", r"(a change of $#$ points, $#$ to $#$)", [100*d.mean()] + boot(d, OB), .7)
for j, e in ((0, "BFC"), (1, "FFC")): d = (C["tcn", 23] - C["tcn", 6])[:, j]; print(f"  TCN {e} change 6 to 23: {100*d.mean():+.1f} {np.round(boot(d, OB), 1).tolist()} (paper: no reliable gain)")

print("\n== Heel, toe and pictures")
Z = {n_: [err(load(p.format(s))) for s in range(5)] for n_, p in {"d16": "fits/forest_dense_s{}_*_-1.json", "ht": "feet/feet_s{}_*.json", "pic": "feet_img/img_s{}_*.json", "ht6": "feet6/h6_s{}_*.json", "pic6": "feet_img6/f6_s{}_*.json"}.items()}
Y = {k: np.mean([hit(e) for e in v_], 0) for k, v_ in Z.items()}; Y["f0"] = F0
for k, nm in (("f0", "16 (sampled frames)"), ("d16", "16 (every frame)$^5$"), ("ht", "16 + 24 foot (every frame)$^5$"), ("pic", "16 + 24 foot + pictures$^5$"), ("ht6", "16 + 24 foot, six groups$^5$"), ("pic6", r"\quad + pictures, six groups$^5$")): chk("Table feet " + k, nm + r" & #\% & #\% & #\% & #\% \\", [100 * Y[k][:, j].mean() for j in (2, 1, 0, 3)])
bw = lambda d: pd.Series(d).groupby(OB).sum(); mae = lambda k: np.mean([np.nanmean(abs(e[:, 0])) for e in Z[k]]); e0 = err(load("fits/forest_sparse_s0_*_-1.json"))
d = Y["ht"][:, 0] - F0[:, 0]; chk("heel/toe gain", r"BFC rises by # points over the original forest (Table~\ref{tab:feet}; 95\% interval over bowlers $#$ to $#$)", [100*d.mean()] + boot(d, OB), .6)
chk("heel/toe error", r"mean error falls from # to # frames (#\,ms); # of 24 bowlers improve", [np.nanmean(abs(e0[:, 0])), mae("ht"), mae("ht") / .12, (bw(d) > 1e-9).sum()]); print("  bowlers worse:", int((bw(d) < -1e-9).sum()), "(paper: two)")
rs = pd.Series(rb.values, index=f.video)[V].values; d = Y["ht"][:, 0] - rs; chk("heel/toe minus rule", r"It is also # points above the fixed-gap rule of Section~\ref{sec:events} ($#$ to $#$)", [100*d.mean()] + boot(d, OB), .7)
d, d5 = Y["ht"][:, 1] - F0[:, 1], Y["ht"][:, 1] - Y["d16"][:, 1]; chk("FFC gains", r"FFC gains # points ($#$ to $#$), and # ($#$ to $#$) over", [100*d.mean()] + boot(d, OB) + [100*d5.mean()] + boot(d5, OB), .6)
d = Y["ht"][:, 2] - F0[:, 2]; chk("release change", r"Release changes by $#$ points ($#$ to $#$)", [100*d.mean()] + boot(d, OB), .6)
tw = [q for q in S.index if q in V]; iw = [V.index(q) for q in tw]; pr = lambda k: [[100 * np.mean([(abs(err(load(p.format(s)), ref=r_, vs=tw))[:, 0] <= 3).mean() for s in range(ns)]) for r_ in (LV, S)] for p, ns in [k]][0]
chk("twice marked, heel/toe", r"BFC is found on #\% against the first annotator and #\% against the second, so", pr(("feet/feet_s{}_*.json", 5))); chk("twice marked, forest", r"The original forest finds #\% and #\% on the same clips", pr(("fits/forest_sparse_s{}_*_-1.json", 1))); chk("twice marked, pictures", r"BFC is found on #\% against the first annotator and #\% against the second. The pictures", pr(("feet_img/img_s{}_*.json", 5))); print("  twice-marked clips here:", len(tw))
h1 = H.bfc.set_axis(f.video)[V].values; chk("two runs differ", r"the two runs disagree on # of the # clips", [(h1 != F0[:, 0]).sum(), len(V)])
chk("two runs, rates", r"BFC rates are close (#\% and #\%)", [100*H.bfc.mean(), 100*F0[:, 0].mean()])
po = np.mean([hit(err(load(f"feet_img/img_s{s_}_*.json"), var="pictures_only"))[:, 0].mean() for s_ in range(5)]); chk("pictures alone", r"find BFC on only #\%", [100*po])
ms_ = pd.Series(1 - Y["ht"][:, 0]).groupby(OB).sum().sort_values(ascending=False); w4 = list(ms_.index[:4]); k4 = np.isin(OB, w4); print("  four hardest:", w4, "median signed error", [round(float(np.nanmedian(np.array(Z["ht"])[:, OB == b, 0])), 1) for b in w4], "clips", int(k4.sum()))
chk("four bowlers", r"Four bowlers account for #\% of them", [100 * ms_.iloc[:4].sum() / ms_.sum()]); chk("other 20", r"other 20 bowlers BFC is found on #\%", [100 * Y["ht"][~k4, 0].mean()])
d = Y["pic"][:, 0] - Y["ht"][:, 0]; chk("pictures gain", r"$#$ points, 95\% interval over bowlers $#$ to $#$), with a gain in each", [100*d.mean()] + boot(d, OB), .7); sd = [100 * (hit(a) - hit(b))[:, 0].mean() for a, b in zip(Z["pic"], Z["ht"])]; chk("pictures by seed", r"each of the five seeds (# to # points); # bowlers improve and # get worse, and the mean error falls to # frames (#\,ms)", [min(sd), max(sd), (bw(d) > 1e-9).sum(), (bw(d) < -1e-9).sum(), mae("pic"), mae("pic") / .12])
d = Y["pic"][:, 1] - Y["ht"][:, 1]; chk("pictures FFC", r"FFC gains # points (# to $#$) and release changes by only $#$", [100*d.mean()] + boot(d, OB) + [100*(Y["pic"]-Y["ht"])[:, 2].mean()], .6); chk("pictures from, to", r"BFC rises from #\% to #\% (Table~\ref{tab:feet}", [100*Y[k][:, 0].mean() for k in ("ht", "pic")])
chk("pictures four/other", r"rise from #\% to #\%, the other 20 from #\% to #\%", [100 * Y[k][q, 0].mean() for q in (k4, ~k4) for k in ("ht", "pic")])
d, d2 = Y["pic6"][:, 0] - Y["ht6"][:, 0], Y["pic6"][:, 2] - Y["ht6"][:, 2]; chk("six groups", r"#\% to #\% ($#$ points, $#$ to $#$) and release falls from #\% to #\% ($#$ points, $#$ to $#$)", [100*Y["ht6"][:, 0].mean(), 100*Y["pic6"][:, 0].mean(), 100*d.mean()] + boot(d, OB) + [100*Y["ht6"][:, 2].mean(), 100*Y["pic6"][:, 2].mean(), 100*d2.mean()] + boot(d2, OB), .7)

d = Y["ht"][:, 0] - F0[:, 0]; chk("abstract, heel and toe", r"raise BFC from #\% to #\% (95\% interval of the gain # to # points)", [100*F0[:, 0].mean(), 100*Y["ht"][:, 0].mean()] + boot(d, OB), .6)
chk("abstract, pictures", r"raise it to #\%, but by only # points, within chance", [100*Y["pic"][:, 0].mean(), 100*(Y["pic6"] - Y["ht6"])[:, 0].mean()]); chk("conclusion, heel and toe", r"landmarks did, reaching #\%", [100*Y["ht"][:, 0].mean()])
chk("conclusion, pictures", r"raised it to #\% with one bowler held out, but by only # points", [100*Y["pic"][:, 0].mean(), 100*(Y["pic6"] - Y["ht6"])[:, 0].mean()])
chk("abstract, LSTM", r"#\% fell to #\% when tested on every frame and was #\% after retraining", [100*RE[RE.model == "bilstm"].h_bfc.mean(), 100*G["lstm", "sparse"][:, 0].mean(), 100*G["lstm", "dense"][:, 0].mean()])
print("\n== Kinematics")
M = pd.read_csv("data/measurements.csv"); KW = [(r"Stride (\% height)", "stride_pct_height", 78.5, 7.2, "stride_torso", 28.8), (r"Front knee, release ($^\circ$)", "front_knee_release", 167.3, 18.8, "front_knee_release", 1), (r"Knee extension ($^\circ$)", "knee_extension", 11.9, 7.4, "knee_extension", 1), (r"Lean-back, BFC ($^\circ$)", "lean_back_bfc", 9.0, 5.2, "lean_back_bfc", 1), (r"Release height (\% height)", "release_pct_height", 112.8, 4.1, "release_hgt_torso", 28.8), (r"Front knee, FFC ($^\circ$)", "front_knee_ffc", 164.1, 6.1, "front_knee_ffc", 1), (r"Foot strike ($^\circ$)", "foot_strike", -8.2, 13.2, "foot_strike", 1), (r"Plant angle ($^\circ$)", "plant_angle", 36.3, 3.9, "plant_angle", 1)]
mx = 0
for nm, k, w, s, dn, fac in KW:
    b = M.groupby("bowler")[k].mean(); mx = max(mx, abs(b.mean() - M[k].mean()) / s); chk("Table kin " + k, nm + r" & $#\pm#$ & $#\pm#$ & $#$ & # \\", [M[k].mean(), M[k].std(), w, s, (M[k].mean() - w) / s, (M["d_" + dn] * fac).abs().mean()], None if k != "lean_back_bfc" else .05)
print("  rows", len(M), "bowlers", M.bowler.nunique(), "| largest per-bowler shift", round(mx, 3), "(paper: at most 0.06) | stride inside 1 sd:", int(((M.stride_pct_height - 78.5).abs() <= 7.2).sum()), "(paper: none)")
chk("stride difference", r"stride: $#$ points against #)", [M.stride_pct_height.mean() - 78.5, (M.d_stride_torso * 28.8).abs().mean()]); chk("Portus knee", r"release of $150\pm20^\circ$, only # sd above ours", [(150 - M.front_knee_release.mean()) / 20])
chk("contact to contact stride", r"our stride is #\% of height against", [(M.stride_contacts_torso * 28.8).mean()]); chk("its timing", r"a measure that moves by # points with timing error", [(M.d_stride_contacts_torso * 28.8).abs().mean()])
bz = (M.groupby("bowler").stride_pct_height.mean() - 78.5) / 7.2; chk("stride by bowler", r"(range $#$ to $#$ sd)", [bz.min(), bz.max()]); print("  knee extension below elite:", int((M.groupby("bowler").knee_extension.mean() < 11.9).sum()), "of", M.bowler.nunique())
cl = pd.read_csv("data/technique.csv").groupby("bowler").front_leg_class.agg(lambda q: q.value_counts().index[0]).value_counts(); chk("flexors", r"# of 24 bowlers (#\%) are flexors", [cl["flexor"], 100 * cl["flexor"] / cl.sum()])
T = T0; print(f"\n{tot} checks, {bad} ATTACK")
