"""Leak-free hybrid test.  hyb.py PROJECT FEATURES OUTDIR [--smoke] [--workers N]
Resumable: one json per fit. Outer = leave-one-bowler-out; inner = 4 bowler-grouped folds for choosing the model."""
import sys, os, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ap = argparse.ArgumentParser()
ap.add_argument("proj"); ap.add_argument("feat"); ap.add_argument("out")
ap.add_argument("--workers", type=int, default=6); ap.add_argument("--smoke", action="store_true")
A = ap.parse_args(); sys.path.insert(0, A.proj + "/scripts")
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from extract_events import PHASES, median_filter, segments, pick_blocks
MARKS = ["runup_start", "bfc", "ffc", "release", "ft_end"]
GUARDS = [6, 9, 12, 16, 20, 24]
D = {}

def sample_mask(fr, m, ph, guard):
    """expand_labels.py's rule, with the guard width as a parameter."""
    near = np.min([np.abs(fr - m[k]) for k in MARKS], axis=0) <= guard
    st = np.where(ph == 0, 30, np.where(ph == 3, 12, np.where(ph == 4, 40, 1)))
    return near | (fr % st == 0)

def windows(X, k=5):
    n = len(X); i = np.arange(n); at = lambda d: X[np.clip(i + d, 0, n - 1)]
    return np.concatenate([X] + [at(d) for d in range(-k, k + 1) if d] +
                          [X - at(-1), X - at(-3), (at(1) - at(-1)) / 2], 1).astype(np.float32)

def load():
    f = pd.read_csv(A.feat).sort_values(["video", "frame"])
    cols = list(f.columns[list(f.columns).index("torso_px") + 1:]); assert len(cols) == 16, cols
    lab = pd.read_csv(A.proj + "/data/labels.csv").set_index("video")
    for v, x in f.groupby("video"):
        m = {k: int(lab.loc[v, k]) for k in MARKS}; fr = x.frame.values
        ph = np.array([PHASES.index(p) for p in x.phase])
        X = x[cols].values.astype(np.float32)
        D[v] = dict(b=x.bowler.iloc[0], fr=fr, y=ph, X=X, m=m, mask=sample_mask(fr, m, ph, 12))

def events(fr, prob):
    sm = np.empty_like(prob)
    for s, e in segments(fr, 3): sm[s:e] = median_filter(prob[s:e], 9)
    bb, ff, _ = pick_blocks([PHASES[j] for j in sm.argmax(1)], sm)
    return [int(fr[bb[0]]) if bb else None, int(fr[ff[0]]) if ff else None, int(fr[ff[1]]) if ff else None]

def fit_lstm(seqs, seed, epochs):
    import torch, torch.nn as nn; from compare_models import BiLSTM
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    allX = np.concatenate([x for x, _ in seqs]); ally = np.concatenate([y for _, y in seqs])
    mu, sd = allX.mean(0), allX.std(0) + 1e-6
    cnt = np.bincount(ally, minlength=5).astype(float)
    net = BiLSTM(16, 5); loss = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (5 * np.maximum(cnt, 1)), dtype=torch.float32))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    T = [(torch.tensor(((x - mu) / sd).T[None].astype(np.float32)), torch.tensor(y[None])) for x, y in seqs if len(y) >= 8]
    net.train()
    for _ in range(epochs):
        for i in rng.permutation(len(T)):
            opt.zero_grad(); l = loss(net(T[i][0]), T[i][1]); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    net.eval()
    def pred(X):
        with torch.no_grad():
            return torch.softmax(net(torch.tensor(((X - mu) / sd).T[None].astype(np.float32))), 1)[0].T.numpy().astype(float)
    return pred

def fit_forest(X, y, seed, trees):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(trees, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=1).fit(X, y)
    def pred(Z):
        p = np.zeros((len(Z), 5)); p[:, m.classes_] = m.predict_proba(Z); return p
    return pred

def run(job):
    kind, cond, seed, outer, inner = job
    path = f"{A.out}/{kind}_{cond}_s{seed}_{outer}_{inner}.json"
    if os.path.exists(path): return path, 0
    t0 = time.time(); bs = sorted({d["b"] for d in D.values()})
    rest = [b for b in bs if b != outer]
    held = {outer} if inner < 0 else set(rest[inner::4])
    tr = [v for v in D if D[v]["b"] not in held and D[v]["b"] != outer]; te = [v for v in D if D[v]["b"] in held]
    sp = cond == "sparse"; n = inner >= 0
    if kind == "lstm":
        seqs = [(D[v]["X"][D[v]["mask"]], D[v]["y"][D[v]["mask"]]) if sp else (D[v]["X"], D[v]["y"]) for v in tr]
        p = fit_lstm(seqs, seed, 1 if A.smoke else 12); rep = lambda X: X
    else:
        rep = windows; P = []; Y = []
        for v in tr:
            d = D[v]; k = d["mask"]
            P.append(windows(d["X"][k]) if sp else windows(d["X"])[k]); Y.append(d["y"][k])
        p = fit_forest(np.concatenate(P), np.concatenate(Y), seed, 5 if A.smoke else (150 if n else 400))
    out = {}
    for v in te:
        d = D[v]; q = p(rep(d["X"])); o = {"dense": events(d["fr"], q), "acc": float((q.argmax(1) == d["y"]).mean())}
        if sp:
            for g in GUARDS:
                k = sample_mask(d["fr"], d["m"], d["y"], g); o[f"g{g}"] = events(d["fr"][k], p(rep(d["X"][k])))
        out[v] = o
    json.dump(out, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return path, time.time() - t0

if __name__ == "__main__":
    load(); os.makedirs(A.out, exist_ok=True); bs = sorted({d["b"] for d in D.values()})
    print(len(D), "clips", len(bs), "bowlers", sum(len(d["fr"]) for d in D.values()), "rows,", sum(d["mask"].sum() for d in D.values()), "sampled", flush=True)
    J = [("lstm", "dense", 0, b, -1) for b in bs] + [("lstm", "sparse", 0, b, -1) for b in bs] + [("forest", "dense", 0, b, -1) for b in bs] + [("forest", "sparse", 0, b, -1) for b in bs]
    J += [(k, "dense", 0, b, i) for b in bs for i in range(4) for k in ("lstm", "forest")]
    J += [("lstm", c, s, b, -1) for s in range(1, 5) for c in ("dense", "sparse") for b in bs]
    J += [("forest", "dense", s, b, -1) for s in range(1, 5) for b in bs]
    if A.smoke: J = [(k, c, 0, bs[0], i) for k in ("lstm", "forest") for c in ("dense", "sparse") for i in (-1, 0)]
    t0 = time.time()
    with ProcessPoolExecutor(A.workers, initializer=load) as ex:
        fs = {ex.submit(run, j): j for j in J}
        for n, f in enumerate(as_completed(fs), 1):
            _, s = f.result()
            if n % 12 == 0 or A.smoke: print(f"{n}/{len(J)} {fs[f]} {s:.0f}s elapsed {(time.time()-t0)/60:.1f}m", flush=True)
    print("ALL DONE", flush=True)
