"""
Fit the website's phase model: the 16 body features plus the 24 foot columns.

    py -3.13 scripts/train_foot_model.py

Reads data/keypoints_all.csv (MediaPipe on every frame of every clip) and
data/labels.csv, and writes models/phase_model.joblib. The features come from
the same functions analyze.py uses on a new clip, over every frame. The frames
used for training are the ones expand_labels.py keeps.

This fits on all 24 bowlers, so it says nothing about accuracy. The accuracy
figures come from holding each bowler out in turn.
"""
import argparse, datetime, os, sys
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import analyze

MARKS = ["runup_start", "bfc", "ffc", "release", "ft_end"]
K = 5


def kept(fr, marks, phase):
    """expand_labels.py's rule: every frame near a mark, a thin sample elsewhere."""
    near = np.min([np.abs(fr - m) for m in marks], axis=0) <= 12
    step = pd.Series(phase).map({"run_up": 30, "follow_through": 12, "none": 40}).fillna(1).astype(int).values
    return near | (fr % step == 0)


def dataset(every=False):
    """X (rows x features), y, feature names, video of each row."""
    lab = pd.read_csv(os.path.join(ROOT, "data", "labels.csv")).set_index("video")
    use = set(pd.read_csv(os.path.join(ROOT, "data", "events_forest.csv")).video)
    kp = pd.read_csv(os.path.join(ROOT, "data", "keypoints_all.csv"))
    kp = kp[kp.video.isin(use) & (kp.detected == 1)]
    cols = [f"{a}{i}" for i in range(33) for a in "xyv"]
    names, X, y, vid = None, [], [], []
    for v, g in kp.groupby("video", sort=True):
        g = g.sort_values("frame")
        A = g[cols].values.reshape(len(g), 33, 3)
        rows, _ = analyze.features_for(list(zip(g.frame.tolist(), A)), float(g.width.iloc[0]), float(g.height.iloc[0]))
        st = analyze.stack(rows, K)
        names = names or list(st[0])
        fr = np.array([r[0] for r in rows])
        ph = g.set_index("frame").phase.loc[fr].values
        k = np.ones(len(fr), bool) if every else kept(fr, [int(lab.loc[v, m]) for m in MARKS], ph)
        X.append(np.array([[s[n] for n in names] for s, t in zip(st, k) if t], dtype=np.float32))
        y.append(ph[k]); vid += [v] * int(k.sum())
    return np.concatenate(X), np.concatenate(y), names, np.array(vid)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "phase_model.joblib"))
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    X, y, names, vid = dataset()
    lab = pd.read_csv(os.path.join(ROOT, "data", "labels.csv")).set_index("video")
    bowlers = sorted(set(lab.bowler.loc[list(set(vid))]))
    print(f"{len(X)} frames, {len(set(vid))} clips, {len(bowlers)} bowlers, {len(names)} features")
    m = RandomForestClassifier(a.trees, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=a.jobs).fit(X, y)
    joblib.dump({"model": m, "features": names, "phases": list(m.classes_), "k": K,
                 "n_bowlers": len(bowlers), "bowlers": bowlers,
                 "trained": datetime.datetime.now().isoformat(timespec="seconds")}, a.out, compress=3)
    print(f"saved {a.out}  ({os.path.getsize(a.out) / 1e6:.1f} MB)")
