"""E2E-Spot label files: 6 folds, whole bowlers held out.  Run from the project folder, after make_frames.py:
    py -3.13 scripts/e2e_spot/make_labels.py work/e2e
Writes work/e2e/data/cricket_f0 ... cricket_f5, each with class.txt, train.json, val.json and test.json in E2E-Spot's format,
and work/e2e/folds.json.  Fold k: test = its 4 bowlers; val = 3 bowlers of the next fold (E2E-Spot uses them to pick the best
epoch); train = the other 17.  Folds are fixed by a seeded shuffle, balanced by clip count, before any result is seen.
Events: bfc, ffc, release from data/labels.csv, as frame numbers counted from the first frame cut."""
import os, sys, json
import numpy as np, pandas as pd
out = sys.argv[1]; K, NVAL, CLASSES = 6, 3, ["bfc", "ffc", "release"]
clips = json.load(open(f"{out}/clips.json")); lab = pd.read_csv("data/labels.csv").set_index("video")
cnt = pd.Series({k: c["bowler"] for k, c in clips.items()}).value_counts()
order = list(np.random.default_rng(2027).permutation(sorted(cnt.index))); order.sort(key=lambda b: -cnt[b])   # biggest first, ties shuffled
F = [[] for _ in range(K)]
for b in order: min(F, key=lambda g: (len(g) >= 4, sum(cnt[x] for x in g))).append(b)
assert sorted(sum(F, [])) == sorted(cnt.index) and all(len(g) == 4 for g in F), F
def entry(k):
    c = clips[k]; m = lab.loc[c["file"]]; ev = []
    for e in CLASSES:
        r = int(m[e]) - c["first"]; assert 0 <= r < c["num_frames"], (k, e, r); ev.append({"frame": r, "label": e, "comment": ""})
    return {"video": k, "num_frames": c["num_frames"], "num_events": len(ev), "events": ev, "fps": c["fps"], "width": c["width"], "height": c["height"]}
folds = []
for i in range(K):
    test, val = F[i], F[(i + 1) % K][:NVAL]; train = [b for b in cnt.index if b not in test + val]
    d = f"{out}/data/cricket_f{i}"; os.makedirs(d, exist_ok=True); open(f"{d}/class.txt", "w").write("\n".join(CLASSES) + "\n")
    for s, bs in (("train", train), ("val", val), ("test", test)):
        json.dump([entry(k) for k in sorted(clips) if clips[k]["bowler"] in bs], open(f"{d}/{s}.json", "w"), indent=1)
    folds.append({"fold": i, "test": sorted(test), "val": sorted(val), "train": sorted(train), "test_clips": int(cnt[test].sum())})
    print(f"fold {i}: test {[str(b) for b in sorted(test)]} ({int(cnt[test].sum())} clips), val {[str(b) for b in sorted(val)]}, train {len(train)} bowlers")
json.dump(folds, open(f"{out}/folds.json", "w"), indent=1)
