"""The new-bowler test, step by step (rules: paper/new_bowler_protocol.md; what to type: README.md in this folder).
    py -3.13 scripts/new_bowler_test/run_test.py second | pose | test | score
Each step checks that the one before it was done and committed, and stops if something was changed that must not change."""
import os, sys, json, argparse, glob, shutil, subprocess, datetime
import common as C
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["second", "pose", "test", "score"]); ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--root", default=C.NEW); ap.add_argument("--labels", default=C.ROOT + "/data/labels_new.csv"); ap.add_argument("--labels2", default=C.ROOT + "/data/labels_new_second.csv")
ap.add_argument("--frozen", default=C.FROZEN); ap.add_argument("--results", default=C.ROOT + "/data/events_new.csv"); ap.add_argument("--rehearsal", action="store_true", help="skip the git and fingerprint checks"); O = ap.parse_args()
for k in ("labels", "labels2", "frozen", "results"): setattr(O, k, os.path.abspath(getattr(O, k)).replace("\\", "/"))
R, EV, MARKS = os.path.abspath(O.root).replace("\\", "/"), ["bfc", "ffc", "release"], ["runup_start", "bfc", "ffc", "release", "ft_end"]
def stop(s): sys.exit("STOPPED: " + s)
def need_commit(p):
    if O.rehearsal: return "rehearsal"
    c = C.committed(p) if os.path.exists(p) else stop(f"{p} is missing"); return c or stop(f"commit {os.path.relpath(p, C.ROOT)} first. The rules say it is committed before any model runs.")
def videos():
    f = [p.replace("\\", "/") for p in glob.glob(R + "/videos/*/*") if p.lower().endswith((".mp4", ".mov", ".m4v"))]; odd = [p for p in f if not p.lower().endswith(".mp4")]
    if odd: stop(f"only .mp4 files work, found {odd[:3]}")
    d = {os.path.basename(p): p for p in f}
    if len(d) != len(f): stop("two videos have the same file name; rename one")
    return d
def labels(path=O.labels):
    if not os.path.exists(path): stop(f"{path} is missing")
    L = pd.read_csv(path); L["usable"] = L.usable.astype(int); return L.set_index("video")
def check_labels():
    L, V = labels(), videos(); miss = sorted(set(V) - set(L.index))
    if miss: stop(f"{len(miss)} videos have no marks yet, e.g. {miss[:3]}")
    if set(L.index) - set(V): stop(f"marked clips without a video: {sorted(set(L.index) - set(V))[:3]}")
    old = set(pd.read_csv(C.ROOT + "/data/bowlers.csv").bowler) & set(L.bowler)
    if old and not O.rehearsal: stop(f"these bowlers are among the current 24: {sorted(old)}")
    U = L[L.usable == 1]; bad = [v for v, r in U.iterrows() if r[MARKS].isna().any() or not r.bfc < r.ffc or not r.runup_start <= r.bfc or not r.ffc <= r.release <= r.ft_end]
    if bad: stop(f"marks missing or out of order in {bad[:5]}")
    no = [v for v, r in L[L.usable == 0].iterrows() if not str(r.notes).strip() or str(r.notes) == "nan"]
    if no: stop(f"left-out clips need a written reason (scripts/mark_unusable.py): {no[:5]}")
    return L, V
LOCK = R + "/marks_when_pose_ran.json"
def marks_of(L): return {v: [None if pd.isna(x) else int(x) for x in r[MARKS]] for v, r in L.iterrows()}

def second():
    """30 clips, chosen at random, for a second person to mark (at least one per bowler is not forced: the rules say random)."""
    L, V = check_labels(); u = sorted(L.index[L.usable == 1]); pick = sorted(np.random.default_rng(0).choice(u, min(30, len(u)), replace=False)) if u else []
    for v in pick: d = f"{R}/second/{L.bowler[v]}"; os.makedirs(d, exist_ok=True); os.path.exists(f"{d}/{v}") or shutil.copy2(V[v], d)
    print(len(pick), f"clips copied to {R}/second. The second person marks them, without seeing the first marks:\n  py -3.13 scripts/label_events.py new_bowlers/second --out data/labels_new_second.csv")

def pose():
    """Body points on every frame, then one picture per clip with the skeleton at the three marks, to see whether the bowler was tracked."""
    import cv2; L, V = check_labels(); c = need_commit(O.labels); os.makedirs(R + "/parts", exist_ok=True); os.makedirs(R + "/check", exist_ok=True)
    if os.path.exists(LOCK):
        if json.load(open(LOCK))["marks"] != marks_of(L): stop("marks changed after the body points were made")
    else: json.dump({"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "labels_commit": c, "marks": marks_of(L)}, open(LOCK, "w"), indent=1)
    use = sorted(L.index[L.usable == 1]); jobs = []
    for i in range(O.workers):
        rows = [f"{v},{L.bowler[v]},{f},none,0,0,0" for v in use[i::O.workers] for f in range(int(cv2.VideoCapture(V[v]).get(cv2.CAP_PROP_FRAME_COUNT)) + 5)]; p = f"{R}/parts/frames{i}.csv"
        open(p, "w").write("\n".join(["video,bowler,frame,phase,is_bfc_event,is_ffc_event,is_release_event"] + rows) + "\n")
        jobs.append(subprocess.Popen([sys.executable, "scripts/run_pose.py", p, R + "/videos", "--out", f"{R}/parts/pose{i}.csv"], cwd=C.ROOT, stdout=open(f"{R}/parts/pose{i}.log", "w"), stderr=subprocess.STDOUT))
    if any([j.wait() for j in jobs]): stop(f"body points failed, see {R}/parts/pose*.log")
    K = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R + "/parts/pose*.csv"))]).drop_duplicates(["video", "frame"]); K = K[K.video.isin(use)].sort_values(["video", "frame"])
    if set(K.video) != set(use): stop(f"no frames read from {sorted(set(use) - set(K.video))[:3]}")
    os.makedirs(R + "/data", exist_ok=True); K.to_csv(R + "/data/keypoints_all.csv", index=False)
    sys.path.insert(0, C.ROOT + "/scripts"); from run_pose import EDGES
    G = K[K.detected == 1]; X = lambda i: G[f"x{i}"] * G.width / G.height; size = np.hypot((X(11) + X(12) - X(23) - X(24)) / 2, (G.y11 + G.y12 - G.y23 - G.y24) / 2).groupby(G.video).median(); usual = size.groupby(L.bowler.loc[size.index].values).transform("median")
    k = K.set_index(["video", "frame"]); flagged = []
    for v in use:
        pics = []; cap = cv2.VideoCapture(V[v]); want = {int(L.loc[v, e]): e for e in EV}; i = 0; lost = []
        while i <= max(want) and cap.grab():
            if i in want:
                im = cap.retrieve()[1]; im = cv2.resize(im, (640, round(im.shape[0] * 640 / im.shape[1]))); h, w = im.shape[:2]; r = k.loc[(v, i)]
                if r.detected == 1:
                    q = [(int(r[f"x{j}"] * w), int(r[f"y{j}"] * h)) for j in range(33)]; [cv2.line(im, q[a], q[b], (0, 255, 255), 2, cv2.LINE_AA) for a, b in EDGES]
                else: lost.append(want[i])
                cv2.putText(im, f"{want[i]} {i}" + ("  NO BODY FOUND" if r.detected != 1 else ""), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2); pics.append(im)
            i += 1
        cv2.imwrite(f"{R}/check/{L.bowler[v]}_{v[:-4]}.jpg", cv2.hconcat(pics)); s = size.get(v, 0) / usual.get(v, 1)
        if lost or s < 0.7: flagged.append(f"  {L.bowler[v]} {v}: body {100 * s:.0f}% of this bowler's usual size" + (f", no body at {', '.join(lost)}" if lost else ""))
    print(f"{len(use)} clips, {len(K)} frames. Look at every picture in {R}/check: is the yellow skeleton on the bowler?"); print("Look first at these:" if flagged else "None looks suspicious by size.", *flagged, sep="\n")
    print('If another person was tracked:  py -3.13 scripts/mark_unusable.py CLIP.mp4 "another person tracked as the bowler" data/labels_new.csv   then commit it.\nA clip where the bowler was tracked badly, or not at all, stays in and counts as wrong.')

def test():
    """Frozen models on the new clips.  Writes every answer to data/events_new.csv."""
    L, V = check_labels(); need_commit(O.labels)
    if not os.path.exists(LOCK) or not os.path.exists(R + "/data/keypoints_all.csv"): stop("run the pose step first")
    if json.load(open(LOCK))["marks"] != marks_of(L): stop("marks changed after the body points were made")
    if os.path.exists(O.results): stop(f"{O.results} already exists: the test has been run")
    if not O.rehearsal:
        need_commit(C.MANIFEST); M = json.load(open(C.MANIFEST)); now = C.file_hashes(); diff = [f for f in M["files"] if now.get(f) != M["files"][f]] + [n for n, h in M["models"].items() if C.sha(f"{O.frozen}/{n}.joblib") != h]
        if diff: stop(f"changed since the models were frozen: {diff}")
        v = C.versions(); d = {p: (M["versions"][p], v[p]) for p in v if v[p] != M["versions"][p]}
        if d: stop(f"library versions changed since the models were frozen: {d}")
        print("all", len(M["models"]), "models and", len(M["files"]), "files are as frozen on", M["frozen"])
    use = sorted(L.index[L.usable == 1]); K = pd.read_csv(R + "/data/keypoints_all.csv"); K[K.video.isin(use)].to_csv(R + "/keypoints_used.csv", index=False)
    blind = L.loc[use, ["bowler"]].reset_index(); blind[MARKS] = 0; blind.to_csv(R + "/data/labels.csv", index=False)      # the models never see the marks
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONPATH=C.ROOT + "/scripts", PYTHONIOENCODING="utf-8"); run = lambda *a: subprocess.run([sys.executable, *a], cwd=R, env=env).returncode and stop(f"{os.path.basename(a[0])} failed")
    run(C.ROOT + "/scripts/make_features.py", "keypoints_used.csv", "--out", "dense_feat.csv", "--size-ratio", "0")
    run(C.ROOT + "/scripts/foot_pictures/feet_images.py", R, "dense_feat.csv", "img", "--workers", str(O.workers)); run(C.HERE + "/predict.py", R, O.frozen)
    e = pd.read_csv(R + "/events.csv"); assert len(e) == len(use) * len(e.groupby(["model", "seed"])); shutil.copy(R + "/events.csv", O.results); print(f"{len(use)} clips of {L.bowler[use].nunique()} bowlers tested. Commit {O.results}, then run the score step.")

def score():
    """The protocol's results: M2 - M1 (main), M1 - M0 (second), everything else it lists."""
    L = labels(); A = pd.read_csv(O.results); use = sorted(A.video.unique()); assert set(use) == set(L.index[L.usable == 1]), "the tested clips and the usable clips differ"
    own = L.bowler.loc[use].values; g = [np.flatnonzero(own == b) for b in sorted(set(own))]; J = np.random.default_rng(0).integers(0, len(g), (20000, len(g))); z = np.array([len(i) for i in g])
    def err(x, ref=L, V=use): return x.set_index("video").loc[V, EV].values.astype(float) - ref.loc[V, EV].values.astype(float)
    def hit(e): h = np.abs(e) <= 3; return np.column_stack([h, h[:, 0] & h[:, 1]]).astype(float)       # a missing event (nan) is never within 3 frames
    runs = {m: [x for _, x in q.groupby("seed")] for m, q in A.groupby("model")}; name = {"M0": "16 body features", "M1": "+ heel and toe", "M2": "+ foot pictures", "E": "E2E-Spot"}; H = {}; out = {"clips": len(use), "bowlers": len(g)}
    print(len(use), "clips,", len(g), "new bowlers,", {m: len(r) for m, r in runs.items()}, "runs")
    for m, r in runs.items():
        e = [err(x) for x in r]; H[m] = np.mean([hit(x) for x in e], 0); h = 100 * H[m].mean(0); mae = [np.mean([np.nanmean(np.abs(x[:, j])) for x in e]) for j in range(3)]; out[m] = {"rates": h.tolist(), "mae": mae}
        print(f"  {m} {name[m]:18s} BFC {h[0]:5.1f}  FFC {h[1]:5.1f}  release {h[2]:5.1f}  both {h[3]:5.1f}   mean error {mae[0]:.2f} {mae[1]:.2f} {mae[2]:.2f} frames   missing events per run {np.mean([np.isnan(x).sum() for x in e]):.1f}")
    def gain(a, b, j):
        s = np.array([(H[a][i, j] - H[b][i, j]).sum() for i in g]); q = 100 * s[J].sum(1) / z[J].sum(1); return 100 * s.sum() / z.sum(), *np.percentile(q, [2.5, 97.5]), int((s > 1e-9).sum()), int((s < -1e-9).sum())
    for t, a, b in (("MAIN RESULT", "M2", "M1"), ("SECOND RESULT", "M1", "M0"), ("COMPARISON", "E", "M2")):
        if a not in H: print(f"{t}: {name[a]} has not been run on the new clips"); continue
        for j, x in enumerate(EV + ["both"]):
            d, lo, hi, up, dn = gain(a, b, j); out[f"{a}-{b} {x}"] = [d, lo, hi]; word = ("  ->  " + ("CONFIRMED" if lo > 0 else "NOT CONFIRMED")) if j == 0 and a != "E" else ""
            print(f"{t if j == 0 else '':14s} {a} - {b}  {x:8s}{d:+6.1f} points, 95% interval {lo:+.1f} to {hi:+.1f}, bowlers better/worse {up}/{dn}{word}")
    if os.path.exists(O.labels2):
        S = labels(O.labels2); T = [v for v in use if v in S.index and not S.loc[v, EV].isna().any()]; f = hit(err(L.loc[T].reset_index(), S, T)); print(f"{len(T)} clips marked twice: the two people agree within 3 frames on BFC {100*f[:,0].mean():.1f}, FFC {100*f[:,1].mean():.1f}, release {100*f[:,2].mean():.1f}")
        for m, r in runs.items(): print(f"  {m} on these clips, against the first person, then the second:", *["/".join(f"{100 * np.mean([hit(err(x, ref, T))[:, j].mean() for x in r]):.1f}" for j in range(3)) for ref in (L, S)])
    else: print("No second marks yet (data/labels_new_second.csv).")
    B = pd.DataFrame({"clips": 1, **{f"{m} {x}": 100 * H[m][:, j] for m in H for j, x in enumerate(EV)}}).groupby(own).agg({"clips": "sum", **{f"{m} {x}": "mean" for m in H for x in EV}}).round(0).astype(int); print(B.to_string()); out["per_bowler"] = B.to_dict("index")
    json.dump(out, open(R + "/results.json", "w"), indent=1)
{"second": second, "pose": pose, "test": test, "score": score}[O.step]()
