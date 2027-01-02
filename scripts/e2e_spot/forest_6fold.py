"""Heel/toe + pictures forest on the same 6 folds as E2E-Spot (work/e2e/folds.json), five seeds.
    py -3.13 ../scripts/e2e_spot/forest_6fold.py .. dense_feat.csv feet_img6 --workers 3     (run inside work/, after the steps in scripts/foot_pictures/README.md)
Fold k: test = its 4 bowlers; the forest and the picture part learn from the other 20 (E2E-Spot uses 17 of them to train and 3 to
pick its epoch, so both see the same 20 bowlers' labels).  Everything else as feet_img_test.py / feet_img_seeds.py.  Resumable."""
import os, sys, json, time, gc, multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "foot_pictures"))
from feet_img_test import hyb, A, D, F, windows, events, np, probe, images
from concurrent.futures import ProcessPoolExecutor, as_completed
FOLDS = json.load(open(os.path.join(A.proj, "work/e2e/folds.json")))
def start(g):
    global GATE; GATE = g; images()
def run(k):
    test = set(FOLDS[k]["test"]); todo = [s for s in range(5) if not os.path.exists(f"{A.out}/f6_s{s}_fold{k}.json")]
    if not todo: return 0
    t0 = time.time(); tr = [v for v in D if D[v]["b"] not in test]; te = [v for v in D if D[v]["b"] in test]; rest = sorted({D[v]["b"] for v in tr}); S = {}
    save = f"{A.out}/S_fold{k}.npz"
    if os.path.exists(save):
        z = np.load(save); S = {v: z[v] for v in z.files}
    else:
        with GATE:
            for g in range(5):
                h = set(rest[g::5]); q = probe([v for v in tr if D[v]["b"] not in h]); S.update({v: q(v) for v in tr if D[v]["b"] in h})
            q = probe(tr); S.update({v: q(v) for v in te}); del q; gc.collect()
        np.savez(save + ".tmp.npz", **S); os.replace(save + ".tmp.npz", save)
    X = lambda v: np.concatenate([windows(D[v]["X"]), windows(F[v]), windows(S[v])], 1)
    pic = {v: events(D[v]["fr"], S[v].astype(float)) for v in te}
    XX = np.concatenate([X(v)[D[v]["mask"]] for v in tr]); yy = np.concatenate([D[v]["y"][D[v]["mask"]] for v in tr])
    for s in todo:
        p = hyb.fit_forest(XX, yy, s, 400); out = {}; path = f"{A.out}/f6_s{s}_fold{k}.json"
        for v in te: r = p(X(v)); out[v] = {"dense": events(D[v]["fr"], r), "acc": float((r.argmax(1) == D[v]["y"]).mean()), "pictures_only": pic[v]}
        json.dump(out, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return time.time() - t0
if __name__ == "__main__":
    os.makedirs(A.out, exist_ok=True); images(); t0 = time.time()
    assert sorted(sum([f["test"] for f in FOLDS], [])) == sorted({d["b"] for d in D.values()})
    with ProcessPoolExecutor(A.workers, initializer=start, initargs=(mp.Semaphore(2),)) as ex:
        for i, f in enumerate(as_completed([ex.submit(run, k) for k in range(len(FOLDS))]), 1): print(i, f"{f.result():.0f}s {(time.time()-t0)/60:.1f}m", flush=True)
    print("ALL DONE", flush=True)
