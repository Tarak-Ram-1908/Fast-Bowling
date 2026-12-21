"""Four more runs of feet_img_test.py (forest seeds 1 to 4).  py -3.13 ../scripts/foot_pictures/feet_img_seeds.py .. dense_feat.csv feet_img --workers 3   (run inside work/)
The picture part (logistic regression) has no randomness, so it is worked out once per bowler and shared by the runs.  Check: its answers must equal the
ones saved by the first run.  Same training rows, settings and files as feet_img_test.run()."""
import os, json, time, glob, gc, multiprocessing as mp
import feet_img_test as T
from feet_img_test import hyb, A, D, F, windows, events, np, probe, images
from concurrent.futures import ProcessPoolExecutor, as_completed
def start(g):
    global GATE; GATE = g; images()
def run(b):
    todo = [s for s in (1, 2, 3, 4) if not os.path.exists(f"{A.out}/img_s{s}_{b}.json")]
    if not todo: return 0
    t0 = time.time(); tr = [v for v in D if D[v]["b"] != b]; te = [v for v in D if D[v]["b"] == b]; S = {}; rest = sorted({D[v]["b"] for v in tr})
    save = f"{A.out}/S_{b}.npz"
    if os.path.exists(save):
        z = np.load(save); S = {v: z[v] for v in z.files}
    else:
        with GATE:                                                     # this step needs over 1 GB, so only two workers do it at a time
            for g in range(5):
                h = set(rest[g::5]); q = probe([v for v in tr if D[v]["b"] not in h]); S.update({v: q(v) for v in tr if D[v]["b"] in h})
            q = probe(tr); S.update({v: q(v) for v in te}); del q; gc.collect()
        np.savez(save + ".tmp.npz", **S); os.replace(save + ".tmp.npz", save)
    X = lambda v: np.concatenate([windows(D[v]["X"]), windows(F[v]), windows(S[v])], 1)
    first = json.load(open(f"{A.out}/img_s0_{b}.json")); pic = {v: events(D[v]["fr"], S[v].astype(float)) for v in te}
    for v in te: assert json.loads(json.dumps(pic[v])) == first[v]["pictures_only"], f"picture part differs from the first run on {v}"
    XX = np.concatenate([X(v)[D[v]["mask"]] for v in tr]); yy = np.concatenate([D[v]["y"][D[v]["mask"]] for v in tr])
    for s in todo:
        p = hyb.fit_forest(XX, yy, s, 400); out = {}; path = f"{A.out}/img_s{s}_{b}.json"
        for v in te: r = p(X(v)); out[v] = {"dense": events(D[v]["fr"], r), "acc": float((r.argmax(1) == D[v]["y"]).mean()), "pictures_only": pic[v]}
        json.dump(out, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return time.time() - t0
if __name__ == "__main__":
    images(); t0 = time.time()
    with ProcessPoolExecutor(A.workers, initializer=start, initargs=(mp.Semaphore(2),)) as ex:
        for i, f in enumerate(as_completed([ex.submit(run, b) for b in sorted({d["b"] for d in D.values()}, reverse="REVERSE" in os.environ)]), 1): print(i, f"{f.result():.0f}s {(time.time()-t0)/60:.1f}m", flush=True)
    print("ALL DONE", len(glob.glob(A.out + "/img_s*_*.json")), "files")
