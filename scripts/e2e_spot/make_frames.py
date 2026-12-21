"""Cut the frames E2E-Spot trains on.  Run from the project folder:
    py -3.13 scripts/e2e_spot/make_frames.py work/dense_feat.csv work/e2e --workers 4 [--smoke]
For each of the 267 clips, the same frames the forest was tested on (first to last frame of the clip in dense_feat.csv,
see scripts/foot_pictures/README.md), resized to 224 pixels high (398 wide for 16:9), as work/e2e/frames/<clip>/000000.jpg, ...
Whole frames, no crop around the bowler: E2E-Spot is run as published.  Also writes work/e2e/clips.json (first frame, frame
count, fps, size and bowler of each clip).  Resumable: a clip with done.txt is skipped."""
import os, json, glob, time, argparse
import pandas as pd, cv2
from concurrent.futures import ProcessPoolExecutor, as_completed
ap = argparse.ArgumentParser(); ap.add_argument("feat"); ap.add_argument("out")
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--smoke", action="store_true"); A = ap.parse_args()
H_OUT = 224

def cut(job):
    v, path, lo, hi = job; d = f"{A.out}/frames/{v}"
    if os.path.exists(f"{d}/done.txt"): return v, 0
    cv2.setNumThreads(1); os.makedirs(d, exist_ok=True); cap = cv2.VideoCapture(path); i = n = 0
    while i <= hi:
        if not cap.grab(): break
        if i >= lo:
            ok, im = cap.retrieve(); assert ok, (v, i); h, w = im.shape[:2]
            im = cv2.resize(im, (round(w * H_OUT / h), H_OUT), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{d}/{i - lo:06d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90]); n += 1
        i += 1
    assert n == hi - lo + 1, (v, n, hi - lo + 1)
    open(f"{d}/done.txt", "w").write(str(n)); return v, n

if __name__ == "__main__":
    f = pd.read_csv(A.feat, usecols=["video", "frame"]); lab = pd.read_csv("data/labels.csv").set_index("video")
    files = {os.path.basename(p): p for p in glob.glob("videos/**/*.mp4", recursive=True)}; clips = {}; jobs = []
    for v, x in f.groupby("video"):
        lo, hi = int(x.frame.min()), int(x.frame.max()); cap = cv2.VideoCapture(files[v])
        w, h, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), float(lab.loc[v, "fps"]); cap.release()
        k = v.rsplit(".", 1)[0]; clips[k] = dict(file=v, bowler=lab.loc[v, "bowler"], first=lo, num_frames=hi - lo + 1, fps=fps, width=w, height=h)
        jobs.append((k, files[v], lo, hi))
    if A.smoke: jobs = jobs[:2]
    os.makedirs(A.out, exist_ok=True); json.dump(clips, open(f"{A.out}/clips.json", "w"), indent=1)
    print(len(jobs), "clips,", sum(clips[j[0]]["num_frames"] for j in jobs), "frames", flush=True); t0 = time.time()
    with ProcessPoolExecutor(A.workers) as ex:
        for i, r in enumerate(as_completed([ex.submit(cut, j) for j in jobs]), 1):
            r.result()
            if i % 10 == 0 or A.smoke: print(f"{i}/{len(jobs)} clips, {(time.time() - t0) / 60:.1f} min", flush=True)
    print("ALL DONE", flush=True)
