"""Cut out a picture around each foot in every frame and describe it with DINOv2-small, a network trained on 142 million pictures (not retrained here).
py -3.13 ../scripts/foot_pictures/feet_images.py .. dense_feat.csv img --workers 3 [--smoke]   (run inside work/)     one .npy per clip: frames x 2 feet x 384 (front foot, back foot)
Crop: centred on the mean of ankle, heel and toe, 0.9 torso lengths wide, mirrored so every bowler travels left to right, 112 x 112 pixels."""
import os, time, glob
import hyb
from hyb import A, D, load
import numpy as np, pandas as pd, cv2
from concurrent.futures import ProcessPoolExecutor, as_completed
N = None; THREADS = int(os.environ.get("THREADS", "2"))
def net():
    global N
    if N is None:
        import torch; from transformers import AutoModel
        torch.set_num_threads(THREADS); N = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    return N
def clip(job):
    v, path, fr, C, side, flip = job; out = f"{A.out}/{v}.npy"
    if os.path.exists(out): return 0, len(fr)
    import torch; m = net(); t0 = time.time(); want = {int(f): i for i, f in enumerate(fr)}; buf = []; pos = []
    E = np.zeros((len(fr), 2, 384), np.float16); cap = cv2.VideoCapture(path); last = max(want); i = 0
    mu = np.array([.485, .456, .406], np.float32); sd = np.array([.229, .224, .225], np.float32)
    def flush():
        with torch.inference_mode(): q = m(torch.from_numpy(np.stack(buf).transpose(0, 3, 1, 2))).last_hidden_state[:, 0].numpy()
        for (a, b), z in zip(pos, q): E[a, b] = z
        buf.clear(); pos.clear()
    while i <= last:
        if not cap.grab(): break
        if i in want:
            _, im = cap.retrieve(); H, W = im.shape[:2]; r = want[i]; s = side * H / 112
            for b in (0, 1):
                cx, cy = C[r, b] * H
                M = np.array([[(-s if flip else s), 0, cx - (-s if flip else s) * 55.5], [0, s, cy - s * 55.5]])
                z = cv2.warpAffine(im, M, (112, 112), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                if A.smoke and r % 40 == 0: cv2.imwrite(f"{A.out}/look_{v}_{i}_{b}.png", z)
                buf.append((z[:, :, ::-1].astype(np.float32) / 255 - mu) / sd); pos.append((r, b))
            if len(buf) >= 64: flush()
        i += 1
    if buf: flush()
    miss = int((E[:, 0] == 0).all(1).sum()); assert miss <= 2, (v, miss)
    np.save(out + ".tmp.npy", E); os.replace(out + ".tmp.npy", out); return time.time() - t0, len(fr)
def jobs():
    load(); files = {os.path.basename(p): p for p in glob.glob(A.proj + "/videos/**/*.mp4", recursive=True)}; J = []
    use = ["video", "frame", "width", "height"] + [a + str(i) for i in (11, 12, 23, 24, 27, 28, 29, 30, 31, 32) for a in "xy"]
    for v, q in pd.read_csv(A.proj + "/data/keypoints_all.csv", usecols=use).groupby("video"):
        if v not in D: continue
        q = q.set_index("frame").reindex(D[v]["fr"]); W = (q.width / q.height).values; P = lambda i: np.column_stack([q[f"x{i}"].values * W, q[f"y{i}"].values])
        hip = (P(23) + P(24)) / 2; T = float(np.nanmedian(np.linalg.norm((P(11) + P(12)) / 2 - hip, axis=1))); flip = np.polyfit(np.arange(len(hip)), np.nan_to_num(hip[:, 0]), 1)[0] < 0
        L, R = (P(27) + P(29) + P(31)) / 3, (P(28) + P(30) + P(32)) / 3; s = -1 if flip else 1; lead = (P(27)[:, 0] * s >= P(28)[:, 0] * s)[:, None]
        J.append((v, files[v] if v in files else files[v + ".mp4"], D[v]["fr"], np.nan_to_num(np.stack([np.where(lead, L, R), np.where(lead, R, L)], 1)), 0.9 * T, bool(flip)))
    return J
if __name__ == "__main__":
    os.makedirs(A.out, exist_ok=True); J = jobs(); J = [J[0], J[150]] if A.smoke else J; print(len(J), "clips", flush=True); t0 = time.time(); n = 0
    with ProcessPoolExecutor(A.workers) as ex:
        for k, f in enumerate(as_completed([ex.submit(clip, j) for j in J]), 1):
            s, m = f.result(); n += m
            if k % 10 == 0 or A.smoke: print(f"{k}/{len(J)} clips, {n} frames, {(time.time()-t0)/60:.1f} min", flush=True)
    print("ALL DONE", flush=True)
