"""Shared by freeze.py, predict.py and run_test.py: paths, fingerprints, and loading the paper's own code."""
import os, sys, hashlib, json, subprocess, glob
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)).replace("\\", "/")
NEW = ROOT + "/new_bowlers"; FROZEN = NEW + "/frozen"; MANIFEST = HERE + "/frozen_models.json"
# every file that decides an answer.  Text files are compared without their line endings, which git may change.
FILES = ["data/labels.csv", "models/pose_landmarker_heavy.task", "scripts/run_pose.py", "scripts/make_features.py", "scripts/extract_events.py",
         "scripts/foot_pictures/hyb.py", "scripts/foot_pictures/feet_test.py", "scripts/foot_pictures/feet_images.py", "scripts/foot_pictures/feet_img_test.py",
         "scripts/new_bowler_test/common.py", "scripts/new_bowler_test/predict.py", "scripts/new_bowler_test/run_test.py"]
def sha(path, text=False):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if text: h.update(f.read().replace(b"\r\n", b"\n"))
        else:
            while b := f.read(1 << 20): h.update(b)
    return h.hexdigest()
def dino():
    from huggingface_hub import snapshot_download
    return glob.glob(snapshot_download("facebook/dinov2-small", local_files_only=True) + "/*.safetensors")[0]
def file_hashes():
    r = {f: sha(f"{ROOT}/{f}", text=not f.endswith(".task")) for f in FILES}; r["DINOv2-small weights"] = sha(dino()); return r
def versions():
    from importlib.metadata import version
    return {p: version(p) for p in ("scikit-learn", "numpy", "pandas", "scipy", "mediapipe", "opencv-contrib-python", "torch", "transformers")}
def paper_code(project, features, folder):
    """feet_img_test.py with its helpers, pointed at a project folder.  They read their settings from the command line, so it is set here."""
    sys.argv = ["x", project, features, folder]; sys.path[:0] = [ROOT + "/scripts/foot_pictures", ROOT + "/scripts"]; os.chdir(folder)
    import feet_img_test as T
    return T
def git(*a): return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()
def committed(path):
    """Commit that last changed a file, or None if it has changes that are not committed."""
    return None if git("status", "--porcelain", "--", path) else (git("log", "-1", "--format=%h %cI", "--", path) or None)
