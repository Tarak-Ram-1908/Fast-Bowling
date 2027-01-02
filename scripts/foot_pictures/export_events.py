"""Save the per-clip events behind the paper's foot table as CSV files, so the rates can be rechecked.

Reads the saved runs in experiments/leak_test/ (kept on the authors' computer) and writes
data/events_foot.csv: one row per clip, seed and model. Clips are named by video file only.
Run from the project folder:  py -3.13 scripts/foot_pictures/export_events.py
"""
import glob
import json

import pandas as pd

RUNS = "experiments/leak_test/"
MODELS = {  # name -> saved runs; "one out" = one bowler held out, "six groups" = four at a time
    "heel_toe, one out": "feet/feet_s{}_*.json",
    "heel_toe + pictures, one out": "feet_img/img_s{}_*.json",
    "heel_toe, six groups": "feet6/h6_s{}_*.json",
    "heel_toe + pictures, six groups": "feet_img6/f6_s{}_*.json",
}
EVENTS = ["bfc", "ffc", "release"]

labels = pd.read_csv("data/labels.csv").set_index("video")
rows = []
for model, pattern in MODELS.items():
    for seed in range(5):
        clips = {}
        for path in glob.glob(RUNS + pattern.format(seed)):
            with open(path) as fh:
                clips.update(json.load(fh))
        assert len(clips) == 266, (model, seed, len(clips))
        for video in sorted(clips):
            row = {"model": model, "seed": seed, "video": video}
            for event, pred in zip(EVENTS, clips[video]["dense"]):
                row[f"true_{event}"] = int(labels.loc[video, event])
                row[f"pred_{event}"] = pred
            rows.append(row)

out = pd.DataFrame(rows)
for event in EVENTS:
    out[f"pred_{event}"] = out[f"pred_{event}"].astype("Int64")  # blank = event not found
out.to_csv("data/events_foot.csv", index=False)

hit = pd.DataFrame({e: ((out[f"pred_{e}"] - out[f"true_{e}"]).abs() <= 3).fillna(False).astype(float)
                    for e in EVENTS})
hit["both"] = hit.bfc * hit.ffc
print((100 * hit.groupby(out.model).mean()).round(1).to_string())
