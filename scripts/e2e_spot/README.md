# E2E-Spot comparison

E2E-Spot (Hong et al., ECCV 2022, https://github.com/jhong93/spot, BSD-3 licence) is a standard deep learning method for finding
exact moments in sports video. It learns from the pixels end to end. Reviewers will expect our forest to be compared with it on
the same clips. These scripts prepare our data in its format, train it on a cloud GPU, and score it exactly like the forest.

| Script | What it does |
|---|---|
| `make_frames.py` | cuts the frames the forest was tested on, 224 pixels high, into `work/e2e/frames/` (about 2.4 GB) |
| `make_labels.py` | writes the label files for 6 folds of whole bowlers (4 test, 3 to pick the epoch, 17 to train) |
| `make_notebook.py` | writes `kaggle_e2e_spot.ipynb`, which trains and saves each fold's test scores |
| `forest_6fold.py` | tests our own forest (heel, toe and pictures) on the same 6 folds, so both methods learn from the same 20 bowlers |
| `score_e2e.py` | scores the results: within 3 frames, error in frames, and the change against the forest with a 95% interval |

Settings are E2E-Spot's published defaults (RegNet-Y 200MF with GSM, GRU, 100-frame clips, 50 epochs of 500,000 frames), with
whole frames (no crop). Folds and settings are fixed before any result is seen.

One clip (VID20260920093852, an illegal delivery) was removed from our data on 30 December 2026, after folds 0 and 1 were finished
and fold 2 was part way. Folds 3 to 5 are trained without it (`make_notebook.py --leave-out VID20260920093852`). In the earlier folds
it was one of the 184 training clips of fold 2, one of the 38 clips that pick fold 0's epoch, and one of fold 1's 42 test clips,
where it is not scored.

## Steps

From the project folder (needs `work/dense_feat.csv`, see `scripts/foot_pictures/README.md`):

    py -3.13 scripts/e2e_spot/make_frames.py work/dense_feat.csv work/e2e --workers 4
    py -3.13 scripts/e2e_spot/make_labels.py work/e2e

Then, **only after the bowlers' signed consent covers processing on cloud computers**:

1. Zip `work/e2e/frames` and `work/e2e/data` together (not `clips.json` or `folds.json`, which hold names) and upload the zip as a
   **private** Kaggle dataset.
2. Upload `kaggle_e2e_spot.ipynb` to Kaggle, add the dataset, turn on GPU and Internet.
3. Run it once with `SMOKE = True`. It checks the whole setup in about 10 minutes.
4. Set `SMOKE = False` and the fold, then Save & Run All. A session stops cleanly after about 6.5 hours (`SESSION_HOURS`). Add its
   output as an input of the next session, which carries on from the last finished epoch. One fold needs about 3 sessions.
5. Download each session's `results/` folder into one folder, then:

       py -3.13 scripts/e2e_spot/score_e2e.py work/e2e RESULTS_FOLDER --forest work/feet_img6

The notebook also runs on any rented GPU with Jupyter: set the two paths at the top of the second cell.

## Changes to the E2E-Spot code

The notebook patches a fixed version of E2E-Spot. None of the changes alter the method:

- our folds are added to its dataset list, and small fixes let it run on today's PyTorch, numpy and Kaggle (with `timm` 0.6.13)
- pictures travel between processes as whole numbers and become decimals on the GPU. Checked against the original code: same labels,
  pictures equal to within 0.000003. This needs a quarter of the memory
- `cudnn.benchmark` is off. With two GPUs its search was repeated at every step, which made training 3 times slower
- memory use grows a little every epoch (cause not found; one session was killed after 14 epochs), so the training process restarts
  every 3 epochs and carries on from its saved state. If it is killed, it carries on from the last finished epoch
- training can stop after a finished epoch and continue in a new session. Checked: no epoch missing or repeated, and the learning
  rate follows the same schedule

## How long

Measured on Kaggle T4 x2 (free, 30 hours a week): 1.74 s per training step, so about 21 minutes per epoch, **about 18 hours per fold
and about 110 hours for all 6 folds** (4 weeks of free quota). Other GPUs were not measured.
