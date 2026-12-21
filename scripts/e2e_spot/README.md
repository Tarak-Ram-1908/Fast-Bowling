# E2E-Spot comparison

E2E-Spot (Hong et al., ECCV 2022, https://github.com/jhong93/spot, BSD-3 licence) is a standard deep learning method for finding
exact moments in sports video. It learns from the pixels end to end. Reviewers will expect our forest to be compared with it on
the same clips. These scripts prepare our data in its format, train it on a cloud GPU, and score it exactly like the forest.

| Script | What it does |
|---|---|
| `make_frames.py` | cuts the frames the forest was tested on, 224 pixels high, into `work/e2e/frames/` (about 2.4 GB) |
| `make_labels.py` | writes the label files for 6 folds of whole bowlers (4 test, 3 to pick the epoch, 17 to train) |
| `make_notebook.py` | writes `kaggle_e2e_spot.ipynb`, which trains and saves each fold's test scores |
| `score_e2e.py` | scores the results: within 3 frames, error in frames, and the change against the forest with a 95% interval |

Settings are E2E-Spot's published defaults (RegNet-Y 200MF with GSM, GRU, 100-frame clips, 50 epochs of 500,000 frames), with
whole frames (no crop). Folds and settings are fixed before any result is seen.

## Steps

From the project folder (needs `work/dense_feat.csv`, see `scripts/foot_pictures/README.md`):

    py -3.13 scripts/e2e_spot/make_frames.py work/dense_feat.csv work/e2e --workers 4
    py -3.13 scripts/e2e_spot/make_labels.py work/e2e

Then, **only after the bowlers' signed consent covers processing on cloud computers**:

1. Zip `work/e2e/frames` and `work/e2e/data` together and upload them as a **private** Kaggle dataset.
2. Upload `kaggle_e2e_spot.ipynb` to Kaggle, add the dataset, turn on GPU and Internet.
3. Run it once with `SMOKE = True`. It takes a few minutes and checks the setup.
4. Set `SMOKE = False` and the `FOLDS` for this session, then Save & Run All.
5. Download each session's `results/` folder into one folder, then:

       py -3.13 scripts/e2e_spot/score_e2e.py work/e2e RESULTS_FOLDER --forest work/feet_img

The notebook also runs on any rented GPU with Jupyter: set the two paths at the top of the second cell.

## How long (estimates)

E2E-Spot's paper reports about 5 minutes per epoch on an RTX A5000 for 224 x 224 input. Our whole frames are 224 x 398, about
1.8 times the pixels. The smoke run prints the real speed, so check it before planning.

| GPU | Default schedule, per fold | All 6 folds | Short schedule (100,000 frames per epoch), all 6 |
|---|---|---|---|
| Rented RTX 4090 | about 4 h | about 1 day | about 5 h |
| Kaggle T4 x2 (free, 30 h a week, 12 h per session) | 10 to 12 h | about 70 h, 2 to 3 weeks of quota | about 15 h, one week |
| Colab free T4 | about 20 h | not practical: sessions stop after a few hours | not practical |
| Colab Pro (L4 or A100) | 3 to 10 h | more than one month's units | about 12 h |
