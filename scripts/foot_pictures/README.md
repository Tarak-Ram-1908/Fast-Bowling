# Foot pictures test (paper Table VII, report Section 6.8)

These scripts give the last two rows of the foot table: the forest with heel and toe
columns, then with pictures of each foot added. Both use leave-one-bowler-out testing
on every frame, with five random seeds.

| Script | What it does |
|---|---|
| `hyb.py` | shared parts: loads the clips, the training frames, the 11-frame window, the forest and the event rule |
| `feet_test.py` | heel and toe: adds 24 foot columns to the 16 body features |
| `feet_images.py` | cuts a 112 x 112 picture around each foot in every frame and describes it with DINOv2-small (not retrained) |
| `feet_img_test.py` | heel, toe and pictures, seed 0; also saves events from the pictures alone |
| `feet_img_seeds.py` | the same for seeds 1 to 4 (the picture part is worked out once per bowler and reused) |
| `feet_img_score.py` | scores all five runs: rates, the 95% interval over bowlers, and per-bowler results |

The results files are large, so run everything inside a `work/` folder in the project
(git ignores it). You need `data/keypoints_all.csv` (MediaPipe on every frame) and, for
the pictures, the videos in `videos/`. Neither is in the repository. The pictures also
need `torch` and `transformers` (tested with torch 2.10, transformers 5.3, scikit-learn
1.8). The first run downloads DINOv2-small from Hugging Face.

From the project folder, in PowerShell:

    mkdir work; cd work
    py -3.13 ../scripts/make_features.py ../data/keypoints_all.csv --out dense_feat.csv
    $env:SEEDS = "0,1,2,3,4"; py -3.13 ../scripts/foot_pictures/feet_test.py .. dense_feat.csv feet --workers 6
    py -3.13 ../scripts/foot_pictures/feet_images.py .. dense_feat.csv img --workers 3
    py -3.13 ../scripts/foot_pictures/feet_img_test.py .. dense_feat.csv feet_img --workers 3
    py -3.13 ../scripts/foot_pictures/feet_img_seeds.py .. dense_feat.csv feet_img --workers 3
    py -3.13 ../scripts/foot_pictures/feet_img_score.py

Every step can be resumed: it saves one file per bowler and skips files already made.
On a laptop with 16 GB of memory, the training steps take several hours each. Use
fewer workers if memory runs low.

Expected result: back foot contact 79.6% with heel and toe, 87.3% with pictures added
(gain 7.8 points, 95% interval 0.5 to 16.0). Front foot contact 96.0% then 97.2%,
release 97.5% both times. The pictures alone find back foot contact on 64.8%.

The website does not use the pictures. It runs the heel and toe forest from
`scripts/train_foot_model.py`.
