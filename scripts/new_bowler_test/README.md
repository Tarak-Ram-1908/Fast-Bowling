# New-bowler test

Runs the test described in `paper/new_bowler_protocol.md`: three models, trained once on the 24 current bowlers and then frozen, are
tried on bowlers none of them has seen.

| Script | What it does |
|---|---|
| `freeze.py` | trains the models (M0: 16 body features, M1: + heel and toe, M2: + foot pictures; five forests each) and writes `frozen_models.json` |
| `run_test.py` | the steps below; each one checks that the one before it was done and committed |
| `predict.py` | runs the frozen models; it is given a labels file with every mark set to 0, so it cannot use the hand marks |
| `frozen_models.json` | date and SHA-256 fingerprint of every model and of every file the test uses; the test stops if one has changed |

The models, the videos and the pictures stay on the team's computer in `new_bowlers/` (not in git).

## Steps

Commit `frozen_models.json` **before filming**. Then, from the project folder:

1. Put each bowler's videos in a folder of their own, named by a code: `new_bowlers/videos/N01/`, `N02/`, ... Codes, not names, because
   the marks file is public. Keep the list of names and codes, and the consent emails, outside the repository.
2. Mark the clips, without seeing any model's answer. Press `x` for a clip that cannot be used, then write the reason:

       py -3.13 scripts/label_events.py new_bowlers/videos --out data/labels_new.csv
       py -3.13 scripts/mark_unusable.py CLIP.mp4 "the reason" data/labels_new.csv

3. Pick 30 clips at random for the second person, who marks them without seeing the first marks:

       py -3.13 scripts/new_bowler_test/run_test.py second
       py -3.13 scripts/label_events.py new_bowlers/second --out data/labels_new_second.csv

4. **Commit both marks files.** They are not changed after this; the later steps stop if a mark differs.
5. Find the body points (MediaPipe; this is the slow step). Then look at every picture in `new_bowlers/check/`. If the skeleton is on another
   person, leave the clip out with `mark_unusable.py` and commit again. A clip where the bowler was tracked badly stays in.

       py -3.13 scripts/new_bowler_test/run_test.py pose

6. Run the frozen models once, commit `data/events_new.csv`, then score:

       py -3.13 scripts/new_bowler_test/run_test.py test
       py -3.13 scripts/new_bowler_test/run_test.py score

The fourth model of the protocol, E2E-Spot trained on 21 bowlers, is trained on Kaggle and is not part of these scripts yet.
To be scored, its answers are added to the events file as model `E`.

## Rehearsal

On 2 January 2027 the whole chain was tried with a current bowler (Junior5, 4 clips) in the place of a new one: models trained on the other 23
bowlers (seeds 0 and 1), then every step from the video on. All 72 events
(3 models, 2 seeds, 4 clips, 3 events) were identical to those of the paper's own run.
The scoring step, given the paper's saved leave-one-bowler-out answers, gives the paper's rates.
