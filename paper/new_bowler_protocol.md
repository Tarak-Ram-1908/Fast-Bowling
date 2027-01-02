# New-bowler test: rules written before any new bowler is recorded

Written on 21 December 2026, before recording. Commit this file before the recording session, so its date shows the
rules came first. Any change after that is listed at the end, with its date and reason.

## Question

Do the gains seen on our 24 bowlers hold for bowlers the models have never seen?

1. **Main question:** does adding foot pictures to the heel/toe forest raise back foot contact (BFC) detection?
   On the current bowlers it went from 79.6% to 87.3%.
2. **Second question:** does adding the heel and toe columns to the 16-feature forest raise BFC detection?
   On the current bowlers it went from 57.5% to 79.6%, both trained on every frame.
3. **Comparison:** how does E2E-Spot do on the same new clips?

## New data

- 10 to 20 bowlers who are not among the 24, recorded in January 2027. Every bowler is 18 or
  older and gives written consent by email before filming.
- Same setup as before: one phone, side-on, 120 frames a second, landscape, whole delivery from run-up to follow-through
  in frame, at a similar distance. About 10 deliveries per bowler.
- A clip is left out only for a reason that can be seen without any model: bowler not fully in frame, the view blocked,
  another person tracked as the bowler, or the delivery not complete. The reason is written down with
  `scripts/mark_unusable.py` before any model is run on the new clips.

## Hand marks

- The run-up start, BFC, front foot contact (FFC), release and follow-through end are marked by hand, with the same
  definitions and tool as before (`scripts/label_events.py`), without seeing any model output.
- A second person marks at least 30 of the new clips, chosen at random, for the agreement check.
- The marks are saved and committed before any model is run on the new clips. They are not changed after that.

## Models (all frozen now; none is changed after seeing new data)

All are trained once on the 24 current bowlers (267 clips), with the settings in the paper and in
`scripts/foot_pictures/`. Pose is MediaPipe with `models/pose_landmarker_heavy.task`, on every frame.

| Name | What it is |
|---|---|
| M0 | random forest, 16 body features, trained on every frame |
| M1 | M0 plus the 24 heel and toe columns |
| M2 | M1 plus the foot pictures (DINOv2-small, not retrained; logistic regression with C = 0.001) |
| E | E2E-Spot with its published defaults (RegNet-Y 200MF with GSM, GRU, 50 epochs of 500,000 frames, whole frames 224 pixels high), trained on 21 bowlers; Anirudh, Charan and Lohith pick its best epoch |

The forests are run with seeds 0 to 4, and their results averaged. Events are read from the phase blocks exactly
as in the paper. For E2E-Spot, each event is the frame where its score is highest.

The contact rule (foot back at its own standing height) is **not** part of this test. If it is tried on the new
clips, it is reported as exploratory.

## Scoring

- An event is correct if it is within 3 frames (25 ms) of the hand mark. A missing event counts as wrong.
- The frames scored are the frames with pose features, as for the current clips.
- **Main result:** BFC rate of M2 minus M1 on the new clips. The 95% interval comes from resampling whole new bowlers
  (20,000 resamples, seed 0).
- **Second result:** BFC rate of M1 minus M0, with the same interval.
- Also reported: FFC, release, both contacts, mean error in frames, each model against the second annotator, E
  against M2 with the same interval, and results for each bowler.

## What we will call the result

- **Confirmed:** the lower end of the 95% interval of the gain is above zero.
- **Not confirmed:** otherwise. This is reported as plainly as a confirmed result, in the paper and the report.
- With 10 to 20 new bowlers the interval will be wide. A gain the size of the pictures gain (about 8 points) may not
  be confirmed even if it is real, so more new bowlers make a clear answer more likely.

## After the test

The new bowlers may then be added to training for the website and for later work. Anything done after the test
is reported separately from it, and any further analysis of the new clips is called exploratory.

## Changes after this date

**27 December 2026, before any new bowler was recorded.** Added information only. The questions, models, scoring and
the rule for "confirmed" are unchanged.

- The 79.6% to 87.3% in question 1 comes from holding out one bowler at a time. When four bowlers are held out at a time
  (six groups, 20 training bowlers), pictures raise BFC only from 77.5% to 79.6% (+2.1 points, 95% interval -4.3 to
  +8.6), and release falls from 97.7% to 95.2%. Reason for this note: the plan gave only the stronger of the two results.
- So the real gain may be nearer 2 points than 8. A gain that small would very probably not be confirmed with 10 to 20
  new bowlers.

**30 December 2026, before any new bowler was recorded.** The questions, models, scoring and the rule for "confirmed" are
unchanged.

- Decision by the team: we will film the new bowlers and report whatever result we get, good or bad, in the paper and
  the report.
- One clip with an illegal delivery was removed from the 267 training clips, so the models are trained on 266 clips from
  the same 24 bowlers. The rates quoted above were measured before this; the new ones are in the next note.

**31 December 2026, before any new bowler was recorded.** Added information only. The current-bowler rates, measured again on the
266 clips:

- Question 1: heel and toe 80.1%, with pictures 87.5%. With four bowlers held out at a time, 77.7% to 80.2% (+2.5 points, 95%
  interval -4.5 to +9.6), and release falls from 98.1% to 95.6%.
- Question 2: 57.6% to 80.1%, both trained on every frame.

**2 January 2027, before any new bowler was recorded.** The questions, models, scoring and the rule for "confirmed" are
unchanged.

- Under "New data", the sentence "Each bowler (and a parent or guardian, if under 18) signs the consent form before
  filming" was replaced by "Every bowler is 18 or older and gives written consent by email before filming". Reason: the
  team decided to record adults only and to collect consent by email instead of on a signed form.

**2 January 2027, second note, before any new bowler was recorded.** The questions, models, scoring and the rule for "confirmed"
are unchanged.

- Order of the steps. "New data" says a clip is left out before any model is run, but whether another person was tracked as the
  bowler can only be seen after MediaPipe has found the body points. The order is therefore: (1) hand marks saved and committed;
  (2) body points found; (3) one picture per clip, with the skeleton drawn at BFC, FFC and release, checked by eye, and clips where
  another person was tracked left out, with the reason written down and committed; (4) only then M0, M1, M2 and E are run.
  The other reasons for leaving a clip out are still decided before step 2. A clip where the bowler was tracked badly, or not
  found, stays in, and its missing events count as wrong.
- M0, M1 and M2 were trained and frozen on 2 January 2027, 9:57 am. Their SHA-256 fingerprints, and those of the scripts that run the
  test, are in `scripts/new_bowler_test/frozen_models.json`. E is not trained yet; it will be trained on the 21 current bowlers
  named above and frozen before it is run on any new clip.
- The new bowlers are named by codes (N01, N02, ...) in the public files.
