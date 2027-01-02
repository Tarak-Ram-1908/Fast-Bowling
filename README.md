# Delivery Stride

Fast bowling technique measured from a single side-on phone video. Upload one
delivery and get twelve kinematic measurements back; the eight that share a
definition with Worthington (2010) are compared against his elite reference
values.

Built as a data science course project at IIITDM Kancheepuram.

**Try it: https://tarak-ram-1908.github.io/Fast-Bowling/** — the whole
analysis runs in your browser, so your video never leaves your device.

## How it works

MediaPipe gives 33 body landmarks per frame. Sixteen per-frame features are
computed from those, then stacked across an eleven-frame window so the model can
see motion rather than only position. A random forest labels each frame with
the phase of the delivery it belongs to, the phase blocks give the three event
instants — back foot contact, front foot contact, ball release — and the twelve
measurements are geometry at those frames.

## Accuracy

Validated leave-one-bowler-out across 24 bowlers, so every number below comes
from a model that never saw that bowler during training. Rates are shares of
266 deliveries, scored on every frame and averaged over five training runs: a
clip that yields no phase block counts as a failure, not as a missing value.

| | within 3 frames of a hand mark |
|---|---|
| ball release | 97.8% |
| front foot contact | 96.3% |
| back foot contact | 80.1% |

Mean absolute timing error is 0.76 frames (6.3 ms) for ball release, 1.06
frames (8.8 ms) for front foot contact and 2.22 frames (18.5 ms) for back foot
contact.

The model uses 16 whole-body features and 24 foot columns (ankle, heel and toe of
both feet, `scripts/foot_features.py`). Without the foot columns, back foot
contact was right on 58.6% of the same deliveries, little better than a simple
rule (detected release minus the usual gap), which gets 56.4%. The report's main
tables describe that earlier 16-feature model.

Adding a picture of each foot in every frame, described by a pretrained image network
(DINOv2-small, not retrained), raises back foot contact further to 87.5% in the same
test. But when four bowlers are held out at a time instead of one, the gain is only
2.5 points (77.7% to 80.2%), which could be chance, so it is not confirmed yet. The
website does not use it. See
`scripts/foot_pictures/`.

Plant angle, measured to Worthington's own definition, agrees with his elite group: 36.6°
against 36.3 ± 3.9. Event timing error alone moves this angle by 1.9°, so this does not show
how exact the measurement is. The angles have not been checked against a laboratory.

## Reading a single delivery

The numbers above are validated for the cohort. One clip is a much weaker
measurement, mostly because back foot contact is wrong about one time in five,
so the report guards each delivery:

- **Differences are shown on the body.** Every value more than 1 sd from the
  elite mean is drawn on the frame it was measured at: the measured segments
  in red, and where the elite average would put them dashed in blue.
- **The chosen frames are shown.** Each event frame is drawn with its skeleton
  and can be stepped ±1 or ±5 frames and re-measured, or confirmed as right.
- **Plausibility check.** Every value is also scored against our own 266
  deliveries (`models/cohort_stats.json`, rebuilt with
  `py -3.13 scripts/analyze.py --build-cohort data/measurements.csv`). Past 3 cohort sd it
  is reported as a probable detection error, not a finding; two or more values
  past 2 sd together raise a warning naming the likely mis-detected event.
- **Confidence per measurement**, inherited from the event frames it depends
  on: back foot contact starts moderate, and phase fragmentation, an unsure
  classifier edge, pose drop-out or hidden legs lower it further.
- **Several deliveries are averaged.** Upload up to six clips at once; the
  report leads with their mean and spread and leaves implausible values out.
- **Explanations, not prescriptions.** Values more than 1 sd from elite get a
  rule-based sentence quoting the published association, stated as an
  association across bowlers, never as advice on what to change.

## Folders

| Folder | What is in it |
|---|---|
| `docs/` | the website (GitHub Pages serves this folder, so it must keep this name) |
| `scripts/` | the Python pipeline, from labelling to the report's tables and figures |
| `data/` | labels, events and measurements as CSV files |
| `models/` | the trained forest, the pose model and the cohort statistics |
| `report/` | the course report, its figures and tables |
| `paper/` | the research paper draft |
| `web/`, `webtest/` | the Flask version, and the checks that the website matches Python |

Run every command from the project folder, not from inside `scripts/`. The one
exception is `scripts/foot_pictures/`, whose README explains how to run it.

## Running it

### The website (GitHub Pages)

`docs/` is a static site that runs the whole pipeline in the browser:
MediaPipe's browser build (the same pose model, `@mediapipe/tasks-vision`
1.0.1 to match Python's `mediapipe` 1.0.1) finds the body in every frame,
and `docs/js/core.js` is a line-for-line JavaScript port of `analyze.py` and
`measure_deliveries.py` — features, the 300-tree forest, event extraction,
measurements, plausibility, confidence and explanations. GitHub Pages serves
it from the `docs/` folder of `main`; there is no server, and videos stay on
the visitor's device.

After changing the model, the analysis or the report text, rebuild and check:

    py -3.13 scripts/train_foot_model.py         # retrain the website's forest (needs data/keypoints_all.csv)
    py -3.13 scripts/export_web.py               # forest, reference values, styles -> docs/
    py -3.13 webtest/dump_reference.py   # Python's results on six clips
    node webtest/check_port.mjs          # the port must reproduce them

**How closely the website matches Python.** Fed the same landmarks, the port
reproduces Python exactly: the forest's probabilities agree to 3e-9 over
1,500 rows, and on six clips from five bowlers every event, measurement
(within Python's 0.1 rounding), confidence level, warning and explanation is
identical. Run end to end on the same six clips in a Chromium browser (31 December 2026), with
the browser decoding the video and running MediaPipe itself, 16 of the 18 events matched
Python's exactly and the other two were one frame off. Landmarks differed by 1–2 pixels on
average. Of the 72 measurements, 57 agreed within 2 units (degrees or % of height). The
largest differences, up to 12°, were in the clip whose release was one frame off, in the arm
angle and knee extension; foot strike differed by up to 7° and wrist height at release by up
to 4.4% of height. Values at fast or tiny body parts are the least repeatable, in either
version.

A clip took 34–105 seconds in testing on a laptop (MediaPipe runs on the GPU
through WebGL where available, otherwise on the CPU) and longer on a phone.

### The Flask version (local, or any Python host)

    pip install -r requirements.txt
    py -3.13 web/app.py          # http://127.0.0.1:5000

Analyses run one at a time through a queue, so visitors see their place in
line. Clips are limited to 12 seconds and six per upload. Uploaded videos are
deleted once analysed, and reports an hour after they finish.

## What it does not do

It does not assess whether the bowling action is legal — elbow extension past
the permitted 15° cannot be judged from one side-on view. It says nothing about
injury risk: shoulder counter-rotation, the strongest published link between
technique and lower-back injury, is a transverse-plane measurement needing a
second camera behind the bowler.

## Data

24 bowlers, 288 deliveries, filmed at 120 fps on three days in September and
October 2026. 266 deliveries were used and 22 left out: 14 from one bowler where the ball
slipped or the bowler stopped mid-way (some were released before the front foot landed, which
this method cannot handle), 5 where the recording started late, 2 where the pose followed people
in the background, and 1 illegal delivery. Most of these reasons were written down only after the
experiments. 21 of the used clips have 2 to 22 missing frames; 10 of them have the gap inside
the delivery, and the paper gives the results without those 10. The marks
were made by hand, and legality was judged by eye by an experienced bowler from the institute
team who is neither an author nor one of the 24 bowlers.
