# What could not be checked, 31 December 2026

## Known only from the team, not from any file
- Why 21 of the 22 left-out clips were left out. The reasons were given from memory after the experiments. For the other one, the
  note written at the time says the pose tracked a person in the background.
- That the person who judged legality is not one of the 24 bowlers and not on the team. The judging was by eye; the labelling
  tool itself says a 15 degree bend cannot be seen reliably in this video.
- That all bowlers were adults, and the groups institute, regular, casual and non-bowler.
- Written consent is still to be collected from all 24 bowlers by email.
- Ball speed, run-up speed, effort and age of the bowlers. No file has them.

## Results that cannot be recomputed exactly
- The browser test was run again on 31 December with the new website model: 16 of 18 events exact, two one frame off. It is run by
  hand, so it cannot be repeated from a script.
- The first, simpler heel and toe test on the same clips: no saved output.
- That the picture settings were fixed before the run: only a note in the script says so.
- That no other window, filter or sampling width was tried before: no log was found, which does not prove it.

## Sources not opened in full
- Winter 1990 (0.818H and 0.530H): the book is not available here. The stride and release height values depend on it.
- Abraham et al. 2025: abstract and record only.
- DeepSportradar-v2: record and the authors' README only.
- Evans et al. 2021 and Mundt et al. 2024: abstracts only.
- Scopus, Web of Science, IEEE Xplore and Google Scholar were not searched.

## Not tested at all
- Whether the hand marks are the true contact frames. There was no force plate.
- Pose accuracy on our own videos.
- Accuracy of the browser version on all clips.
- Whether phases are better than direct event labels, and what the normalisation adds.
- The bootstrap intervals keep the trained models fixed, so they leave out the change from training on other bowlers.
- Only one way of forming the six groups of four bowlers was tried.

## Limits of the review
- The reviewing agents were language models of the same family.
- `check_claims.py` recomputes the numbers it has a pattern for. Methods, citations and comparisons were read, not tested by a script.
- The CVsports 2027 call was not out when last searched (30 December), so page limit, anonymity and AI rules are unknown.
