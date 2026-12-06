# Challenges: scoring and evaluating intersections

Problems hit while tuning the cost function, scoring the UAVDT intersections, and scoring
the Lethbridge drone footage (December 2026), and how each was handled.

**Most important for the results:**
- UAVDT clips are shorter than a light cycle, so most waits are cut off (item 3).
- Night-time tracking splits long waits into short ones (item 6).
- In new footage, static objects (snow, a traffic island) were detected as vehicles waiting
  the whole clip (items 11 and 12). Under `t^a`, that's the costliest possible error.

## Environment

1. **Python 3.11.0 could not unpack the dataset.** `download_data.py` calls
   `tarfile.extractall(filter="data")`, which only exists from Python 3.11.4 on. The local
   default was 3.11.0, so the download crashed straight away. A project venv on Python 3.12.4
   (close to Colab) fixed it without changing code.
2. **One 8 GB GPU shared with training.** YOLO and then RF-DETR training (from
   `train_colab.ipynb`) used ~6.4-6.9 of 8 GB the whole time. Detection on the same GPU
   risked crashing training with an out-of-memory error, so all scoring detection ran on the
   CPU at ~5-6 FPS (25,000+ frames, about 75 minutes), and the work needing no detector
   (ground-truth analysis) went first.

## UAVDT data and tuning

3. **UAVDT clips are shorter than a light cycle.** The intersection sequences run 10 to
   65 s. A red phase is often 30 to 90 s, so many waits are cut off by the start or end of
   the clip (censored). Those waits are underestimated, and with `t^a` their share of the
   cost grows with `a`. Every report shows the cut-off share. Validation ground truth,
   `a = 2`:

   | Sequence | Annotated length | Vehicles | Waited | Cost from cut-off waits | Cost from vehicles stopped the whole clip |
   |---|---:|---:|---:|---:|---:|
   | M0101 | 13.6 s | 19 | 5 | 100 % | 44 % |
   | M0204 | 11.7 s | 21 | 7 | 57 % | 0 % |
   | M0501 | 11.7 s | 17 | 1 | 0 % | 0 % |
   | M0702 | 25.9 s | 89 | 59 | 83 % | 37 % |
   | M0901 | 63.5 s | 21 | 7 | 99 % | 0 % |

   Across the validation clips the cut-off share rises from 67 % at `a = 1` to 83 % at
   `a = 2` and 91 % at `a = 3` (median). UAVDT scores are snapshots of one moment in the
   light cycle, not efficiency over full cycles. The 4-5 minute Lethbridge clips (4-8 %
   cut-off) are much better suited.
4. **No ground truth for "waiting".** UAVDT labels boxes and identities, not whether a
   vehicle is stopped at a light. Parameters can only be chosen so the tool agrees with the
   same scoring run on ground-truth tracks, plus the physical speed distribution.
5. **The parameter search could reward a degenerate setting.** Lower speed thresholds
   shrink the ground-truth waits as well as the predicted ones, and two small numbers agree
   easily (a setting where nobody waits would agree perfectly). The best-scoring grid
   points were partly "better" for that reason: one had M0501's ground-truth score drop from
   2.1 to 0.1. The search was used to show the thresholds hardly matter, and the values were
   kept at physically grounded ones (see `cost_function_tuning.md`).
6. **Night-time tracking splits long waits.** On M0901 (night, validation) 22
   ground-truth vehicles became 74 predicted track IDs with 43 ID switches, even with track
   stitching (4 s, 0.6 box sizes). Each switch splits one long wait into short ones, which
   `t^a` undervalues: the predicted score was 54 % below the ground-truth score at `a = 2`
   (mean wait 10.0 s → 6.2 s). No threshold setting fixed it. It's a detection and tracking
   limit in low light, and one reason a smaller exponent (1.5) was chosen.
7. **Parking lots inside the frame.** M0101 and M0702 (validation) include parking lots.
   The parked-vehicle rule needs a vehicle stationary for over 120 s, which never happens in a
   clip under a minute, so parked cars count as vehicles waiting the whole clip. 37-44 % of
   those clips' cost came from vehicles stopped for the entire clip, queued or parked; the
   two can't be told apart.

## Lethbridge footage (`data/lethbridge_intersection/`)

Two clips: `DJI_0233.MP4` (259 s, X-shaped four-way junction) and `DJI_0232.MP4` (307 s,
four-way junction of divided roads).

8. **The ROI tool is interactive.** `assess_intersection.py roi` needs mouse clicks on a
   window, which can't be done in an unattended run. The ROI polygons were written by hand
   from a coordinate grid drawn on frame 0 of each clip, then checked as overlays.
9. **The drone climbs mid-clip in both videos.** DJI telemetry (subtitle track) shows
   DJI_0233 hovering at about 86 m, climbing to ~103 m around 48-68 s, then hovering
   there. DJI_0232 hovers at ~89 m, drifts ~1.4 m sideways around 110 s, and climbs to ~110 m
   around 203-220 s. Everything in the frame shrinks by 17-20 % during a climb, which a fixed
   ROI or a fixed pixel speed would get wrong. The camera-motion compensation fits a similarity
   transform (including scale and rotation), and speeds are in box sizes per second, so neither
   depends on altitude. The annotated videos were checked during the climbs: the ROI stays on
   the road, and queues stay correctly marked.
10. **The ROI also has to fix the scored area.** As the drone climbs, more of each approach
    comes into view. Without an ROI, queues far up an arm would only count after the climb.
    Drawing the ROI on frame 0 (the stabilised reference) keeps the same patch of road for
    the whole clip.
11. **False detection on snow (DJI_0233).** UAVDT (Chinese cities, no snow) has no scenes
    like this. On a 150-frame smoke test the detector put a steady "vehicle" box on a bright
    patch of snow and brush on the east bank. It never moves, so the scorer counted it as a car
    waiting the whole clip. The road-surface ROI removes it and anything else off the road.
12. **A traffic island scored as a car waiting three minutes (DJI_0232).** The first full
    run of DJI_0232 had one "vehicle" waiting 175 s, 18 % of the clip's total cost. It was a
    false detection (confidence 0.37 to 0.78) on the nose of a traffic island with a signal
    pole, cut off by the bottom edge of the frame. Three things combined:
    - The detector had never seen this kind of object from above in UAVDT.
    - The parked-vehicle rule needs a track to be stopped for its *entire* visible life. The
      truncated box grew and shrank against the frame edge, which read as a 1.6 s "move", so
      the rule didn't fire.
    - Track stitching then joined four later short tracks on the same spot onto it.

    Cutting the island out of the ROI fixed it: score 85.9 → 64.7, cut-off share of cost
    24 % → 8 %, longest wait 175 s → 71 s. Lesson: check the longest waits in every new clip
    by eye. A single false "parked" detection can dominate the score, because `t^a` rewards
    exactly that kind of wait. A more robust parked rule (e.g. "stopped for at least 95 % of
    a long track") would catch this automatically, but it could also misclassify a real car
    that waited two minutes, so it was left as a suggestion.
13. **Small suspect boxes remain.** Spot checks found three short "waiting" tracks with boxes
    much smaller than a car: a 3.6 s one on the right arm of DJI_0232, plus two waiting 3.5 s
    and 5.9 s whose boxes are under 60 % of the median vehicle size. They may be false
    detections or small vehicles, which weren't checked. Each is ≤ 0.2 % of its clip's
    cost, so they were left in.
14. **Splitting waits by approach is layout-specific.** DJI_0233's arms run diagonally, so
    image quadrants separate them, but DJI_0232's arms enter from the left, top, right and
    bottom, so quadrants would mix two arms each. `code/approach_breakdown.py` instead splits
    each junction with rays from its centre through its corner islands, set per clip in the
    ROI JSON (`approach_boundaries`). Arms are named by their position in the image: the DJI
    telemetry has GPS and altitude but no camera heading, so compass names cannot be assigned
    automatically.
15. **Frame rate is 29.97 FPS, not 30.** It's read from the video file, not assumed;
    UAVDT image sequences use 30.
16. **Scores from clips of different length can't be compared.** No wait can exceed
    the clip, so the 10-35 s UAVDT clips (scores 0.9-19.4) and the 4-5 minute Lethbridge
    clips (42.9 and 64.7) are on different scales. Rankings are only made within each set.
17. **The test split disagreed with validation on the exponent, at first sight.** The
    median error on test was lowest at `a = 2`, against the validation trend. The
    pooled and mean errors on test still rise with `a`, though; the median dip came from two
    clips with tiny scores whose errors cross zero. Reported as is in
    `cost_function_tuning.md` rather than re-tuning on test, which would leak the test set
    into the parameter choice.
18. **Large annotated videos.** The OpenCV `mp4v` writer produces ~1.4-1.5 GB per
    Lethbridge clip. They're in `outputs/` (not committed).
