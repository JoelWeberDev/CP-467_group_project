# Intersection efficiency scoring: results (December 2026)

Vehicle tracking and waiting-time scoring run on the UAVDT intersections and on two
Lethbridge drone clips, using the YOLO26-L detector trained by `code/train_colab.ipynb`
(`models/yolo/2026-12-05_10-52-11`, `best.pt`).

**Score** = average over all vehicles of (seconds spent waiting)^a, with **a = 1.5**.
**Lower is more efficient.**

| Report | What's in it |
|---|---|
| [lethbridge_report.md](lethbridge_report.md) | Efficiency of the two Lethbridge intersections, per approach, with signal-phase timelines |
| [uavdt_report.md](uavdt_report.md) | Accuracy of the tool against UAVDT ground truth, and efficiency ranking of the 7 test intersections |
| [cost_function_tuning.md](cost_function_tuning.md) | How the cost-function parameters were chosen on the validation split |
| [challenges.md](challenges.md) | Problems hit along the way and how each was handled |

## Headline results

**Lethbridge (4-5 minute clips, several light cycles):**

| Rank | Intersection | Score | Vehicles stopped | Avg wait of those stopped | Worst approach |
|---:|---|---:|---:|---:|---|
| 1 | DJI_0233 (X-shaped junction) | 42.9 | 37 % | 19.8 s | lower-left arm (avg 28 s) |
| 2 | DJI_0232 (divided-road junction) | 64.7 | 43 % | 24.5 s | top arm (47 % of all cost, queue up to 11 cars) |

The ranking holds for every exponent from 1.25 to 3.

**Accuracy (UAVDT test, against ground-truth tracks):** rank correlation 0.964, pooled
score error 10.9 %, 4-15 % on six of seven intersections. Tracking MOTA 0.75, IDF1 0.84.

**Cost function:** speed thresholds kept (0.15 / 0.35 box sizes/s, supported by the data);
exponent lowered from 2 to 1.5.

**Main caveat:** UAVDT clips (10-35 s) are shorter than a light cycle, so their scores are
snapshots. The longer Lethbridge clips are the meaningful efficiency measurements.

## Code added

- `code/tune_scoring.py`: parameter study on the validation split (speed distribution,
  detector jitter, grid search, exponent study).
- `code/approach_breakdown.py`: splits an assessed clip's waiting time by approach and plots
  waiting vehicles per approach over time.
- `code/intersection_score.py`: default exponent 2.0 → 1.5.
- Road ROIs and approach boundaries for the Lethbridge clips: `data/lethbridge_intersection/DJI_023{2,3}_roi.json`
  (the scripts read them there, but `data/` is git-ignored); copies to commit are in [rois/](rois/).
