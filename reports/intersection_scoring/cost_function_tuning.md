# Choosing the cost-function parameters

How the intersection score's parameters (`ScoringConfig` in `code/intersection_score.py`)
were chosen, and how much each one matters. Only the five UAVDT validation sequences
were used (M0101, M0204, M0501, M0702, M0901: the train-split sequences that
`dataset_prep.py` holds out with seed 467), so the test sequences remain untouched for
the accuracy evaluation.

Detector: YOLO26-L trained by `train_colab.ipynb` (run `models/yolo/2026-12-05_10-52-11`,
`best.pt` = epoch 14), OC-SORT tracking, camera motion compensation.
Script: `code/tune_scoring.py` (steps `speeds`, `grid`, `exponent`); raw numbers in
`outputs/tuning/*.json`.

## Recap: the score

A vehicle is *waiting* while its speed, in its own box sizes per second (so altitude does
not matter), drops below `stop_speed`; it moves again above `move_speed`. Its total
waiting time `t_i` costs `C(t) = t^a`, and the intersection score is the average cost per
vehicle, `Score = (1/N) Σ t_i^a`. Lower is better.

## Result

| Parameter | Value | Changed? | Evidence |
|---|---:|---|---|
| `stop_speed` | 0.15 box sizes/s | kept | Above the detector's jitter on stationary vehicles (p99 = 0.13), below the stopped/moving valley (0.21) |
| `move_speed` | 0.35 box sizes/s | kept | Just past the valley; hysteresis band covers the jitter |
| `min_stop_seconds` | 1.0 s | kept | No measurable effect in the grid (0.5 / 1 / 2 s) |
| `window_seconds` | 1.0 s | kept | Small effect, within noise |
| **`exponent` (a)** | **1.5** | **was 2.0** | Same ranking as a = 2 with lower error and less dependence on cut-off waits |

In real units (car ≈ 4.5 × 1.8 m, so one box size ≈ 2.8 m), `stop_speed` is about
0.4 m/s (1.5 km/h) and `move_speed` about 1 m/s (3.5 km/h).

## 1. Speed thresholds from the data

![Speed distribution](figures/speed_distribution.png)

Every frame of every ground-truth track on the validation sequences (74,924 track-frames),
after camera motion compensation:

- **Two clear modes.** Stopped vehicles peak at 0.10 box sizes/s (annotation jitter plus
  residual camera motion, not real movement), moving vehicles at 1.37. The valley
  between them is at **0.21**.
- **Detector jitter.** Predicted boxes on vehicles the ground truth shows as standing still
  (GT speed < 0.03, 3,204 frames) appear to move at a median 0.03, p95 0.08 and **p99 0.13**
  box sizes/s. A `stop_speed` below ~0.13 would make stationary cars flicker between
  waiting and moving.

So `stop_speed` must lie between 0.13 and 0.21. The existing 0.15 does; `move_speed = 0.35`
gives a hysteresis band that bridges the valley.

## 2. Grid search: thresholds barely matter

153 combinations of `stop_speed` (0.08 to 0.25), `move_speed` (0.25 / 0.35 / 0.5),
`min_stop_seconds` (0.5 / 1 / 2) and `window_seconds` (0.5 / 1 / 2) were scored on the
ground-truth tracks and on the predicted tracks, ranked by how closely the predicted score
matched the ground-truth score (pooled relative error of score plus mean wait).

- The objective only ranges from 0.57 to 0.71 across all 153 combinations; the median
  effect of any single parameter is at most about 0.05.
- **Every combination underestimates by about 35 %**, almost entirely from M0901 (night,
  63 s, long waits), where tracking fragments: 22 ground-truth vehicles become 74 predicted
  IDs with 43 ID switches, so long waits are split into short ones (mean wait 10.0 s → 6.2 s).
  This is a tracking limit, not a threshold choice.
- Without M0901, the defaults are within 16 % of the ground-truth score and the best
  combination within 12 %.
- The top-ranked combinations (`stop_speed` 0.10 to 0.12, 0.5 s window) win partly for
  the wrong reason: lower thresholds also shrink the *ground-truth* waits (M0501 GT score
  2.1 → 0.1), and two small numbers agree easily. They also sit inside the detector-jitter
  band. They were not adopted.

Conclusion: with no combination clearly better, the physically grounded defaults stay.

## 3. The exponent a

The exponent is a policy choice (how much worse is one long wait than several short
ones?), but the data constrains it. Validation sequences, defaults otherwise:

| a | Rank agreement with a = 1 (Kendall τ) | Error, predicted vs GT score (pooled) | Median abs. error | Cost from cut-off waits | Cost from top 10 % of vehicles |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 1.00 | 23 % | 26 % | 67 % | 72 % |
| 1.25 | 1.00 | 30 % | 30 % | 71 % | 78 % |
| **1.5** | **1.00** | **36 %** | **34 %** | **75 %** | **82 %** |
| 2.0 | 1.00 | 45 % | 43 % | 82 % | 89 % |
| 2.5 | 1.00 | 52 % | 51 % | 88 % | 93 % |
| 3.0 | 1.00 | 57 % | 57 % | 91 % | 95 % |

- The ranking of the sequences does not change with a, so the choice does not decide
  which intersection is "worse" here.
- Measurement error grows with a: a relative error ε in the measured wait becomes about
  a·ε in its cost. At a = 2 the score error is nearly twice that at a = 1.
- With a larger a, more of the score rests on the few longest waits, and those are the
  ones most often cut off by the clip, so their true length is unknown.
- The project needs a > 1, so that one vehicle waiting 60 s costs more than two waiting
  30 s. At a = 1.5 it costs 1.41× as much (60^1.5 = 465 vs 2 × 30^1.5 = 329); at a = 2,
  2× as much.

**a = 1.5** keeps the long-wait penalty at roughly three quarters of the error and
cut-off sensitivity of a = 2. Every report also lists the score for a = 1.25, 1.5, 2,
2.5 and 3 (`exponent_sweep` in `report.json`), so the choice can be revisited without
re-running anything.

## Check on the test sequences (after the choice was made)

With the parameters fixed, the seven test intersections were scored (`uavdt_report.md`):
pooled score error 10.9 %, Spearman rank correlation 0.964 between tool and ground truth.
The exponent sweep on test, for completeness (not used to choose):

| a | Pooled error | Mean abs. error | Median abs. error |
|---:|---:|---:|---:|
| 1.25 | 10.5 % | 13.8 % | 13.3 % |
| 1.5 | 10.9 % | 14.1 % | 10.4 % |
| 2.0 | 11.8 % | 14.5 % | 6.3 % |
| 2.5 | 12.5 % | 16.3 % | 6.8 % |
| 3.0 | 13.1 % | 19.7 % | 9.2 % |

The pooled and mean errors rise with a, as on validation, but much more gently: 1.5 vs 2
is 10.9 % vs 11.8 % on test, against 36 % vs 45 % on validation, where the night clip M0901
dominated. The *median* error is lowest at a = 2. That comes from two clips with tiny scores
(M1401 1.0, M1009 2.6) whose errors cross zero near a = 2 (−15 % → +18 %); with seven
clips the median picks that up. On the test data the accuracy argument for 1.5 over 2 is
therefore weak. The choice rests mainly on the smaller share of cost from cut-off waits and
on the error amplification seen on validation. Either value gives the same rankings here.

## Caveats

- Five validation sequences, 12 to 64 s each, are a small sample. UAVDT clips are shorter
  than a light cycle, so most waits are cut off (see `challenges.md`). The Lethbridge clips
  (4 to 5 minutes, several cycles) are better suited to actually measuring efficiency.
- "Agreement with ground truth" checks that the tool measures what the score defines. It
  cannot tell whether the score's definition of waiting matches what a traffic engineer would
  count; UAVDT has no such labels.
