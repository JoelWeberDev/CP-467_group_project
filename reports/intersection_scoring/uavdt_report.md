# UAVDT intersections: accuracy and efficiency report

The seven UAVDT **test** sequences that show a signalised intersection or a queue at a
stop line (`INTERSECTION_SEQUENCES` in `code/evaluate_accuracy.py`), scored with the
parameters chosen on the validation sequences (`a = 1.5`, `stop_speed` 0.15,
`move_speed` 0.35; see `cost_function_tuning.md`). The test sequences were not used for
any tuning.

Detector: YOLO26-L (`models/yolo/2026-12-05_10-52-11`, `best.pt`), OC-SORT, camera
motion compensation. No ROI (UAVDT frames are mostly road; the ground-truth comparison
uses the whole frame too).

## 1. Can the tool be trusted? Predicted vs ground-truth tracks

The same scoring was run on the tool's own tracks and on UAVDT's ground-truth tracks.

| Sequence | Conditions | MOTA | IDF1 | ID switches | Score (GT) | Score (tool) | Error |
|---|---|---:|---:|---:|---:|---:|---:|
| M0403 | day, wet road, busy | 0.877 | 0.936 | 7 | 20.6 | 19.4 | −5.6 % |
| M1303 | day, oblique | 0.908 | 0.951 | 2 | 4.3 | 4.2 | −4.2 % |
| M1401 | day, low oblique | 0.539 | 0.706 | 16 | 1.0 | 0.9 | −11.2 % |
| M0801 | day, top-down | 0.906 | 0.955 | 0 | 12.0 | 10.3 | −14.8 % |
| M1009 | night, haze | 0.391 | 0.531 | 17 | 2.6 | 2.3 | −10.4 % |
| M0203 | night | 0.754 | 0.866 | 7 | 3.1 | 1.8 | −42.2 % |
| M0205 | night | 0.892 | 0.931 | 1 | 5.3 | 5.8 | +10.4 % |
| **All** | | **0.751** (box weighted) | **0.840** | | | | pooled **10.9 %** |

- **The ranking is reliable.** The tool orders the seven intersections almost exactly as the
  ground truth does: Spearman rank correlation **0.964**.
- **Score error is about 4-15 %** on six of seven sequences. The exception is M0203
  (night, −42 %), where the tool misses some of the few short waits; with a ground-truth
  score of only 3.1, small misses are large in relative terms.
- **The tool tends to slightly underestimate** (6 of 7 negative). Missed detections and
  ID switches cut waits short more often than they lengthen them.
- **Tracking is weakest at night and in haze** (M1009: recall 0.40), but those clips also
  have little waiting, so the score error stays moderate.

## 2. Efficiency ranking (lower = more efficient)

| Rank | Intersection | Score | Vehicles | Waited | Mean wait of those who waited | Longest | Clip length | Cost from cut-off waits |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | M1401 | 0.9 | 61 | 9 | 3.1 s | 5.7 s | 35 s | 6 % |
| 2 | M0203 | 1.8 | 34 | 5 | 4.8 s | 8.4 s | 34 s | 0 % |
| 3 | M1009 | 2.3 | 27 | 3 | 6.8 s | 12.3 s | 20 s | 100 % |
| 4 | M1303 | 4.2 | 53 | 4 | 14.5 s | 14.8 s | 15 s | 100 % |
| 5 | M0205 | 5.8 | 21 | 6 | 5.9 s | 20.7 s | 22 s | 79 % |
| 6 | M0801 | 10.3 | 23 | 11 | 7.6 s | 9.9 s | 10 s | 93 % |
| 7 | **M0403** | **19.4** | 97 | 41 | 12.2 s | 17.1 s | 17 s | 96 % |

![UAVDT ranking](figures/uavdt_ranking.png)

**M0403** is the least efficient in its clip: 41 of 97 vehicles are stopped, and the
east-west queues on both sides wait through the entire 17 s clip while north-south traffic
has green:

![M0403 annotated](figures/uavdt_M0403_annotated.jpg)

(Red = waiting, with the time waited so far; green = moving.)

**M1401** and **M0203** are the most efficient: about 15 % of vehicles stop, and waits are
short (3-5 s on average), with almost nothing cut off by the clip.

## 3. How to read these scores

- **Snapshots, not efficiency over a full cycle.** The clips last 10 to 35 s, shorter than one
  red phase. In five of the seven, 79-100 % of the cost comes from vehicles already waiting at
  the first frame or still waiting at the last, so their true wait is unknown and
  underestimated. A sequence ranks badly if it happens to be filmed during a red phase with a
  long queue. The ranking is sound *for the moment filmed*, not as a verdict on the
  intersection.
- **Not comparable to the Lethbridge scores.** No wait can exceed the clip length, so a
  15 s clip cannot score like a 5 minute one. Only compare scores from clips of similar length
  (ideally several full light cycles).
- **Accuracy holds for the full pipeline.** The 0.964 rank correlation and ~11 % pooled score
  error include detection, tracking, camera motion compensation and stitching.

## Files

- Per intersection: `outputs/intersections/uavdt_<seq>/` (`report.json`, `vehicles.csv`,
  `waits.png`, `annotated.mp4`)
- Ranking: `outputs/intersections/ranking_uavdt/ranking.md`, `ranking.png`
- Accuracy: `outputs/accuracy/test_default/summary.md`, `results.json`

Reproduce:

```bash
python code/evaluate_accuracy.py --weights models/yolo/2026-12-05_10-52-11 --output outputs/accuracy/test
python code/assess_intersection.py assess data/uavdt/test/img --sequence M0403 \
    --weights models/yolo/2026-12-05_10-52-11 --name "UAVDT M0403" --output outputs/intersections/uavdt_M0403
python code/assess_intersection.py compare outputs/intersections/uavdt_* --output outputs/intersections/ranking_uavdt
```
