# Lethbridge intersections: efficiency report

Two signalised intersections filmed straight down from a hovering DJI drone (1920×1080,
29.97 FPS), scored with the project pipeline: YOLO26-L detector
(`models/yolo/2026-12-05_10-52-11`, `best.pt`), camera motion compensation, OC-SORT
tracking, a hand-drawn road ROI, and the waiting-time cost function with the parameters
chosen on UAVDT (`a = 1.5`, `stop_speed` 0.15, `move_speed` 0.35 box sizes/s; see
`cost_function_tuning.md`).

**Lower score = more efficient.** Score = average over all vehicles of (total seconds
waiting)^1.5; a vehicle that never stops contributes 0.

## Ranking

| Rank | Intersection | Score | Vehicles | Waited | Mean wait of those who waited | p90 wait (all vehicles) | Longest wait | Vehicles per minute | Cost from cut-off waits | Clip |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **DJI_0233**, X-shaped four-way | **42.9** | 139 | 52 (37 %) | 19.8 s | 27.8 s | 59 s | 32.1 | 4 % | 259 s |
| 2 | **DJI_0232**, four-way of divided roads | **64.7** | 149 | 64 (43 %) | 24.5 s | 36.8 s | 71 s | 29.1 | 8 % | 307 s |

DJI_0233 moves traffic more efficiently: a smaller share of drivers stop (37 % vs 43 %),
those who stop wait about 5 s less on average, and it handles slightly more vehicles per
minute. The ranking is the same for every exponent tried:

| a | 1.25 | 1.5 | 2 | 2.5 | 3 |
|---|---:|---:|---:|---:|---:|
| DJI_0233 | 17.5 | 42.9 | 272 | 1,816 | 12,495 |
| DJI_0232 | 25.8 | 64.7 | 431 | 3,027 | 22,086 |

Both clips cover roughly two to three signal cycles, and only 4 to 8 % of the cost comes from
vehicles already waiting when the clip starts or still waiting when it ends. That makes these
far more reliable measurements than the 12 to 60 s UAVDT clips (where 57 to 100 % of the
cost was cut off).

## DJI_0233: X-shaped four-way junction

259 s; drone at ~86 m, climbing to ~103 m between ~48 s and ~68 s. The arms run
diagonally, so they are named by their position in the image.

| Approach | Vehicles | Waited | Score | Mean wait of those who waited | p90 | Longest | Share of total cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| upper-left arm | 23 | 12 (52 %) | 54.3 | 18.4 s | 27.5 s | 57 s | 21 % |
| upper-right arm | 41 | 19 (46 %) | 47.7 | 18.1 s | 28.3 s | 52 s | 33 % |
| lower-right arm | 38 | 8 (21 %) | **17.9** | 16.3 s | 9.3 s | 44 s | 11 % |
| lower-left arm | 33 | 11 (33 %) | **60.5** | **28.3 s** | 44.8 s | 59 s | 34 % |
| in the junction | 4 | 2 | 19.3 | 10.1 s | 13.0 s | 17 s | 1 % |

![DJI_0233 waiting per approach](figures/lethbridge_DJI_0233_timeline.png)

- **The lower-left arm is the weak spot.** Only a third of its vehicles stop, but those that
  do wait longest (28 s on average, 45 s at p90), so it carries a third of the total cost.
  Its queues of three to four cars (85-140 s, 195-245 s) hold for 40 to 60 s.
- **The lower-right arm is the most efficient.** Only 21 % of its vehicles stop.
- The upper-right arm has the heaviest traffic (41 vehicles) and the largest single queue
  (8 cars around 25-32 s), which clears within one green.
- Verified on the annotated video at 31, 135, 200 and 235 s: every long wait
  corresponds to a real queue at a red light.

## DJI_0232: four-way junction of divided roads

307 s; drone at ~89 m, drifting ~1.4 m sideways around 110 s and climbing to ~110 m
between ~203 s and ~220 s.

| Approach | Vehicles | Waited | Score | Mean wait of those who waited | p90 | Longest | Share of total cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| top arm | 46 | 27 (59 %) | **98.2** | 26.3 s | 42.3 s | 71 s | **47 %** |
| right arm | 24 | 8 (33 %) | 33.0 | 18.5 s | 24.5 s | 50 s | 8 % |
| bottom arm | 39 | 10 (26 %) | 41.0 | 24.8 s | 22.5 s | 69 s | 17 % |
| left arm | 36 | 18 (50 %) | 75.4 | 25.4 s | 40.9 s | 54 s | 28 % |
| in the junction | 4 | 1 | 3.6 | 5.9 s | 4.2 s | 6 s | 0 % |

![DJI_0232 waiting per approach](figures/lethbridge_DJI_0232_timeline.png)

- **The top arm is the bottleneck.** It is the busiest approach (46 vehicles), 59 % of its
  vehicles stop, and it carries nearly half the total cost. Its queue grew to **11 vehicles**
  around 50-90 s (the longest queue in either clip) before clearing at ~108 s.
- **The top and left arms alternate.** The top arm queues 50-108 s, the left arm 112-172 s,
  the top arm again 152-225 s, the left arm 210-262 s: roughly one full cycle every two
  minutes. The two approaches with the most traffic are served in turn, and both see waits
  of 50-70 s.
- The right and bottom arms rarely hold more than two or three cars.
- Verified on the annotated video at 100, 190, 212 (during the climb) and 228 s.

## What would improve efficiency (from the data, not from signal timing plans)

- **DJI_0232:** the top arm has the most traffic and the longest waits. A longer green for
  the top arm, or a shorter cycle so its queue never builds to 11 cars, would cut the
  most cost. It's the obvious first place to look at the signal timing.
- **DJI_0233:** the lower-left arm's long waits (45 s p90) with relatively few cars point
  to a green phase that's short or infrequent for that approach relative to its demand.

These are hypotheses for a traffic engineer to check against the actual signal timing;
the clips cover only 4-5 minutes on one afternoon.

## Reliability notes

- **One false detection was corrected.** The first run of DJI_0232 scored 85.9 because the
  detector mistook a traffic island with a signal pole at the frame edge for a car waiting
  175 s. The island was cut out of the ROI (score 64.7). See `challenges.md`, item 12.
- **Remaining small suspects:** three short waits (3.5-5.9 s) on boxes much smaller than a
  car. They may be false detections or small vehicles, each ≤ 0.2 % of the cost. They don't
  affect the result.
- **No ground truth exists for these clips.** Accuracy is inferred from UAVDT, where on
  daylight test intersections the predicted score was within about 4 to 15 % of the
  ground-truth score (see `uavdt_report.md`). These clips are daylight, clear and top-down,
  closer to the easier UAVDT conditions.
- **Arm names** are image positions. The DJI telemetry records GPS and altitude but not
  camera heading.

## Files

| | DJI_0233 | DJI_0232 |
|---|---|---|
| Report data | `outputs/intersections/lethbridge_DJI_0233/report.json` | `outputs/intersections/lethbridge_DJI_0232/report.json` |
| Per-vehicle waits | `.../vehicles.csv` | `.../vehicles.csv` |
| Per-approach table | `.../approaches.md`, `.../approaches.json` | same |
| Annotated video (red = waiting, with timer) | `.../annotated.mp4` | same |
| ROI and arm boundaries | `data/lethbridge_intersection/DJI_0233_roi.json` | `data/lethbridge_intersection/DJI_0232_roi.json` |

Reproduce:

```bash
python code/assess_intersection.py assess data/lethbridge_intersection/DJI_0232.MP4 \
    --weights models/yolo/2026-12-05_10-52-11 --roi data/lethbridge_intersection/DJI_0232_roi.json \
    --name "Lethbridge DJI_0232" --output outputs/intersections/lethbridge_DJI_0232
python code/approach_breakdown.py outputs/intersections/lethbridge_DJI_0232 \
    --roi data/lethbridge_intersection/DJI_0232_roi.json
```
