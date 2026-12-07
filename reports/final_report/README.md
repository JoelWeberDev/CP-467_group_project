# Scoring Traffic Light Efficiency from Drone Footage

CP-467 group project, final report (December 2026)

![Demo: both Lethbridge intersections in sync, with the running cost underneath](figures/demo_frame.jpg)

*Frame from the demo video (`outputs/demo/lethbridge_side_by_side.mp4`) at 2:30. Red boxes are vehicles currently counted as waiting, green boxes are moving vehicles. The cyan outline is the road region that is scored.*

## Abstract

Ever since traffic lights were invented, waiting at a red light has irritated drivers and wasted capacity in city infrastructure. Traffic lights are essential to modern traffic routing, but they could be much more efficient. Anyone driving a car or riding a bus knows the feeling of waste when stopped at a red light while the direction with the green has no cars in sight. Whether a light runs on a simple timer or on presence sensors, this wasted waiting is real. Demand also varies by time of day and day of the week. A well-controlled light can reduce this inefficiency, but a city cannot optimise its light timing without data and a practical framework for scoring lights.

This project introduces a method for scoring the efficiency of an intersection from drone footage of the junction. To detect vehicles we compare the YOLO26-L and RF-DETR (Base) models, and we choose the detector with the best validation F1 score. With this detector and OC-SORT object tracking, we analyse intersection footage the models have never seen and determine whether each vehicle is stopped or passing through. Each intersection is then scored by summing a non-linear cost of every vehicle's waiting time and dividing by the number of vehicles in the scene.

We then score two real intersections from our own drone footage in Lethbridge, Alberta, and compare which one is more efficient over the roughly five minutes recorded. On the UAVDT test intersections the tool's scores closely track scores computed from ground-truth tracks. In Lethbridge, intersection B (DJI_0232) costs about 1.7× as much per vehicle as intersection A (DJI_0233), and both detectors agree on that ranking. More conclusive results on the true efficiency of each intersection would need longer recordings taken at different times of the day and week.

## 1. Introduction

A signalised intersection trades waiting time on one approach for movement on another. When the split is wrong, for example a long red against a queue while the cross street is empty, drivers pay for it in waiting time, fuel and frustration. Traffic engineers measure this with **delay per vehicle**. The Highway Capacity Manual grades signalised intersections from A to F by average control delay. Collecting that data usually means loop detectors, manual counts or dedicated cameras at each intersection.

A drone hovering over a junction sees every approach at once. If vehicles can be detected and tracked reliably from above, each vehicle's waiting time can be measured directly, and an intersection can be scored from a few minutes of footage without any roadside equipment.

This project builds and evaluates such a pipeline:

1. **Detect** vehicles in every frame. We train and compare two modern detectors, YOLO26-L and RF-DETR, and select one by F1 score.
2. **Track** each vehicle through the clip with OC-SORT, compensating for drone drift and climbs.
3. **Measure waiting**: decide frame by frame whether each tracked vehicle is stopped, using a speed measure that does not depend on altitude.
4. **Score** the intersection with a non-linear cost of each vehicle's waiting time, averaged over all vehicles, so busier intersections are not penalised just for having more cars.

We check the measurements against ground truth on the UAVDT benchmark, then use the pipeline to rank two intersections we filmed in Lethbridge, Alberta.

## 2. Techniques & Methods

### 2.1 Pipeline

```mermaid
flowchart LR
    V[Drone video] --> D["Detector<br/>(RF-DETR, selected by F1)"]
    V --> M["Camera motion<br/>compensation"]
    D --> T["OC-SORT<br/>tracking"]
    T --> S["Stabilised tracks<br/>(frame-0 coordinates)"]
    M --> S
    S --> R["Road ROI filter<br/>+ track stitching"]
    R --> W["Waiting detection<br/>(speed hysteresis)"]
    W --> C["Cost C(t) = t^1.5<br/>Score = mean over vehicles"]
    C --> O["Report: score, per-approach<br/>breakdown, timeline, video"]
```

| Stage | Code |
|---|---|
| Dataset preparation (UAVDT → YOLO and COCO formats) | `code/dataset_prep.py` |
| Detector training | `code/train_colab.ipynb`, `code/train_yolo.py`, `code/train_rf-detr.py` |
| Detection, motion compensation, tracking | `code/pipeline.py`, `code/tracking.py`, `code/inference.py` |
| Waiting detection and scoring | `code/intersection_score.py` |
| Assessing a clip | `code/assess_intersection.py` |
| Accuracy against UAVDT ground truth | `code/evaluate_accuracy.py` |
| Parameter tuning | `code/tune_scoring.py` |
| Per-approach breakdown | `code/approach_breakdown.py` |
| Detector comparison, report figures, demo video | `code/compare_models.py`, `code/final_report_figures.py`, `code/demo_video.py` |

### 2.2 Vehicle detection

Both detectors start from COCO-pretrained weights and are fine-tuned on UAVDT, with car, truck and bus merged into a single `vehicle` class. Whether a vehicle is a car or a bus does not matter for waiting time, and merging avoids class confusion lowering the scores.

| | YOLO26-L | RF-DETR Base |
|---|---|---|
| Architecture | One-stage CNN detector (Ultralytics) | Detection transformer with DINOv2 backbone |
| Epochs | 50 | 20 |
| Batch | 8 (16 did not fit in 8 GB) | 4 × 4 gradient accumulation |
| Optimiser | MuSGD, lr 0.01, 3 warm-up epochs | AdamW, lr 1e-4, EMA weights |
| Input size | 640 px | RF-DETR default |
| Hardware | RTX 3060 Ti, 8 GB | RTX 3060 Ti, 8 GB |

### 2.3 Detector selection by F1

The detector is chosen by **validation F1 score** at IoU 0.5, the harmonic mean of precision and recall. We picked F1 over the libraries' default, mAP@0.5:0.95, for these reasons:

- **Both kinds of error hurt the waiting measurement.**
  - A *missed* detection (low recall) breaks a track. One long wait then becomes two short ones, and because the cost is non-linear, that underestimates the score.
  - A *false* detection (low precision) can create a "vehicle" that never moves, such as a snowbank or a traffic island. That vehicle looks like a car that waited the whole clip.
  - F1 penalises both equally.
- **Box tightness matters little.** mAP@0.5:0.95 rewards boxes that overlap ground truth at up to 95% IoU. Waiting is measured from box centres moving by about 0.15 box sizes per second, so a box a few pixels too large changes nothing.
- **F1 is measured at a real operating point.** The tracker uses one fixed confidence threshold. F1 reports precision and recall at an operating point, while mAP averages over all thresholds, most of which are never used.

Each model's **best epoch by validation F1** is compared:

| Model | Best epoch | Precision | Recall | **F1** | mAP@0.5 | mAP@0.5:0.95 | Images/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26-L | 1 of 50 | 0.937 | 0.919 | 0.928 | 0.949 | 0.559 | **49.2** |
| RF-DETR Base | 5 of 20 | **0.953** | **0.939** | **0.946** | **0.966** | **0.578** | 38.2 |

![Best-epoch metrics](figures/best_epoch_metrics.png)

**RF-DETR is selected.** Its F1 is 0.018 higher, and it leads on every accuracy metric. It is about 22% slower (38 vs 49 images per second, one image at a time on an RTX 3060 Ti). That does not matter here, because scoring runs offline on recorded footage. A five-minute clip is detected in about six minutes.

**Which checkpoint is used.** RF-DETR saves its "best" checkpoint by mAP@0.5:0.95, which picked **epoch 8** (F1 0.938, mAP@0.5:0.95 0.581) rather than the best-F1 epoch 5 (F1 0.946). We used the saved checkpoint as is. Its F1 is still above YOLO's best (0.928) and well above the YOLO checkpoint used in our earlier experiments (Ultralytics `best.pt`, epoch 14, F1 0.907). The selection holds either way. Future runs should save the best-F1 epoch directly.

**Why the best epochs are so early.** Both models peak within the first few epochs and then decline on validation while training loss keeps falling, which is overfitting.
- Both start from detectors that already recognise cars.
- At one frame in every frame, the 17,682 training images come from only 22 videos, so one epoch shows each scene hundreds of times.
- Half the validation images come from one night-time sequence unlike the daytime training scenes.

Details are in [`reports/model_comparison/README.md`](../model_comparison/README.md).

![Validation curves](figures/validation_curves.png)

### 2.4 Tracking and camera motion compensation

- **Tracker.** Detections with confidence ≥ 0.3 are tracked with **OC-SORT**. It uses observation-centric re-updates to recover tracks after short occlusions, and keeps lost tracks alive for up to 60 frames.
- **Camera motion.** A hovering drone still drifts, rotates and sometimes climbs. A parked car would appear to move with the camera, so camera motion is removed before speeds are measured.
  - Corner features are found away from detected vehicles, followed between frames with Lucas–Kanade optical flow, and fitted with a RANSAC similarity transform (translation, rotation, scale).
  - The per-frame transforms are chained, so every track is expressed in the coordinates of the first frame.
- **Stitching.** A track that ends and a new one that starts within 4 s, less than 0.6 box sizes from where the old track was heading, are joined into one vehicle. Tracks most often break while a vehicle is stopped in a queue.

### 2.5 Waiting detection

- **Speed.** Each vehicle's speed is the displacement of its box centre over a 1 s window, divided by its own median box size. Speed is therefore in **box sizes per second**, and the same thresholds work at any altitude.
- **Hysteresis.** A vehicle starts *waiting* when its speed drops below **0.15 box sizes/s** (about 0.4 m/s for a car). It counts as moving again only above **0.35 box sizes/s** (about 1 m/s). The gap stops detector jitter from flipping a stopped car between states.
- **Filters:**
  - stops shorter than 1 s are ignored;
  - tracks visible for less than 2 s are dropped;
  - a vehicle stationary for its whole visible life *and* visible for more than 120 s is treated as parked and excluded.
- **Road region.** Each clip has a hand-drawn polygon around the roadway, in frame-0 coordinates. Detections outside it are discarded. This removed false positives that would otherwise have dominated the score (Section 5).

### 2.6 Cost function and score

Vehicle *i* waits a total of *tᵢ* seconds. Its cost and the intersection score are:

$$C(t) = t^{a}, \qquad \text{Score} = \frac{1}{N}\sum_{i=1}^{N} t_i^{a}, \qquad a = 1.5$$

- **N** counts every scored vehicle, including those that never stopped. Dividing by N keeps busier intersections from scoring worse just for having more traffic. **Lower is better.**
- **a > 1** makes long waits count more than proportionally. One vehicle waiting 60 s costs 1.41× as much as two vehicles waiting 30 s each. That reflects the irritation of a long red against an empty cross street.
- **a = 1.5** was chosen on the validation split (Section 4.2). Every report also lists the score for a = 1.25, 1.5, 2, 2.5 and 3.
- **Equivalent wait.** Score^(1/a) gives the score back in seconds. Both reported here (12.0 s and 17.1 s) are below the average wait among vehicles that stopped, because vehicles that never stopped count as zero.

## 3. Datasets & Evaluation

### 3.1 UAVDT

The UAV Detection and Tracking benchmark (UAVDT) contains drone video of urban roads at 1024 × 540, captured at about 30 fps, with every vehicle annotated with a box and a track ID.

| Split | Sequences | Images | Used for |
|---|---:|---:|---|
| Train | 22 | 17,682 | Detector training |
| Validation (held out from train, seed 467) | 5: M0101, M0204, M0501, M0702, M0901 | 3,792 | Detector selection, epoch choice, cost-function tuning |
| Test | 16 | 13,703 | Final evaluation only |
| Test intersections | 7: M0403, M1303, M1401, M0801, M1009, M0203, M0205 | 4,564 | Tracking and score accuracy against ground truth |

The seven test intersections are the test sequences that show a signalised junction. No test sequence was used to choose any setting.

### 3.2 Lethbridge drone footage

We filmed two signalised intersections in Lethbridge, Alberta, with a DJI drone. Both clips are 1920 × 1080 at 29.97 fps, taken in winter with snow on the verges.

| Clip | Name in this report | Layout | Duration | Frames |
|---|---|---|---:|---:|
| DJI_0233 | Intersection A | X-shaped junction, four angled arms | 4 min 19 s | 7,776 |
| DJI_0232 | Intersection B | Divided roads with channelised turns | 5 min 7 s | 9,200 |

There is no ground truth for these clips. They are only scored, and checked by eye against the annotated videos. Their drone GPS telemetry is not published. Approaches are named by position in the image (top, upper-left, …), because the camera heading is not recorded.

### 3.3 Metrics

| Level | Metric | Meaning |
|---|---|---|
| Detection | Precision, recall, **F1**, mAP@0.5, mAP@0.5:0.95 | Box-level accuracy at IoU 0.5 (mAP@0.5:0.95 averages IoU 0.5–0.95) |
| Tracking | **MOTA**, **IDF1**, ID switches | MOTA combines misses, false positives and identity switches. IDF1 measures how long each vehicle keeps its correct ID |
| Scoring | **Score error** | (predicted score − ground-truth score) / ground-truth score, per intersection. The ground-truth score uses the annotated tracks with the same scoring code |
| Scoring | Pooled error | Σ\|pred − GT\| / Σ GT over all intersections |
| Ranking | **Spearman ρ** | Whether the tool orders intersections the same way as ground truth |
| Uncertainty | 95% bootstrap interval | Lethbridge only: whole 60 s blocks of footage (about one signal cycle) are resampled, because vehicles in the same queue are not independent |

## 4. Results

### 4.1 Detection

See Section 2.3. RF-DETR has the higher validation F1 (0.946 vs 0.928) and leads on every accuracy metric. YOLO26-L is about 29% faster.

### 4.2 Cost-function parameters (validation split)

![Speed distribution on validation ground-truth tracks](figures/speed_distribution.png)

- **Speed thresholds come from the data.**
  - Over 74,924 ground-truth track-frames, speeds split into two clear groups: stopped vehicles peak at 0.10 box sizes/s and moving vehicles at 1.37, with the valley at 0.21.
  - The detector's jitter on vehicles that are truly standing still reaches 0.13 at the 99th percentile.
  - The stop threshold must therefore lie between 0.13 and 0.21. The chosen 0.15, with 0.35 to start moving again, sits in that range.
- **The other thresholds barely matter.** A grid of 153 combinations (stop speed, move speed, minimum stop, speed window) changed the error objective only between 0.57 and 0.71, so the physically grounded values were kept.
- **Exponent.** Rankings were identical for every a from 1 to 3 (Kendall τ = 1), but score error and the influence of waits cut off by the clip edges rise with a:

| a | Pooled score error (validation) | Cost from cut-off waits |
|---:|---:|---:|
| 1.0 | 23% | 67% |
| 1.25 | 30% | 71% |
| **1.5** | **36%** | **75%** |
| 2.0 | 45% | 82% |
| 3.0 | 57% | 91% |

**a = 1.5** keeps a clear penalty on long waits with lower error than the original a = 2. Most validation error comes from one night clip (M0901), where 22 vehicles became 74 track IDs. Without it, the error at the default settings is 16%. Full study: [`reports/intersection_scoring/cost_function_tuning.md`](../intersection_scoring/cost_function_tuning.md).

### 4.3 Tracking and score accuracy on UAVDT test intersections

The selected detector (RF-DETR) and the runner-up (YOLO26-L) were both run through the same tracking and scoring on the seven test intersections, with the parameters fixed above.

| Metric (7 test intersections) | YOLO26-L | **RF-DETR (selected)** |
|---|---:|---:|
| MOTA (box-weighted) | 0.751 | **0.845** |
| IDF1 (box-weighted) | 0.840 | **0.897** |
| ID switches (total) | **50** | 127 |
| Median \|score error\| | 10.4% | **8.5%** |
| Pooled score error | **10.9%** | 15.6% |
| Intersections within ±15% of GT score | **6 of 7** | 5 of 7 |
| Spearman ρ, predicted vs GT ranking | **0.964** | 0.857 |

Per intersection (RF-DETR):

| Sequence | GT IDs | Pred IDs | MOTA | IDF1 | Waiting vehicles (GT / pred) | Score GT | Score pred | Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0403 | 99 | 119 | 0.906 | 0.916 | 40 / 44 | 20.6 | 19.4 | −5.6% |
| M1303 | 60 | 63 | 0.941 | 0.965 | 4 / 4 | 4.3 | 4.1 | −4.5% |
| M1401 | 59 | 100 | 0.618 | 0.770 | 9 / 17 | 0.9 | 2.9 | +219% |
| M0801 | 24 | 29 | 0.951 | 0.976 | 10 / 10 | 12.0 | 10.9 | −9.5% |
| M1009 | 31 | 41 | 0.857 | 0.918 | 4 / 5 | 2.7 | 5.2 | +95% |
| M0203 | 56 | 86 | 0.781 | 0.878 | 3 / 3 | 1.0 | 1.0 | −8.5% |
| M0205 | 27 | 35 | 0.907 | 0.943 | 6 / 6 | 5.4 | 5.1 | −4.1% |

![Measured vs ground-truth score](figures/uavdt_score_agreement.png)

**What this shows:**
- **The higher detection F1 carries through to tracking.** RF-DETR raises MOTA from 0.75 to 0.85 and IDF1 from 0.84 to 0.90. The biggest gain is on M1009, where MOTA rises from 0.39 to 0.86 because RF-DETR finds the small vehicles YOLO missed (recall 0.40 → 0.94).
- **Score accuracy is mixed.**
  - On the five intersections with real queues, RF-DETR's score is within 10% of ground truth.
  - It overestimates the two quietest clips, M1401 (ground-truth score 0.9) and M1009 (2.7). It counts a few slow-moving vehicles as stopped; on M1401, 9 vehicles waited in ground truth and 17 by RF-DETR. On such small scores, a few seconds of extra waiting is a large relative error. In absolute terms the errors are +2.0 and +2.5. YOLO's largest absolute error on any clip is −1.7 (M0801).
  - This also costs some rank agreement (Spearman 0.86 vs 0.96), because those two clips move up the ranking.
- **For the Lethbridge clips, which have real queues, both detectors give the same verdict** (Section 4.4). We keep RF-DETR as selected. Before deploying it on low-traffic intersections, its stop threshold should be recalibrated against its own jitter (Section 6).

**Caveats:**
- **The clips are short.** UAVDT clips last 10–35 s, less than one signal cycle, so 79–100% of the cost on most of them comes from waits cut off by the clip edges. These scores test measurement accuracy, not efficiency. Their efficiency ranking is in [`reports/intersection_scoring/uavdt_report.md`](../intersection_scoring/uavdt_report.md).
- **The ground-truth score depends slightly on the detector run.** The annotated tracks are stabilised with the camera motion estimated in that run, with feature points masked around the detector's boxes. M0203's ground-truth score is 3.1 in the YOLO run and 1.0 in the RF-DETR run, so per-clip errors for the two detectors are not measured against exactly the same reference.

### 4.4 Lethbridge: which intersection is more efficient?

Scored with the selected RF-DETR detector:

| Metric | Intersection A (DJI_0233) | Intersection B (DJI_0232) |
|---|---:|---:|
| **Score (a = 1.5, lower = better)** | **41.5** | **70.6** |
| 95% bootstrap interval | 29 – 57 | 45 – 90 |
| Equivalent wait, Score^(1/1.5) | 12.0 s | 17.1 s |
| Vehicles scored | 141 | 165 |
| Throughput | 32.6 vehicles/min | 32.3 vehicles/min |
| Vehicles that stopped | 77 (55%) | 86 (52%) |
| Mean wait, all vehicles | 8.2 s | 11.6 s |
| Mean wait of vehicles that stopped | 15.0 s | 22.3 s |
| 90th-percentile wait | 26.6 s | 38.6 s |
| Longest wait | 56.3 s | 75.3 s |
| Share of cost from waits cut off by the clip | 5.1% | 5.8% |

**Intersection A is the more efficient of the two.** Intersection B costs **1.70×** as much per vehicle while carrying the same traffic (about 32 vehicles per minute each), so the difference is not explained by volume. B's vehicles stop about as often as A's, but they wait about 50% longer when they do.

![Running cost and score over each clip](figures/lethbridge_running_score.png)

The running score shows how the verdict develops. For the first ~70 s the two are indistinguishable, and A is briefly worse. Then a long queue on B's top approach, around 80–110 s, pushes B ahead, and it stays ahead for the rest of the clip. A single minute of footage could have ranked them the wrong way round.

![Score uncertainty](figures/lethbridge_score_uncertainty.png)

**How certain is the ranking?** Resampling whole minutes of footage, B scores worse than A in **97.6%** of resamples. The 95% interval for the difference (B − A) is **+0.5 to +52.6**, which only just excludes zero. With five minutes of footage, A is more efficient at the 95% level, but only narrowly.

![Wait distribution](figures/lethbridge_wait_distribution.png)

B's curve lies above A's at almost every waiting time: a larger share of B's vehicles wait longer than any given time.

#### Where the waiting happens

![Per-approach scores](figures/lethbridge_approach_scores.png)

| Intersection | Worst approach | Best approach |
|---|---|---|
| A (DJI_0233) | upper-right (53.5, 34% of cost) and lower-left (50.0, 32%) | lower-right (21.1, 12%) |
| B (DJI_0232) | **top (97.6, 40% of cost; 62% of its vehicles stop, queues of up to about 11 cars)** | right (38.4, 6%) |

![Intersection B: vehicles waiting per approach over time](figures/lethbridge_DJI_0232_timeline.png)

B's timeline shows its top and left approaches alternating roughly every two minutes, with the top approach building the longest queues. That approach is where B's inefficiency comes from, and it is the first place to look at signal timing. In A the cost is spread more evenly; A's timeline is in [`figures/lethbridge_DJI_0233_timeline.png`](figures/lethbridge_DJI_0233_timeline.png).

#### Robustness of the verdict

![Exponent sensitivity](figures/lethbridge_exponent_sensitivity.png)

| Check | Intersection A | Intersection B | B ÷ A |
|---|---:|---:|---:|
| RF-DETR, a = 1.5 (selected) | 41.5 | 70.6 | 1.70 |
| YOLO26-L, a = 1.5 | 42.9 | 64.7 | 1.51 |
| RF-DETR, a = 1.25 | 18.1 | 28.3 | 1.56 |
| RF-DETR, a = 2 | 236.2 | 467.5 | 1.98 |
| RF-DETR, a = 3 | 9,266 | 23,930 | 2.58 |

- **The ranking holds** across both detectors and every exponent. The larger a is, the more B's long waits count against it.
- **Absolute scores depend on the detector.** RF-DETR counts more vehicles as stopped than YOLO: 77 vs 52 in A and 86 vs 64 in B, mostly 5–20 s stops. That matches the over-counting seen on UAVDT. Scores from different detectors should not be mixed.
- **Per-approach detail in A is less robust.** With YOLO, A's worst approach was lower-left; with RF-DETR, upper-right and lower-left are nearly tied. B's top approach is the worst with both detectors.

#### Demo video

`outputs/demo/lethbridge_side_by_side.mp4` (5:07, 1920 × 1256) plays both annotated clips side by side in sync, with the total cost and running score filling in underneath. The annotations come from the YOLO run, the detector used when the video was made. It shows the same ranking (42.9 vs 64.7). Re-rendering it from RF-DETR needs an annotated RF-DETR pass first (`assess_intersection.py` without `--no-video`, then `demo_video.py`).

## 5. Challenges

The full log of 18 issues is in [`reports/intersection_scoring/challenges.md`](../intersection_scoring/challenges.md). The ones that most affected the results:

| Challenge | Effect | How it was handled |
|---|---|---|
| **Snowbank and traffic island detected as vehicles** in the Lethbridge clips | A traffic island with a signal pole in B became one "vehicle" waiting 175 s, 18% of the cost; B's score rose from 64.7 to 85.9 | Hand-drawn road polygon per clip that excludes islands and verges. The longest waits were checked by eye in the annotated video |
| **UAVDT clips shorter than a signal cycle** | Most cost comes from waits cut off at the clip edges; scores are snapshots | UAVDT used to test *measurement accuracy*; efficiency judged only on the 4–5 minute Lethbridge clips |
| **Night-time tracking** (validation M0901) | 22 vehicles became 74 track IDs, splitting long waits; score 54% too low | Track stitching added; remains the main error source and a limitation |
| **Drone drift and climbs** | Parked cars appear to move; moving cars appear to stop | Optical-flow camera motion compensation into frame-0 coordinates; checked during the drone's climbs in both clips |
| **Overfitting during training** | Best validation epochs at 1 (YOLO) and 5 (RF-DETR) | Best checkpoint by validation metric used; see Section 2.3 |
| **8 GB GPU** | YOLO26-L out of memory at batch 16 | Batch 8; the planned fallback to YOLO26-M was not needed |

## 6. Future Work

- **Longer and repeated recordings.** Five minutes covers only a few signal cycles, and the bootstrap interval only just excludes "equally efficient". Recording each intersection for 15–30 minutes at several times of day and days of the week would firm up the verdict and show how efficiency changes with demand, for example morning peak, midday and weekend.
- **Throughput-aware efficiency.** The score measures driver delay, not how well the signal uses its capacity. Natural next metrics, all computable from the existing tracks:
  - vehicles served per minute of green on each approach;
  - *wasted green*: green time with no vehicle crossing, after inferring signal phases from when queues start moving;
  - *cycle failures*: greens that end with vehicles still queued;
  - average delay graded against the Highway Capacity Manual A–F scale.
- **Calibrate the stop threshold per detector.** The 0.15 box sizes/s threshold was checked against YOLO's jitter. RF-DETR's extra stops on quiet UAVDT clips suggest re-measuring jitter and slow-moving speeds for the selected detector, and reporting absolute scores only within one detector.
- **Better training.** Stop early (about 5 epochs), sample every 5th–10th frame instead of every frame, add more varied and night-time footage, and save the checkpoint with the best F1.
- **Night and occlusion robustness.** Use appearance-based re-identification, or a tracker with stronger motion models, to stop long waits being split.
- **A labelled Lethbridge subset.** Hand-label waits in a minute of each clip to measure accuracy on our own footage, at our altitude and in winter conditions, rather than relying on UAVDT alone.
- **Automatic road regions.** Replace hand-drawn polygons with road segmentation, so new intersections can be scored without manual setup.
- **Operational use.** Combine with simulation (for example Webster's delay formula or SUMO) to estimate how much a timing change on B's top approach would reduce its score.

## 7. Conclusions

- **The pipeline measures waiting accurately where queues are real.** We built an end-to-end pipeline that scores a signalised intersection from drone footage alone.
  - RF-DETR was selected over YOLO26-L on validation F1 (0.946 vs 0.928), and the gain carried through to tracking (MOTA 0.85 vs 0.75, IDF1 0.90 vs 0.84).
  - On the UAVDT test intersections with real queues, the measured score is within 10% of the ground-truth score.
  - Its main weakness is over-counting brief stops at very quiet intersections, where scores are tiny anyway.
- **The cost function balances fairness and error.** The non-linear cost C(t) = t^1.5, averaged over all vehicles, keeps busier intersections from being penalised for volume and still weights long waits more heavily. Its thresholds sit where the data puts them: between detector jitter and the gap between stopped and moving vehicles.
- **In Lethbridge, intersection A (DJI_0233) is the more efficient one.** Intersection B (DJI_0232) imposes about 1.7× the cost per vehicle on the same traffic volume, driven mainly by long queues on its top approach. The ranking holds for both detectors and every exponent tested, and B is worse in 97.6% of bootstrap resamples.
- **Five minutes is enough to see the difference, but only just enough to call it.** The verdict became clear only after about two minutes of footage, and its 95% interval barely excludes zero. A city using this method should record longer and at several times of the week before changing signal timings. With that data, the per-approach breakdown already points to where a change would help most.

## References

- D. Du et al., "The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking," ECCV 2018 (UAVDT).
- J. Cao, J. Pang, X. Weng, R. Khirodkar, K. Kitani, "Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking," CVPR 2023 (OC-SORT).
- Roboflow, RF-DETR: real-time detection transformer, https://github.com/roboflow/rf-detr (rfdetr 1.12.1).
- Ultralytics, YOLO26, https://docs.ultralytics.com (ultralytics 8.4.216).
- Transportation Research Board, *Highway Capacity Manual*, signalised intersection level of service.
- F. V. Webster, "Traffic Signal Settings," Road Research Technical Paper No. 39, 1958.

## Reproducing

```bash
# Detector comparison figures
.venv/bin/python code/compare_models.py --run YOLO=models/yolo/2026-12-05_10-52-11 --run RF-DETR=models/rf-detr/2026-12-05_16-58-59
# RF-DETR scoring of Lethbridge + UAVDT test accuracy (about 15 min on an RTX 3060 Ti)
data/run_rfdetr_eval.sh
# Per-approach breakdown
.venv/bin/python code/approach_breakdown.py outputs/intersections_rfdetr/lethbridge_DJI_0233 --roi data/lethbridge_intersection/DJI_0233_roi.json
.venv/bin/python code/approach_breakdown.py outputs/intersections_rfdetr/lethbridge_DJI_0232 --roi data/lethbridge_intersection/DJI_0232_roi.json
# Report figures (also writes figures/lethbridge_bootstrap.json)
.venv/bin/python code/final_report_figures.py --intersections outputs/intersections_rfdetr
# Demo video
.venv/bin/python code/demo_video.py outputs/intersections/lethbridge_DJI_0233 outputs/intersections/lethbridge_DJI_0232 \
    --labels "Intersection A (DJI_0233)" "Intersection B (DJI_0232)" --out outputs/demo/lethbridge_side_by_side.mp4
```

`data/` is git-ignored, so `data/run_rfdetr_eval.sh` and the road polygons are local only. Copies of the polygons are in [`reports/intersection_scoring/rois/`](../intersection_scoring/rois/).
