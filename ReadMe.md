# Overhead Traffic Detection and Analysis

## Overview


## Code Usage

### Setting up environment in windows
> Don't use windows it sucks if you are on a windows machine, install wsl and follow the linux instructions

### Setting up environment linux
> navigate to to the root directory of the project
> create venv: `python -m venv .venv`
> activate venv: `source .venv/bin/activate`
> install requirements: `pip install -r requirements.txt`

### Running the code
> after environment setup run code with `python ./code/main.py`

### Training
> Actual training happens on Colab where cloud GPUs are avalable
> 1. Push your changes to GitHub. `train_colab.ipynb` clones the repo on Colab, so the branch set in `REPO_BRANCH` is what gets trained (no uploading code to Drive)
> 2. Private repo only: add a GitHub token with read access as the Colab secret `GITHUB_TOKEN` (key icon in the left sidebar)
> 3. Open `train_colab.ipynb` in Colab, set `REPO_URL`, `REPO_BRANCH`, and `DRIVE_DIR` in the settings cell, then Runtime → Run all
> 4. Trained models are saved to `DRIVE_DIR/models/` on Google Drive. Each run folder has `code_version.txt` with the commit it was trained from




### Training with merged classes
> `prepareUAVDT` merges car, truck, and bus into a single `vehicle` class by default (`merge_classes=True`).
> In `train_colab.ipynb` this is the `MERGE_CLASSES` setting; the convert cell prints `data.yaml` and checks the COCO categories before training starts.
> Models trained earlier with 3 classes still work everywhere below: inference uses class-agnostic NMS and tracking ignores the class.

## Intersection assessment pipeline

```
video / frames -> detector (YOLO or RF-DETR) -> camera motion compensation -> OC-SORT -> ROI clip -> cost function -> report
```

| File | Purpose |
|---|---|
| `code/tracking.py` | OC-SORT tracker (ORU, OCM, OCR), class agnostic |
| `code/pipeline.py` | Frame reading, cached detection, camera motion compensation |
| `code/intersection_score.py` | Waiting detection, cost function `C(t) = t^a`, `Score = (1/N) Σ C(t_i)`, ROI helpers |
| `code/assess_intersection.py` | CLI: draw ROI, assess a clip, rank intersections |
| `code/evaluate_accuracy.py` | Accuracy determination: tracking metrics and GT vs predicted score on UAVDT |

### Assess drone footage
```bash
# 1. Draw the intersection on the first frame to clip out parking lots etc. (Enter saves)
python code/assess_intersection.py roi footage/king_st.mp4 --output footage/king_st_roi.json
# 2. Score it (detections are cached in the output folder, so re-runs with new scoring settings are fast)
python code/assess_intersection.py assess footage/king_st.mp4 --weights models/yolo/<run> \
    --roi footage/king_st_roi.json --output outputs/intersections/king_st
# 3. Rank every assessed intersection
python code/assess_intersection.py compare outputs/intersections/* --output outputs/ranking
```
Each assess folder gets `report.json`, `vehicles.csv` (wait per vehicle), `waits.png`, and `annotated.mp4`
(waiting vehicles red with their wait timer, moving vehicles green). A UAVDT sequence can be assessed with
`assess data/uavdt/test/img --sequence M0403 ...`. Long clips can use `--stride 2` to halve detection time.

### Scoring
- A vehicle is waiting while its speed, in its own box sizes per second over a 1 s window, is below
  `stop_speed` (0.15); it is moving again above `move_speed` (0.35). Normalising by box size makes the
  threshold independent of altitude.
- `t_i` is the total of all of a vehicle's stops of at least 1 s (queue creep does not reset it).
- `Score = (1/N) Σ t_i^a` with `a = 1.5` by default (chosen on the UAVDT validation sequences, see `reports/intersection_scoring/cost_function_tuning.md`); `cost_per_minute = Σ t_i^a / minutes` is also reported.
- Speeds are measured after camera motion compensation, so drone drift is not mistaken for movement.
- Stationary-the-whole-time vehicles visible for over 120 s are treated as parked; tracks split while
  stopped (occlusion) are stitched back together; vehicles waiting at the clip start/end are flagged
  (`censored_share_of_cost`) because their true wait is unknown, so clips should cover several light cycles.

### Accuracy determination
```bash
python code/evaluate_accuracy.py --weights models/yolo/<run>            # intersection sequences
python code/evaluate_accuracy.py --weights models/yolo/<run> --all      # every usable test sequence
```
Writes `outputs/accuracy/<model>/summary.md` with MOTA / IDF1 per sequence, ground truth vs predicted
score, the rank correlation, and the error for several exponents `a`.
