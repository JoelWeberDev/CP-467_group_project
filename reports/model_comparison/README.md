# Detector comparison: YOLO26-L vs RF-DETR

Both models were trained locally (RTX 3060 Ti, 8 GB) with the settings in `code/train_colab.ipynb`. There is one merged `vehicle` class and every frame is used (stride 1).

| | YOLO26-L | RF-DETR (Base) |
|---|---|---|
| Run folder | `models/yolo/2026-12-05_10-52-11` | `models/rf-detr/2026-12-05_16-58-59` |
| Epochs | 50 | 20 |
| Batch | 8 | 4 × 4 gradient accumulation = 16 |
| Start weights | COCO-pretrained `yolo26l.pt` | COCO-pretrained RF-DETR Base |

## Results

All scores are on the **validation split**. That is 5 UAVDT training sequences (M0101, M0204, M0501, M0702, M0901) held out from training, with 3,792 images. The test split was not used here. A detection counts as correct at IoU ≥ 0.5. The best epoch is the one with the highest validation F1.

| Model | Epochs | Best epoch | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | F1 at last epoch | Images/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26-L | 50 | 1 | 0.937 | 0.919 | 0.928 | 0.949 | 0.559 | 0.884 | 49.2 |
| RF-DETR | 20 | 5 | **0.953** | **0.939** | **0.946** | **0.966** | **0.578** | **0.926** | 38.2 |

Images/s is measured one image at a time, including preprocessing, on the RTX 3060 Ti.

- RF-DETR is ahead on every accuracy metric, by roughly 0.02. YOLO is about 30% faster.
- Both models peak early and then decline on validation. YOLO declines faster and further.

**The weights used for the intersection scoring are not the best-F1 epoch.** Each library saves its own "best" checkpoint by mAP@0.5:0.95:

- Ultralytics `best.pt` is epoch 14 (validation F1 ≈ 0.907, mAP@0.5:0.95 ≈ 0.576). All the tracking and scoring results in `reports/intersection_scoring/` used this checkpoint.
- RF-DETR's `checkpoint_best_total.pth` is chosen the same way.

![Best-epoch metrics](best_epoch_metrics.png)

![Validation curves](validation_curves.png)

## Why the early epochs score best

After the first few epochs, the models keep getting better at the 22 training scenes and worse at new ones. That is overfitting, and four things make it happen unusually early here.

**1. Validation loss rises while training loss falls.** This is the clearest sign of overfitting:

| YOLO epoch | 1 | 6 | 11 | 16 | 21 | 26 | 31 | 36 | 41 | 46 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train loss | 1.92 | 1.29 | 1.14 | 1.05 | 0.98 | 0.90 | 0.82 | 0.76 | 0.65 | 0.58 |
| Val loss | 2.15 | 2.37 | 2.21 | 2.46 | 2.58 | 2.64 | 2.74 | 2.90 | 2.92 | 2.92 |

RF-DETR follows the same pattern, but more mildly:

| RF-DETR epoch | 1 | 6 | 11 | 16 |
|---|---:|---:|---:|---:|
| Train loss | 4.15 | 3.19 | 2.96 | 2.84 |
| Val loss | 4.43 | 4.30 | 4.34 | 4.37 |

Its validation loss bottoms out around epoch 6 and then creeps up. The training-set precision, recall and mAP keep rising for both models (see each run's `performance.png`).

**2. The models already detect vehicles before training starts.** Both start from COCO-pretrained weights. COCO has car, truck and bus classes, and the task is a single merged `vehicle` class. So training mostly adapts an existing car detector to an overhead, small-object view, and that adaptation happens quickly. There is little left to learn that carries over to unseen scenes.

**3. One epoch is a lot of training, but on very similar data.** At stride 1, the 17,682 training images come from only **22 video sequences** at 30 fps. Neighbouring frames are almost identical: same intersection, same cars, same lighting.

- One YOLO epoch is about 2,200 gradient steps (batch 8). One RF-DETR epoch is about 1,100 optimiser steps (effective batch 16).
- Each epoch therefore shows the model those same 22 scenes hundreds of times over. By the end of epoch 1 it has effectively seen every scene many times.
- More epochs mainly teach it each scene's backgrounds, road markings and specific vehicles, which do not transfer to new places.

**4. The validation scenes differ from the training scenes, and one of them dominates.**

| Validation sequence | Images | Share |
|---|---:|---:|
| M0901 (night) | 1,906 | 50% |
| M0702 | 777 | 20% |
| M0101 | 407 | 11% |
| M0501 | 352 | 9% |
| M0204 | 350 | 9% |

Half of all validation images are from one night-time sequence. Its lighting, noise and appearance are the hardest to generalise to. As a model fits the daytime training scenes more tightly, it tends to lose accuracy on this kind of out-of-distribution footage first. That pulls the overall validation score down.

### Contributing factors

- **YOLO's learning-rate schedule.** YOLO runs 3 warm-up epochs at a fairly high learning rate (MuSGD, lr = 0.01, picked automatically by `optimizer=auto`). Its validation scores swing a lot in the first ~20 epochs; mAP@0.5:0.95 ranges 0.51–0.58. The F1 peak at epoch 1 is partly noise on top of the downward trend. RF-DETR uses a small learning rate (1e-4, AdamW) with EMA weights for validation, so its curves are smoother and its decline is milder.
- **Mosaic switched off for the last 10 YOLO epochs.** YOLO's last 10 epochs (`close_mosaic: 10`) train on plain images. That speeds up the fit to the training scenes, and the final slide in mAP@0.5 fits this.
- **The validation set is smaller than it looks.** 3,792 images sounds like a lot, but they come from only 5 sequences of correlated frames. Differences of about 0.01 between neighbouring epochs are within noise. The overall downward trend is not: it holds across all five metrics and both loss curves.

## What this means for training

- **Train for fewer epochs, or stop early on validation F1 or loss.** About 5 epochs for RF-DETR and fewer than 5 for YOLO would have matched or beaten the full runs, at a fraction of the GPU time. Ultralytics' `patience` and RF-DETR's early-stopping option can do this automatically.
- **Use a frame stride (e.g. 5–10) instead of every frame.** That keeps nearly all the scene variety at a fraction of the cost per epoch. It also makes "epochs" mean more, since each one would not repeat the same scenes so heavily.
- **More varied data helps more than longer training:** more sequences, more night footage, stronger augmentation (colour/brightness, blur, scale).
- **Choose checkpoints by the metric that matters downstream.** The libraries pick by mAP@0.5:0.95, which rewards tight boxes. Intersection scoring cares more about steady detection, i.e. recall and F1. That is why YOLO's saved `best.pt` (epoch 14) differs from its best-F1 epoch (1).

To regenerate the figures and the auto-generated table (`comparison.md`):

```
.venv/bin/python code/compare_models.py --run YOLO=models/yolo/<run> --run RF-DETR=models/rf-detr/<run>
```
