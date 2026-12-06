# Detector comparison (validation split)

Best epoch is chosen by validation F1. Validation = held-out UAVDT train sequences, not the test split.

| Model | Epochs | Best epoch | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Final-epoch F1 | Images/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO | 50 | 1 | 0.937 | 0.919 | 0.928 | 0.949 | 0.559 | 0.884 | 49.2 |
| RF-DETR | 20 | 5 | 0.953 | 0.939 | 0.946 | 0.966 | 0.578 | 0.926 | 38.2 |

![Best-epoch metrics](best_epoch_metrics.png)

![Validation curves](validation_curves.png)
