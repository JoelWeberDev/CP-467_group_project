### Tracking (OC-SORT vs UAVDT ground truth, IoU 0.5)

| Sequence | Frames | GT IDs | Pred IDs | MOTA | IDF1 | Precision | Recall | ID switches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0101 | 407 | 20 | 32 | 0.939 | 0.970 | 0.944 | 0.998 | 0 |
| M0204 | 350 | 27 | 40 | 0.713 | 0.795 | 0.917 | 0.789 | 14 |
| M0501 | 352 | 20 | 23 | 0.466 | 0.635 | 0.931 | 0.504 | 3 |
| M0702 | 777 | 94 | 152 | 0.859 | 0.924 | 0.887 | 0.985 | 23 |
| M0901 | 1906 | 22 | 74 | 0.701 | 0.580 | 0.956 | 0.738 | 43 |
| **All (box weighted)** | | | | **0.802** | **0.834** | | | |

### Intersection score: ground truth vs predicted

| Sequence | N (GT / pred) | Waiting (GT / pred) | Mean wait s (GT / pred) | Score GT | Score pred | Score error |
|---|---:|---:|---:|---:|---:|---:|
| M0101 | 19 / 22 | 5 / 6 | 2.68 / 2.50 | 27.8 | 24.0 | -13.6% |
| M0204 | 21 / 21 | 7 / 6 | 1.27 / 0.94 | 6.7 | 3.8 | -43.2% |
| M0501 | 17 / 14 | 1 / 1 | 0.35 / 0.46 | 2.1 | 3.0 | +44.2% |
| M0702 | 89 / 122 | 59 / 85 | 6.41 / 6.05 | 101.0 | 86.4 | -14.5% |
| M0901 | 21 / 32 | 7 / 12 | 10.04 / 6.15 | 479.2 | 222.5 | -53.6% |

Spearman rank correlation of scores across sequences (GT vs predicted): **1.000**

### Exponent sensitivity: median |relative score error| across sequences

| a | median abs error |
|---:|---:|
| 1.25 | 30.1% |
| 1.5 | 34.4% |
| 2.0 | 43.2% |
| 2.5 | 50.6% |
| 3.0 | 57.2% |
