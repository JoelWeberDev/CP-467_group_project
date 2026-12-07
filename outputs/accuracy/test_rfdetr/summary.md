### Tracking (OC-SORT vs UAVDT ground truth, IoU 0.5)

| Sequence | Frames | GT IDs | Pred IDs | MOTA | IDF1 | Precision | Recall | ID switches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0403 | 514 | 99 | 119 | 0.906 | 0.916 | 0.938 | 0.972 | 62 |
| M1303 | 445 | 60 | 63 | 0.941 | 0.965 | 0.977 | 0.964 | 5 |
| M1401 | 1050 | 59 | 100 | 0.618 | 0.770 | 0.849 | 0.753 | 23 |
| M0801 | 298 | 24 | 29 | 0.951 | 0.976 | 0.954 | 0.999 | 0 |
| M1009 | 604 | 31 | 41 | 0.857 | 0.918 | 0.925 | 0.936 | 25 |
| M0203 | 1007 | 56 | 86 | 0.781 | 0.878 | 0.842 | 0.964 | 10 |
| M0205 | 646 | 27 | 35 | 0.907 | 0.943 | 0.942 | 0.967 | 2 |
| **All (box weighted)** | | | | **0.845** | **0.897** | | | |

### Intersection score: ground truth vs predicted

| Sequence | N (GT / pred) | Waiting (GT / pred) | Mean wait s (GT / pred) | Score GT | Score pred | Score error |
|---|---:|---:|---:|---:|---:|---:|
| M0403 | 92 / 98 | 40 / 44 | 5.40 / 5.23 | 20.6 | 19.4 | -5.6% |
| M1303 | 50 / 51 | 4 / 4 | 1.15 / 1.10 | 4.3 | 4.1 | -4.5% |
| M1401 | 56 / 64 | 9 / 17 | 0.49 / 1.15 | 0.9 | 2.9 | +218.9% |
| M0801 | 20 / 21 | 10 / 10 | 4.13 / 3.80 | 12.0 | 10.9 | -9.5% |
| M1009 | 28 / 30 | 4 / 5 | 0.86 / 1.44 | 2.7 | 5.2 | +94.8% |
| M0203 | 32 / 42 | 3 / 3 | 0.43 / 0.38 | 1.0 | 1.0 | -8.5% |
| M0205 | 23 / 24 | 6 / 6 | 1.57 / 1.52 | 5.4 | 5.1 | -4.1% |

Spearman rank correlation of scores across sequences (GT vs predicted): **0.857**

### Exponent sensitivity: median |relative score error| across sequences

| a | median abs error |
|---:|---:|
| 1.25 | 8.7% |
| 1.5 | 8.5% |
| 2.0 | 8.1% |
| 2.5 | 9.8% |
| 3.0 | 12.7% |
