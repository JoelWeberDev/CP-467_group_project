### Tracking (OC-SORT vs UAVDT ground truth, IoU 0.5)

| Sequence | Frames | GT IDs | Pred IDs | MOTA | IDF1 | Precision | Recall | ID switches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0403 | 514 | 99 | 111 | 0.877 | 0.936 | 0.906 | 0.978 | 7 |
| M1303 | 445 | 60 | 65 | 0.908 | 0.951 | 0.934 | 0.976 | 2 |
| M1401 | 1050 | 59 | 98 | 0.539 | 0.706 | 0.877 | 0.629 | 16 |
| M0801 | 298 | 24 | 30 | 0.906 | 0.955 | 0.914 | 1.000 | 0 |
| M1009 | 604 | 31 | 45 | 0.391 | 0.531 | 0.982 | 0.400 | 17 |
| M0203 | 1007 | 56 | 81 | 0.754 | 0.866 | 0.862 | 0.899 | 7 |
| M0205 | 646 | 27 | 31 | 0.892 | 0.931 | 0.955 | 0.937 | 1 |
| **All (box weighted)** | | | | **0.751** | **0.840** | | | |

### Intersection score: ground truth vs predicted

| Sequence | N (GT / pred) | Waiting (GT / pred) | Mean wait s (GT / pred) | Score GT | Score pred | Score error |
|---|---:|---:|---:|---:|---:|---:|
| M0403 | 92 / 97 | 40 / 41 | 5.40 / 5.14 | 20.6 | 19.4 | -5.6% |
| M1303 | 50 / 53 | 4 / 4 | 1.15 / 1.09 | 4.3 | 4.2 | -4.2% |
| M1401 | 56 / 61 | 11 / 9 | 0.56 / 0.46 | 1.0 | 0.9 | -11.2% |
| M0801 | 20 / 23 | 10 / 11 | 4.12 / 3.64 | 12.0 | 10.3 | -14.8% |
| M1009 | 28 / 27 | 5 / 3 | 0.94 / 0.76 | 2.6 | 2.3 | -10.4% |
| M0203 | 32 / 34 | 4 / 5 | 0.94 / 0.71 | 3.1 | 1.8 | -42.2% |
| M0205 | 23 / 21 | 6 / 6 | 1.52 / 1.70 | 5.3 | 5.8 | +10.4% |

Spearman rank correlation of scores across sequences (GT vs predicted): **0.964**

### Exponent sensitivity: median |relative score error| across sequences

| a | median abs error |
|---:|---:|
| 1.25 | 13.3% |
| 1.5 | 10.4% |
| 2.0 | 6.3% |
| 2.5 | 6.8% |
| 3.0 | 9.2% |
