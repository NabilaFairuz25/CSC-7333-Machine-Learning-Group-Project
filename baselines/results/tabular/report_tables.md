# Report table rows (Member 3: tabular baselines)

Test split. Mean ± std over seeds for LightGBM (seeds 0, 1, 2, 3, 4); Logistic Regression is deterministic. Precision / recall / F1 are for the **closed** class at the
threshold that maximises validation macro-F1. AP_closed chance level = test closed rate.

## Table XI: chronological split

| Model | AUROC | AP_merged | AP_closed | Precision | Recall | F1 | ECE | Brier |
|---|---|---|---|---|---|---|---|---|
| Majority class | 0.500 | 0.932 | 0.068 | 0.000 | 0.000 | 0.000 | 0.043 | 0.066 |
| Logistic Regression | 0.801 | 0.978 | 0.297 | 0.278 | 0.462 | 0.347 | 0.027 | 0.057 |
| Logistic Regression (class-balanced) | 0.803 | 0.979 | 0.287 | 0.301 | 0.402 | 0.344 | 0.286 | 0.161 |
| LightGBM | 0.813 ± 0.001 | 0.979 ± 0.000 | 0.317 ± 0.003 | 0.339 ± 0.011 | 0.396 ± 0.029 | 0.365 ± 0.007 | 0.027 ± 0.000 | 0.056 ± 0.000 |

Test PRs: 13,123, closed rate 0.068.

## Table XIII: repository-disjoint split

| Model | AUROC | AP_closed | F1 |
|---|---|---|---|
| Majority class | 0.500 | 0.095 | 0.000 |
| Logistic Regression | 0.799 | 0.321 | 0.370 |
| Logistic Regression (class-balanced) | 0.792 | 0.303 | 0.354 |
| LightGBM | 0.803 ± 0.002 | 0.345 ± 0.003 | 0.386 ± 0.007 |

Test PRs: 13,139, closed rate 0.095.

## Table XIV: training cost (chronological split)

Hardware: x86_64, 2-core cloud CPU, 8 GB RAM, no GPU. Peak memory = whole process (incl. data).

| Model | Parameters | Train time | Peak memory |
|---|---|---|---|
| Logistic Regression | 61 weights | 0.2 s | 0.4 GB |
| Logistic Regression (class-balanced) | 61 weights | 0.2 s | 0.4 GB |
| LightGBM | 241 trees, ~15,220 leaves | 2.9 s | 0.5 GB |

## Table IX: hyper-parameters (selected by validation AP_closed)

| Model | Hyperparameter | Range | Selected (chronological / repo-disjoint) |
|---|---|---|---|
| Logistic Regression | C (inverse L2) | [0.001, 0.01, 0.1, 1.0, 10.0] | 10.0 / 0.01 |
| Logistic Regression (class-balanced) | C (inverse L2) | [0.001, 0.01, 0.1, 1.0, 10.0] | 1.0 / 1.0 |
| LightGBM | num. leaves | [15, 31, 63] | 63 / 31 |
| LightGBM | learning rate | [0.03, 0.1] | 0.03 / 0.1 |
| LightGBM | num. estimators | early stopping (patience 100, max 3000) | 221–264 / 54–83 |
| LightGBM | min. child samples | [20, 100] | 100 / 100 |
