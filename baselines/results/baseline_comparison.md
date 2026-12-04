| Split | Cohort | Model | Runs | AUROC | AP (closed) | F1 (closed) | ECE | Brier | Time / run | Peak RAM |
|---|---|---|---|---|---|---|---|---|---|---|
| chronological | full (87k) | Majority class | 1 | 0.500 | 0.068 | 0.000 | 0.043 | 0.066 | 0.0 s | 0.4 GB |
| chronological | full (87k) | Logistic Regression | 1 | 0.801 | 0.297 | 0.347 | 0.027 | 0.057 | 0.2 s | 0.4 GB |
| chronological | full (87k) | Logistic Regression (class-balanced) | 1 | 0.803 | 0.287 | 0.344 | 0.286 | 0.161 | 0.2 s | 0.4 GB |
| chronological | full (87k) | LightGBM | 5 | 0.813 ± 0.001 | 0.317 ± 0.003 | 0.365 ± 0.007 | 0.027 ± 0.000 | 0.056 ± 0.000 | 2.9 s | 0.5 GB |
| repository-disjoint | full (87k) | Majority class | 1 | 0.500 | 0.095 | 0.000 | 0.008 | 0.086 | 0.0 s | 0.5 GB |
| repository-disjoint | full (87k) | Logistic Regression | 1 | 0.799 | 0.321 | 0.370 | 0.005 | 0.074 | 0.1 s | 0.5 GB |
| repository-disjoint | full (87k) | Logistic Regression (class-balanced) | 1 | 0.792 | 0.303 | 0.354 | 0.274 | 0.170 | 0.2 s | 0.5 GB |
| repository-disjoint | full (87k) | LightGBM | 5 | 0.803 ± 0.002 | 0.345 ± 0.003 | 0.386 ± 0.007 | 0.005 ± 0.001 | 0.073 ± 0.000 | 1.3 s | 0.5 GB |
| chronological | full (87k) | GraphSAGE (2 layers), 2-cells-branch complex | 3 | 0.808 ± 0.001 | 0.305 ± 0.003 | 0.356 ± 0.004 | 0.034 ± 0.003 | 0.058 ± 0.000 | 23 min | 6.0 GB |
| chronological | 12k sample | GraphSAGE (2 layers), 2-cells-branch complex | 3 | 0.807 ± 0.005 | 0.327 ± 0.007 | 0.311 ± 0.008 | 0.034 ± 0.003 | 0.062 ± 0.001 | 96.4 s | 2.0 GB |
| chronological | 12k sample | GraphSAGE, no message passing | 3 | 0.808 ± 0.005 | 0.315 ± 0.022 | 0.326 ± 0.034 | 0.017 ± 0.003 | 0.059 ± 0.000 | 33.0 s | 1.4 GB |
| chronological | 12k sample | GraphSAGE, graph only | 3 | 0.770 ± 0.009 | 0.227 ± 0.003 | 0.306 ± 0.018 | 0.028 ± 0.007 | 0.063 ± 0.001 | 3 min | 1.8 GB |
