# Feedback study — result tables

Mean ± standard deviation over seeds 0, 1, 2 (n is shown when fewer than 3 seeds have finished). Gaussian training with ε recorded in each run. "Current" = the development pipeline. Threshold chosen on validation data and scored on the development window. The pooled runs seed the random generator for matched utility comparisons. Their accountant values describe the training settings, and their reproducible noise streams are unsuitable for a private model release. A dash marks combinations outside the experimental design. Timings reflect concurrent CPU workloads. AP is average precision as computed by scikit-learn.

### Model comparison (current pipeline)

| Model | Parameters | DP AUC-PR | DP AUC-ROC | DP F1 | Non-private AUC-PR | DP minus non-private AP | Training time (DP) |
|---|---|---|---|---|---|---|---|
| FraudMLP | 2,898 | 0.325 ± 0.006 | 0.807 ± 0.007 | 0.336 | 0.378 ± 0.008 | -0.053 | 4.4 min |
| Tabular ResNet | 141,698 | 0.284 ± 0.001 | 0.751 ± 0.006 | 0.325 | 0.405 ± 0.003 | -0.121 | 20.3 min |
| Logistic Regression | 146 | 0.306 ± 0.005 | 0.777 ± 0.004 | 0.322 | 0.311 ± 0.004 | -0.004 | 1.7 min |

### Split / sorting (point 4)

| Option | FraudMLP AUC-PR | FraudMLP AUC-ROC | FraudMLP F1 | Δ AUC-PR vs current (FraudMLP) |
|---|---|---|---|---|
| Temporal: oldest 90% train, newest 10% test (current) | 0.325 ± 0.006 | 0.807 ± 0.007 | 0.336 | — |
| Random stratified 10% test | 0.382 ± 0.003 | 0.828 ± 0.008 | 0.358 | +0.057 |
| Reversed: newest 90% train, oldest 10% test | 0.277 ± 0.013 | 0.811 ± 0.004 | 0.287 | -0.048 |

### Imputation (point 5)

| Option | FraudMLP AUC-PR | FraudMLP AUC-ROC | FraudMLP F1 | Δ AUC-PR vs current (FraudMLP) |
|---|---|---|---|---|
| Median + missing indicators (current) | 0.325 ± 0.006 | 0.807 ± 0.007 | 0.336 | — |
| Mean + missing indicators | 0.330 ± 0.012 | 0.813 ± 0.011 | 0.330 | +0.005 |
| Median, no missing indicators | 0.329 ± 0.003 | 0.808 ± 0.004 | 0.347 | +0.004 |

### Encoding (points 5 and 7)

| Option | FraudMLP AUC-PR | Logistic Regression AUC-PR | Tabular ResNet AUC-PR | FraudMLP AUC-ROC | FraudMLP F1 | Δ AUC-PR vs current (FraudMLP) |
|---|---|---|---|---|---|---|
| Frequency (current) | 0.325 ± 0.006 | 0.306 ± 0.005 | 0.284 ± 0.001 | 0.807 ± 0.007 | 0.336 | — |
| Target encoding (reads the labels) | 0.350 ± 0.007 | 0.329 ± 0.004 | — | 0.825 ± 0.002 | 0.348 | +0.025 |
| Label / integer codes | 0.320 ± 0.006 | 0.255 ± 0.003 | — | 0.783 ± 0.006 | 0.329 | -0.005 |

### Scaling (points 5 and 7)

| Option | FraudMLP AUC-PR | Logistic Regression AUC-PR | Tabular ResNet AUC-PR | FraudMLP AUC-ROC | FraudMLP F1 | Δ AUC-PR vs current (FraudMLP) |
|---|---|---|---|---|---|---|
| Yeo-Johnson + standardisation (current) | 0.325 ± 0.006 | 0.306 ± 0.005 | 0.284 ± 0.001 | 0.807 ± 0.007 | 0.336 | — |
| Standardisation only | 0.320 ± 0.002 | 0.295 ± 0.002 | 0.281 ± 0.001 | 0.796 ± 0.005 | 0.325 | -0.005 |
| Min-max | 0.201 ± 0.005 | 0.179 ± 0.002 | — | 0.790 ± 0.003 | 0.178 | -0.124 |

### Dimensionality (points 5 and 7)

| Option | FraudMLP AUC-PR | Logistic Regression AUC-PR | Tabular ResNet AUC-PR | FraudMLP AUC-ROC | FraudMLP F1 | Δ AUC-PR vs current (FraudMLP) |
|---|---|---|---|---|---|---|
| PCA 32 | 0.305 ± 0.016 | 0.278 ± 0.001 | — | 0.792 ± 0.001 | 0.317 | -0.020 |
| PCA 72 (current) | 0.325 ± 0.006 | 0.306 ± 0.005 | 0.284 ± 0.001 | 0.807 ± 0.007 | 0.336 | — |
| PCA 128 | 0.343 ± 0.006 | 0.345 ± 0.003 | — | 0.815 ± 0.005 | 0.346 | +0.018 |
| No PCA (480 features) | 0.361 ± 0.006 | 0.365 ± 0.001 | 0.296 ± 0.003 | 0.823 ± 0.002 | 0.356 | +0.036 |

### Class balancing (point 5)

| Option | FraudMLP AUC-PR | FraudMLP AUC-ROC | FraudMLP F1 | Δ AUC-PR vs current (FraudMLP) |
|---|---|---|---|---|
| No resampling | 0.325 ± 0.006 | 0.807 ± 0.007 | 0.336 | — |
| SMOTE | 0.332 ± 0.007 | 0.830 ± 0.001 | 0.367 | +0.007 |
| Borderline-SMOTE | 0.322 ± 0.009 | 0.826 ± 0.003 | 0.355 | -0.003 |
| ADASYN | 0.333 ± 0.003 | 0.826 ± 0.003 | 0.365 | +0.008 |

### Combinations (point 6)

| Option | FraudMLP AUC-PR | Logistic Regression AUC-PR | FraudMLP AUC-ROC | FraudMLP F1 | Δ AUC-PR vs current (FraudMLP) |
|---|---|---|---|---|---|
| Current pipeline | 0.325 ± 0.006 | 0.306 ± 0.005 | 0.807 ± 0.007 | 0.336 | — |
| Naive: mean, no indicators, label codes, min-max, no PCA | 0.264 ± 0.013 | 0.232 ± 0.003 | 0.791 ± 0.007 | 0.233 | -0.061 |
| Standardisation only + no PCA | 0.340 ± 0.006 | 0.314 ± 0.007 | 0.802 ± 0.003 | 0.339 | +0.015 |

### Does the model ranking depend on the pipeline? (point 7)

| Pipeline | FraudMLP | Logistic Regression | Tabular ResNet | Highest AUC-PR |
|---|---|---|---|---|
| base | 0.325 ± 0.006 | 0.306 ± 0.005 | 0.284 ± 0.001 | FraudMLP |
| pca_32 | 0.305 ± 0.016 | 0.278 ± 0.001 | — | FraudMLP |
| pca_128 | 0.343 ± 0.006 | 0.345 ± 0.003 | — | Logistic Regression |
| pca_none | 0.361 ± 0.006 | 0.365 ± 0.001 | 0.296 ± 0.003 | Logistic Regression |
| scale_std | 0.320 ± 0.002 | 0.295 ± 0.002 | 0.281 ± 0.001 | FraudMLP |
| scale_minmax | 0.201 ± 0.005 | 0.179 ± 0.002 | — | FraudMLP |
| encode_label | 0.320 ± 0.006 | 0.255 ± 0.003 | — | FraudMLP |
| encode_target | 0.350 ± 0.007 | 0.329 ± 0.004 | — | FraudMLP |
| combo_std_nopca | 0.340 ± 0.006 | 0.314 ± 0.007 | 0.297 ± 0.005 | FraudMLP |
| combo_naive | 0.264 ± 0.013 | 0.232 ± 0.003 | — | FraudMLP |

### float32 vs float64 (point 3)

- Raw data, all 590,540 rows: 399 decimal columns; columns where float32 merges two different values: 0; largest relative error 5.9e-08; largest payment-amount error 3.7e-04.
- Identical pipeline on a 25% subsample (132,872 rows): largest feature difference 6.0e+01; lowest component correlation 0.806675; FraudMLP AUC-PR float32 0.2620 ± 0.0144 vs float64 0.2677 ± 0.0151.
