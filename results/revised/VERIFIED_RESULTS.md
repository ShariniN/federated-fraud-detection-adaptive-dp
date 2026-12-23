# IEEE-CIS verification

The final chronological holdout contains 59,054 transactions and 2,213 frauds. Model selection and the pipeline comparison use earlier data.

## Federated comparison

| Arm | Average precision | F1 | Frauds at 2% alerts | Borderline frauds at 2% alerts | Borderline recall at tuned threshold | Fraud coverage | Review rate |
|---|---|---|---|---|---|---|---|
| baseline_dp_fedavg | 0.3794 ± 0.0066 | 0.3977 ± 0.0036 | 686.0000 ± 4.3589 | 117.0000 ± 11.2694 | 0.0921 ± 0.0134 | 0.9036 ± 0.0058 | 0.4302 ± 0.0133 |
| component1_only | 0.3807 ± 0.0096 | 0.4030 ± 0.0024 | 690.6667 ± 0.5774 | 124.6667 ± 9.4516 | 0.1204 ± 0.0184 | 0.9059 ± 0.0058 | 0.4389 ± 0.0064 |
| component2_only | 0.3761 ± 0.0088 | 0.3877 ± 0.0024 | 688.0000 ± 6.0828 | 124.3333 ± 10.0664 | 0.0733 ± 0.0051 | 0.9047 ± 0.0111 | 0.4392 ± 0.0182 |
| full_system | 0.3753 ± 0.0084 | 0.3991 ± 0.0021 | 684.0000 ± 3.6056 | 116.6667 ± 8.3865 | 0.1030 ± 0.0042 | 0.9054 ± 0.0079 | 0.4375 ± 0.0137 |

Values are mean ± sample standard deviation over three matched initialization seeds. The uncertainty-weighted arms also spend 1.0 on validation statistics over 20 rounds. Per-bank results and paired changes are in the federated CSVs.

At 1,181 alerts, adaptive clipping alone caught 690.7 frauds on average, standard DP-FedAvg caught 686.0, and the full system caught 684.0. All three use the same final cohort. The project used this period during the midpoint. Replication on a fresh later window would strengthen any claim about future performance. The banks are simulated and the accounted training guarantee is conditional on the shared fitted preprocessing.

## Paired primary comparison

| Seed | AP change | Change in frauds at 2% alerts | Change in borderline frauds at 2% alerts | Borderline recall change |
|---|---|---|---|---|
| 0.0000 | -0.0141 | 0.0000 | 3.0000 | 0.0197 |
| 1.0000 | -0.0003 | -5.0000 | -1.0000 | 0.0014 |
| 2.0000 | 0.0023 | -1.0000 | -3.0000 | 0.0113 |

Full system minus standard DP-FedAvg gives a mean AP difference of -0.0041. The exact two-sided paired sign-flip test gives p = 0.750. With three paired runs its smallest possible two-sided p-value is 0.25. The comparison describes this particular time window and simulated bank partition.

## Pipeline and model comparison

Mean development-window average precision over three seeds in pooled training. These rows use the same training schedule and DP settings for all models. Equal settings measure performance under one protocol. Model-specific tuning could change the rankings. The pooled comparison fixes random seeds, including for training noise, to study utility. The federated benchmark uses fresh draws for private sampling and noise.

| Pipeline | Logistic regression | FraudMLP | Tabular ResNet |
|---|---|---|---|
| base | 0.3065 | 0.3251 | 0.2841 |
| combo_std_nopca | 0.3143 | 0.3400 | 0.2965 |
| pca_none | 0.3651 | 0.3610 | 0.2962 |
| scale_std | 0.2948 | 0.3199 | 0.2814 |

- On `base`, FraudMLP had the highest mean AP (0.3251).
- On `combo_std_nopca`, FraudMLP had the highest mean AP (0.3400).
- On `pca_none`, logistic regression had the highest mean AP (0.3651).
- On `scale_std`, FraudMLP had the highest mean AP (0.3199).

## Evidence for preprocessing choices

Differences below are development-window FraudMLP average precision minus the base pipeline, averaged over the same three seeds. A single contrast describes these data and settings.

| Step | Alternative | AP | Change | Reason for testing |
|---|---|---|---|---|
| Numerical imputation | impute_mean | 0.3301 | +0.0050 | Median reduces the influence of extreme amounts. |
| Missing-value indicators | impute_noflags | 0.3292 | +0.0041 | Flags preserve the distinction between absent and imputed data. |
| Categorical encoding | encode_label | 0.3203 | -0.0048 | Frequency avoids imposing a numeric order but merges equally frequent categories. |
| Categorical encoding | encode_target | 0.3499 | +0.0248 | Out-of-fold target encoding uses labels and can be unstable for rare categories. |
| Skew and scale | scale_std | 0.3199 | -0.0052 | Standardization controls scale. Yeo–Johnson additionally compresses skewed tails. |
| Skew and scale | scale_minmax | 0.2015 | -0.1236 | Min–max scaling depends on observed extremes. |
| Feature dimension | pca_32 | 0.3049 | -0.0202 | More compression reduces parameters and may discard minority-class signal. |
| Feature dimension | pca_128 | 0.3434 | +0.0183 | Retaining more components increases the feature and first-layer dimensions. |
| Feature dimension | pca_none | 0.3610 | +0.0359 | Unreduced features retain directions PCA may discard. |
| Combined changes | combo_std_nopca | 0.3400 | +0.0149 | Tests whether power transformation and PCA work well together. |
| Combined changes | combo_naive | 0.2640 | -0.0611 | Tests several simpler choices together. Their individual effects cannot be isolated here. |

Changing input scales changes the gradient norms that meet the clipping threshold. Truncating PCA can discard fraud-relevant variation and changes the number of first-layer weights. A linear classifier and a nonlinear network can therefore respond differently to the same feature transformation.

For FraudMLP the estimated effect of adding Yeo–Johnson with PCA minus its effect without PCA was -0.0158 AP. This is a descriptive interaction under this training schedule.

## Class balancing

| Training sample | Rows | Mean AP | Recall | Precision |
|---|---|---|---|---|
| adasyn | 417658 | 0.3326 | 0.3468 | 0.3876 |
| borderline | 419939 | 0.3223 | 0.3874 | 0.3270 |
| none | 334836 | 0.3251 | 0.2221 | 0.6926 |
| smote | 419939 | 0.3324 | 0.3405 | 0.3984 |

Every method scores the same unaltered evaluation rows. Oversampling can shift the precision–recall tradeoff and adds optimizer steps at fixed epochs. The accountant treats each synthetic row as one input. One original transaction can affect multiple synthetic rows, so those runs do not establish a privacy bound for an original transaction.

## Time and splitting

| Split | Evaluation rows | First second | Last second | Fraud prevalence | Mean AP |
|---|---|---|---|---|---|
| temporal | 53149 | 12415009 | 13990904 | 2.98% | 0.3251 |
| random | 53149 | 86510 | 13990801 | 3.47% | 0.3820 |
| reverse | 53149 | 86400 | 1261230 | 2.70% | 0.2769 |

The forward split evaluates future transactions using evidence available earlier. Random and reverse splits evaluate different records, with different fraud prevalences. Their AP differences include this change in case mix. The dataset supplies relative seconds. Fraud labels can also arrive after the transaction, a delay this retrospective dataset does not model. [Dal Pozzolo et al. on deployment conditions](https://dalpozz.github.io/static/pdf/TNNLS_2017.pdf)

## Storage precision

0 of 399 raw float columns lost distinct observed values. The largest transaction-amount rounding error was 0.000375000. Both model branches train in float32.

| Preprocessing precision | Average precision | Fraud recall | Accuracy |
|---|---|---|---|
| float32 | 0.2620 | 0.2021 | 0.9733 |
| float64 | 0.2677 | 0.2065 | 0.9733 |

## Literature support for FraudMLP

Hyphatia evaluated logistic regression and a nonlinear MLP head on IEEE-CIS with a self-supervised representation. Saran and Görür used a compact MLP as the common model for federated fraud experiments. These studies support testing an MLP. The specific widths, input representation and optimizer in FraudMLP remain project choices. [Hyphatia](https://doi.org/10.1109/OJCS.2025.3570600) · [Saran and Görür](https://dergipark.org.tr/en/download/article-file/6007008)

## Gaussian noise in financial fraud research

Saran and Görür apply Gaussian DP-SGD to credit-card transactions, including an IEEE-CIS replication. In this project the maximum clipping norm bounds each training contribution, and the Gaussian noise scale is fixed at the noise multiplier times that norm. This is evidence of research use in finance. [Financial-domain study](https://dergipark.org.tr/en/download/article-file/6007008)

## Published comparison

Saran and Görür report tuned F1 of 0.395 ± 0.047 for IEEE-CIS DP-FedAvg at reported ε of 8.10 ± 5.30. The historical single-seed ε≈8 project baseline had F1 of 0.4023. The revised table above targets training ε=3 on a temporal holdout. The published study uses a stratified split and SMOTE. [Published Table 9](https://dergipark.org.tr/en/download/article-file/6007008)
