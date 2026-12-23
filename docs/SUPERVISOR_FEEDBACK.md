# Midpoint review: what was asked and where it is answered

Each row maps one comment from the midpoint review to the work that answers it. Numbers
come from `results/final` (see `results/final/RESULTS.md`), and every item has a page in the
dashboard (`streamlit run app/dashboard.py`).

| Review comment | What was done | Evidence |
|---|---|---|
| Literature review needs to be updated | The new evidence below changes what the review must cover: anomaly handling in fraud data, synthetic oversampling and DP, disparate impact of DP on minority classes, conformal coverage under drift, and post-processing (averaging) of DP models. Suggested additions are listed in the section below; the review itself is the author's to write. | this file, section "Literature to add" |
| ETL: explore the data with visual tools and report the findings for preprocessing | `experiments/eda.py` streams the raw CSVs and computes every statistic on the development period only (earliest 90%). Nine figures plus a findings table that ties each finding to a preprocessing decision. | `results/final/eda/`, dashboard page "Data and its problems" |
| Justify the anomalies from the findings; use the literature to decide whether to remove them | Outliers were measured three ways (amount IQR, multi-feature z-scores, Isolation Forest). Extreme rows are strongly enriched for fraud, so deleting them deletes signal. The removal ablation (`central_study.py --study outliers`) measures the cost of dropping them anyway. | `eda_outliers.png`, `results/final/central/`, page "Noise: added and removed" |
| No clear candidate model: experiment with them all | Logistic regression, FraudMLP and TabularResNet compared with and without DP-SGD, plus gradient-boosted trees and an unsupervised Isolation Forest as non-private references; FraudMLP and logistic regression also compared inside the Flower federation. | page "Detection models", `results/final/central/central_models.png` |
| Justify the imbalance; synthesize data and look at overfitting | SMOTE, Borderline-SMOTE and ADASYN against class weighting, under-sampling and no rebalancing, each with and without DP. Per-epoch train-versus-future curves and recall on synthetic versus real frauds expose overfitting to the synthetic rows. | page "Class imbalance", `central_imbalance_curves.png` |
| A technique to resolve the imbalance, usable as the novelty | Synthetic rows break the per-transaction DP guarantee (one real fraud shapes many synthetic rows). The project's Component 1, uncertainty-adaptive clipping, is a DP-compatible alternative: it shrinks the clipping bound of confidently classified (mostly legitimate) rows so fraud rows carry a larger share of every noisy update. The bank-side diagnostics quantify that share; the lambda dose-response tests it. | page "Federated results" tab "Inside adaptive clipping" |
| Detection models (at least 3) | See above: three neural detectors plus two references. | page "Detection models" |
| Framework or pipeline? | Both, at different layers. The **pipeline** is the offline data path (explore, transform, load: `src/preprocessing/pipeline.py`). The **framework** is the federated system built on Flower: a ServerApp with a custom strategy, a ClientApp per bank, per-bank privacy accounting kept in Flower's node state, and pluggable aggregation rules (`src/federated/flower_engine.py`, `flower_app/`). | README "Architecture" |
| Common evaluation metrics | Every experiment reports average precision (primary), ROC-AUC, F1, precision and recall at a threshold chosen on validation data, and recall at 1% false-positive rate. | all result tables |
| Detection model, noise addition, noise removal | Noise addition: Gaussian (the accounted DP-SGD mechanism) against Laplace and Uniform noise of the same standard deviation, clipping without noise, and no clipping or noise; plus the privacy-budget sweep. Noise removal, two readings: in the data (dropping outlying rows) and in the model (server-side exponential moving average of the noisy global models, free under DP's post-processing property). | page "Noise: added and removed" |
| Finalize the dataset | Three representations (72 / 128 principal components and all 480 scaled features) built on identical banks and folds; the federated benchmark uses the one with the best validation AP under a rule fixed before the runs. | page "Preprocessing", `results/final/selected.json` |
| Internal detection model with novelty | FraudMLP inside the Flower federation with the two components: adaptive clipping (Component 1) and uncertainty-weighted aggregation (Component 2). Component 2 as proposed was found to down-weight the bank holding the most fraud; a corrected, prevalence-neutral statistic was declared before it was run and tested. | page "Federated results" tab "Bank weights" |
| Noise experiments and experiments to resolve the limitations, with domain metrics | Domain metrics on the hold-out: frauds caught and false alerts when analysts review 2% of transactions, share of fraud dollars caught, borderline-fraud recall, an illustrative cost, and the conformal review tier (approve / block / human review). | pages "Federated results" and "Uncertainty and review" |

## Literature to add

These sources support decisions that the final-phase evidence now rests on. Verify each
citation against the published version before use.

- He, H. and Garcia, E.A. (2009) Learning from imbalanced data. *IEEE TKDE*, 21(9). Metric choice at 3.5% prevalence.
- Chawla, N.V. et al. (2002) SMOTE. *JAIR*, 16; Han, H., Wang, W.-Y. and Mao, B.-H. (2005) Borderline-SMOTE. *ICIC*; He, H. et al. (2008) ADASYN. *IJCNN*. The over-samplers compared.
- Bolton, R.J. and Hand, D.J. (2002) Statistical fraud detection: a review. *Statistical Science*, 17(3). Fraud as anomaly: why outliers are kept.
- Liu, F.T., Ting, K.M. and Zhou, Z.-H. (2008) Isolation Forest. *ICDM*. The multivariate anomaly measure and unsupervised reference.
- Dal Pozzolo, A. et al. (2018) Credit card fraud detection: a realistic modeling and a novel learning strategy. *IEEE TNNLS*, 29(8). Concept drift and chronological evaluation.
- Bagdasaryan, E., Poursaeed, O. and Shmatikov, V. (2019) Differential privacy has disparate impact on model accuracy. *NeurIPS*. Why DP-SGD hurts the minority (fraud) class and motivates Component 1.
- Andrew, G. et al. (2021) Differentially private learning with adaptive clipping. *NeurIPS*. Related clipping-adaptation work to contrast with per-sample uncertainty-adaptive bounds.
- De, S. et al. (2022) Unlocking high-accuracy differentially private image classification through scale. *arXiv:2204.13650*. Parameter averaging of DP iterates (the EMA noise-removal step).
- Tibshirani, R.J. et al. (2019) Conformal prediction under covariate shift. *NeurIPS*. Coverage loss under drift, observed on the hold-out.
- Carlini, N. et al. (2022) Membership inference attacks from first principles. *IEEE S&P*. LiRA and TPR at low FPR.
- Beutel, D.J. et al. (2020) Flower: a friendly federated learning research framework. *arXiv:2007.14390*. The federated framework.
