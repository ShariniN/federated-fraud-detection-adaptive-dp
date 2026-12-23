# Final four-arm comparison: report

> **Follow-up, 21 Dec 2026:** a pre-registered pivot study tested adaptive clipping on borderline
> fraud, with its settings tuned on validation and 10 fresh seeds. It found no significant
> effect (p = 0.17), and it explains why neither component helps. See
> [`../protocol_pivot/REPORT.md`](../protocol_pivot/REPORT.md). That study changed
> `experiments/run_queue.py`, so to re-verify these 12 runs, restore `training_code_488628dd.zip`
> from this folder first.

Written 6 Dec 2026 after the 12 runs, their verification and the hold-out evaluation. The design
was fixed in [PROTOCOL.md](PROTOCOL.md) before training. Every number below comes from
[RESULTS_TABLES.md](RESULTS_TABLES.md), `evaluation/` or `VERIFICATION.json` in this folder,
unless it names another file.

## Answer

None of the three variants reliably beats standard private federated averaging (DP-FedAvg, arm A)
at a training budget of ε ≤ 3 (δ = 10⁻⁷) per bank.

- **D, both components** (the primary hypothesis). Hold-out AP is +0.0036 higher than A on
  average. The gain comes almost entirely from seed 2 (+0.0108); seeds 0 and 1 are ties (−0.0002
  and +0.0003). The paired differences have a standard deviation of 0.0062, which is larger than
  their mean.
- **B, adaptive clipping alone** (RQ3). AP, F1 and frauds caught are all level with A. AP is
  −0.0004 on average, winning in 2 seeds and losing in 1.
- **C, uncertainty weighting alone** (exploratory). Lower than A in all three seeds on all three
  pre-declared outcomes: AP −0.0073, F1 −0.0105 and 13 fewer frauds in 1,181 alerts. The three
  outcomes come from the same score ranking, so these are not nine independent losses.

The protocol allows 3 seeds, and with 3 seeds the smallest attainable two-sided sign-flip p is
0.25. No comparison could reach significance, and none did: the Holm-adjusted p is 1.00 for both
D vs A and B vs A. The results are reported descriptively.

## What was run

Four arms on the same five simulated banks and the same folds:

- **A** `baseline_dp_fedavg`: DP-FedAvg.
- **B** `component1_only`: uncertainty-adaptive clipping, λ = 0.5.
- **C** `component2_only`: uncertainty-weighted aggregation.
- **D** `full_system`: both components.

Shared settings:

- The data are the 480 scaled features of `data/final/full`. The fold hash `cfc93209…` is
  identical for every run.
- Each seed (0, 1, 2) fixes the initial weights, which are identical across the four arms
  within that seed.
- Each run trains for 20 rounds through Flower 1.30's simulation engine.
- The clipping bound is C = 1.
- Per-bank noise is calibrated for ε ≤ 3 at δ = 10⁻⁷.
- Federated monitoring is disabled: the server sends no evaluation messages to banks.

The test set is the chronological hold-out, the latest 10% of transactions: 59,054 rows with
2,213 frauds.

## Verification

| Check | Result | Source |
|---|---|---|
| All 12 runs completed | 12/12, each on its first attempt, 12:29 to 13:48 on 6 Dec 2026, "failures: none" | `results/final/logs/queue_final4.log` |
| Checkpoints, ledgers, hashes and reply fields (all six protocol criteria) | 185/185 checks pass | `VERIFICATION.json`, `verification.log` |
| Re-scoring each checkpoint on the hold-out reproduces the stored AP | to 10⁻¹⁰, 12/12 | same |
| Code hash identical for all 12 runs and equal to the protocol hash | `488628dd…` | same |
| Flower vs in-process engine, arm D, 3 rounds | 17/17 checks pass | `engine_check/ENGINE_CHECK.json` |
| Real Flower training and evaluation replies, with and without the uncertainty release | unit tests pass | `tests/test_flower_replies.py` |

The engine check verifies **privacy accounting only**. Both engines give identical σ, sampling
rate, step count and ε for every bank, and an uncertainty-release total of 0.15. It does not show
that the two engines train equivalent models. After 3 rounds, hold-out AP was 0.3771 under Flower
and 0.3663 in-process. DP noise and Poisson sampling draw fresh randomness in each run, and that
gap of 0.011 is larger than any difference between arms reported below.

## Results on the pre-declared outcomes

Mean ± sd over seeds 0 to 2. The alert budget is exactly 1,181, the top ⌊0.02 × 59,054⌋ scores.

| Arm | Hold-out AP (primary) | F1 at the validation-tuned threshold | Frauds in 1,181 alerts | False alerts |
|---|---|---|---|---|
| A DP-FedAvg | 0.4233 ± 0.0084 | 0.4313 ± 0.0125 | 728.7 ± 26.0 | 452.3 |
| B adaptive clipping | 0.4229 ± 0.0063 | 0.4314 ± 0.0124 | 735.0 ± 4.4 | 446.0 |
| C uncertainty weighting | 0.4160 ± 0.0124 | 0.4208 ± 0.0148 | 715.3 ± 22.2 | 465.7 |
| D both components | 0.4269 ± 0.0080 | 0.4353 ± 0.0102 | 731.7 ± 20.5 | 449.3 |

Paired with A, using the same seed, banks and folds:

| Arm | Role | AP per seed (0, 1, 2) | Mean AP | SD of AP differences | F1 mean | Frauds per seed | Sign-flip p (AP) | Holm p |
|---|---|---|---|---|---|---|---|---|
| D | primary, confirmatory | −0.0002, +0.0003, +0.0108 | +0.0036 | 0.0062 | +0.0040 | −11, +5, +15 | 0.50 | 1.00 |
| B | RQ3, confirmatory | −0.0167, +0.0061, +0.0093 | −0.0004 | 0.0141 | +0.0002 | −25, +35, +9 | 1.00 | 1.00 |
| C | exploratory | −0.0027, −0.0094, −0.0099 | −0.0073 | 0.0040 | −0.0105 | −16, −8, −16 | 0.25 | — |

C is the only arm whose mean AP shift is larger than the spread of its paired differences.

There is also a transaction-level bootstrap 95% interval for the seed-averaged AP difference:

- D: [−0.0003, +0.0076]
- B: [−0.0055, +0.0045]
- C: [−0.0118, −0.0033]

This interval reflects test-set sampling only. It ignores training-seed variance, which is the
larger source of variation here, so it is not a significance test. C's interval excluding zero
does **not** make C "significantly worse".

## Conclusions

1. **The primary hypothesis (D improves on A) is not supported at this scale.** D's mean
   advantage is smaller than the spread of its paired differences and rests on one seed. The
   result fits both "no effect" and "a small effect that 3 seeds cannot resolve".
2. **Adaptive clipping alone (RQ3) changes none of the pre-declared outcomes.** B differs from A
   by under 0.001 in mean AP and F1, and by 6 frauds out of 1,181 alerts. B's frauds caught
   vary less across seeds (sd 4.4 against 26.0), which is three observations, not a finding.
3. **Uncertainty weighting as proposed is the only consistent signal, and it points the wrong
   way.** C trails A in every seed. The bank weights in `RESULTS_TABLES.md` show what the
   weighting does, though the runs do not establish that this causes the loss:
   - Bank 1 holds 6,329 of the 12,915 training frauds (49%). Its fraud prevalence is 14.6%,
     about six times that of any other bank (0.7% to 2.3%).
   - Fraud rows carry high non-conformity (LAC) scores. Bank 1's released mean is 0.116 to 0.119,
     roughly 3 to 7 times the other banks' (0.017 to 0.042). Among the other four banks the
     released value does not follow prevalence: bank 3, at 0.7%, releases more than banks 2
     and 4.
   - In every C and D run, uncertainty weighting therefore cuts bank 1's aggregation weight from
     0.116 (size-based) to about 0.051. Most of that weight moves to bank 4 (0.747 to 0.798).
   - Down-weighting bank 1 did not lower the global model's AP on bank 1's own test fold
     (A 0.6764, C 0.6766). These runs do not locate where the hold-out loss comes from.
4. **D does not show C's loss.** D applies the same weighting as C but does not trail A. D beats
   C in all three seeds (+0.0025, +0.0097, +0.0207 AP). Three seeds cannot test an interaction
   between the components, and the runs do not explain the difference.

## Exploratory observations (not pre-declared)

These metrics were computed by the evaluation script but are not outcomes in `PROTOCOL.md`. They
are hypotheses for further work, not conclusions.

- **How much adaptive clipping actually acts.** Component 1 works in the intended direction, but
  weakly. These figures come from the bank-side diagnostics (`bank_diagnostics/`, written
  locally, never sent), and the per-seed values are in `RESULTS_TABLES.md`.
  - Within B's own batches, fraud rows carry 0.398 to 0.399 of the clipped gradient signal.
  - Clipping the same batches uniformly would give them 0.373 to 0.380, in every seed.
  - The adaptive bound changes 9.2% to 9.6% of rows.

  A shift of about 2 percentage points in signal share fits the absence of any measurable change
  in outcomes.
- **Borderline-fraud recall.** B 0.236, D 0.203, C 0.207, A 0.166. B beats A in all three seeds
  (p = 0.25).
  - The borderline set is the 6,030 hold-out rows (676 frauds) whose score from **A, seed 0**
    lies within 0.0087 of that model's validation threshold.
  - The set is defined by one of A's own models, so the comparison is not neutral between arms.
    It should not be reported as evidence for Component 1 without a reference-free definition.
- **ROC-AUC.** C has the highest ROC-AUC (0.851, against 0.843 for A) but the lowest AP. C ranks
  the whole hold-out slightly better and the top of the ranking, where analysts work, slightly
  worse.
- **Per-bank test AP.** Bank 3's AP is lower under C and D (0.338 and 0.317, against 0.361 for A).
  Bank 3's test fold has 13 frauds (`data/final/full/meta.json`), so these values are too unstable
  to interpret.
- **Fraud-dollar share caught in 1,181 alerts.** 18.1% to 18.8% for every arm.
- **Noise removal by averaging (EMA of global models).** Every run saved EMA checkpoints for
  β = 0.5, 0.8 and 0.9 and recorded their validation AP each round.
  - After round 20, β = 0.5 beats the last model in 4 of 12 runs; β = 0.8 and β = 0.9 beat it in
    none.
  - No β was selected, and no EMA model has been scored on the hold-out.

## Privacy, as measured

Every run's ledger (version 2) reports two guarantees. They cover different transactions and are
not combined into one number.

| Data | Arms | Guarantee |
|---|---|---|
| Training transactions | all four | ε = 2.9946 at δ = 10⁻⁷ (maximum over banks), recomputed from σ, sampling rate and steps for every bank of every run |
| Validation transactions | C and D | ε = 1.0 in total, pure ε-DP over 20 releases |
| Validation transactions | A and B | nothing released |

Every guarantee is per transaction and conditional on preprocessing that was fitted centrally.
The offline research evaluator reads every bank's validation and test folds and the hold-out, and
none of that is covered. See [PROTOCOL.md](PROTOCOL.md) for the full scope.

The privacy cost of C and D is therefore an extra release of validation data for, at best, no
measured gain.

## Connection to the viva feedback

Status key:

- **Measured** means the 12 runs in this folder answer the item.
- **Partial** means some evidence exists, but only from a single seed, a single model or an
  unreported run.
- **Not produced** means no results file exists.

The claims in `docs/SUPERVISOR_FEEDBACK.md` were checked against the files on disk and **not
taken on trust**.

**Correction, 8 Dec 2026.** The first version of this section checked only `results/final/`.
It missed two earlier stages:
- the revised stage, `results/revised/` (`VERIFIED_RESULTS.md`, `feedback/FEEDBACK_TABLES.md`,
  `conformal/`);
- the attack study, `results/attacks/`.

Both use the 72-component pipeline. The rows below now include them. Where a row says "revised
stage", the evidence comes from centralised training on a development window, not from the
final federated runs.

| Midpoint comment | Status | Evidence on disk |
|---|---|---|
| Update the literature review | Not produced | The review is the author's. `docs/SUPERVISOR_FEEDBACK.md` lists sources to verify. This report adds one finding for it: uncertainty-weighted aggregation using a non-conformity mean penalises the high-prevalence bank |
| ETL with visualisation | Produced; not re-examined here | `results/final/eda/`: 9 figures, `findings.md`, `eda_summary.json` |
| Justify anomalies using the literature | Partial | `eda_outliers.png` measures outliers. The outlier-removal ablation was never run |
| Experiment with all candidate models; at least 3 detection models | Measured (revised stage) | Logistic regression, FraudMLP and Tabular ResNet, with and without DP, 3 seeds, across up to 10 pipeline variants (`results/revised/feedback/`). Under DP on the 72-component pipeline, FraudMLP leads (0.325 vs 0.306 and 0.284 AP). On 480 features, logistic regression matches it (0.365 vs 0.361). The federation uses FraudMLP only. No tree model was run |
| Imbalance by synthesis, then overfitting | Partial | Revised stage: SMOTE, Borderline-SMOTE and ADASYN against no resampling, 3 seeds (+0.007, −0.003, +0.008 AP). Final phase: class weighting and under-sampling, 1 seed. Overfitting to the synthetic rows is not reported. Any ε from a SMOTE run is **not** a per-transaction guarantee, because one real fraud shapes many synthetic rows |
| Imbalance technique as the novelty (Component 1) | Measured | Arm B: no change on AP, F1 or frauds caught. The λ dose-response was not run |
| Framework or pipeline? | Measured | All 12 runs use the Flower ServerApp, ClientApp and strategy. The reply tests and the engine check (accounting only) cover the framework |
| Common evaluation metrics | Measured | AP, F1, precision, recall, ROC-AUC and recall at 1% FPR for every run |
| Detection model, noise addition, noise removal | Partial | Noise addition: 5 single-seed centralised runs (Gaussian, Laplace and uniform noise, clipping only, no DP). Only the Gaussian run has an ε. Noise removal: EMA checkpoints and their validation AP exist for all 12 runs, but there was no β selection and no hold-out score; on validation, the EMA does not beat the last model on average. Outlier removal was not run |
| Finalize the dataset | Measured | Representation chosen on validation AP (`../federated/dataset_selection/`, with `ERRATUM.md`). The final comparison fixes 480 features and records a hash of every fold |
| Internal detection model with novelty | Measured | D vs A: no reliable gain (see Conclusions) |
| Noise experiments and domain metrics | Partial | Final phase: fixed budget (training ε ≈ 3 per bank), reporting frauds and false alerts at 1,181 alerts. Earlier stages, on 72 components: a centralised ε sweep (AP 0.396 without DP, then 0.381, 0.371 and 0.349 at ε = 8, 3 and 1; 1 seed); membership-inference attacks, which stayed near chance (AUC ≤ 0.52) even without DP (`results/attacks/`); and a conformal review tier (`results/revised/conformal/`). None of these has been repeated on the final pipeline |

## Unverified claims and blockers

**Blockers for the claims as currently written:**

1. **Only FraudMLP was run in the federation.** Three models were compared in centralised
   training in the revised stage, which meets the midpoint requirement there. On 480 features,
   logistic regression matched FraudMLP under DP (0.365 vs 0.361 AP). So the federated result
   may not carry over to other models.
2. **Three seeds cannot confirm any comparison.**
   - Holm over the two confirmatory tests needs a raw p ≤ 0.025.
   - With n seeds the smallest two-sided sign-flip p is 2^(1−n), so 2^(1−n) ≤ 0.025 requires
     n ≥ 7.
   - So at least 7 matched seeds are needed, all with differences in the same direction.
   - Until then, "D improves on A" cannot be stated.
3. **`docs/SUPERVISOR_FEEDBACK.md` points to the wrong places, and some of its claims are
   unsupported.**
   - It cites `results/final/` and dashboard pages for evidence that is actually in
     `results/revised/` or `results/attacks/`: Tabular ResNet, Borderline-SMOTE, ADASYN, the
     conformal tier and the attacks.
   - These have no results anywhere:
     - gradient-boosted-tree and Isolation Forest detectors (Isolation Forest appears only as an
       outlier measure in the EDA);
     - overfitting curves as figures;
     - the outlier-removal ablation;
     - the λ dose-response;
     - the corrected weighting C2/D2;
     - `results/final/RESULTS.md`.
   - The EMA was recorded on validation only.

   The file should be corrected before submission so that every row matches the table above.

**Limits on what the 12 runs show:**

4. **The guarantees are per transaction, not per customer.** 61% of pre-hold-out rows belong to
   customers whose transactions sit in two or more banks, and one customer has up to 267 training
   rows (`docs/CLAUDE_REVIEW.md`, S4 and P5).
5. **The preprocessing fit is centralised**, and every guarantee is conditional on it.
6. **The offline evaluator reads every bank's folds.** It produces research artefacts that no
   guarantee covers.
7. **The hold-out was inspected during the midpoint study.** Every choice in this protocol was
   made on validation data, but a later time window would give a cleaner test.
8. **Within-period folds share customers.** 81% of validation frauds share an approximate customer
   key with a training row, against 24% in the hold-out (`docs/CLAUDE_REVIEW.md`, S3). The
   hold-out, the only outcome reported here, is mostly new customers.
9. **The selection-stage runs disclosed more than their ledgers state.**
   - All six representation-selection runs sent validation fraud counts.
   - Seed 0 of both PCA runs sent training diagnostics.
   - They used ledger version 1 at δ = 10⁻⁵.

   See `../federated/dataset_selection/ERRATUM.md`. The final comparison does not reuse their
   models, only the representation choice.
10. **The engine check covers accounting, not model equivalence.** See Verification.
11. **The borderline-fraud metric depends on A, seed 0** (see Exploratory observations).
12. **Reproducibility details:**
    - The DP noise uses ordinary pseudo-random generators, which is adequate for research but not
      for deployment.
    - `flower_app/pyproject.toml` hard-codes `project-root` to this machine's path.

## Files

| File | Contents |
|---|---|
| `PROTOCOL.md`, `protocol.json` | Design, privacy scope and verification criteria, recorded before training |
| `federated/<arm>/seed_<s>/` | Checkpoint, summary, privacy ledger, round history and bank-side diagnostics |
| `VERIFICATION.json`, `verification.log` | The 185 checks |
| `engine_check/ENGINE_CHECK.json` | The Flower vs in-process accounting check |
| `evaluation/` | Hold-out operating points, per-bank AP, paired statistics, bootstrap intervals |
| `RESULTS_TABLES.md` | Every table above, generated by `experiments/final_protocol_tables.py` |
