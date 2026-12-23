# Federation benefit: protocol

Recorded 23 Dec 2026, **before any run of this protocol**. Status: awaiting the researcher's
approval; nothing has been run. The protocol is frozen once the first run starts.

## Question

Does a small bank get a better fraud detector by joining the private federation than it can
build alone? "Alone" means the best the bank could do with its own data, **without** privacy
noise, because a bank that releases nothing needs none.

The scope is part of the claim: five simulated banks that share the same kind of customers
(rows are dealt to banks at random within each class; see "Threats").

## Arms

All models are scored per bank. A seed fixes the initial weights of every neural model.

| Arm | What it is |
|---|---|
| FED | The existing DP-FedAvg global model: 480 features, C = 1, ε ≤ 3 at δ = 10⁻⁷ per bank, 20 rounds, Flower. No retraining. Seeds 0–2 from `../protocol_delta1e-7/federated/baseline_dp_fedavg`; seeds 3–12 from `../protocol_pivot/confirmation/A_C1_lam0_eps3` |
| LOCAL-NP | The bank alone, no clipping and no noise. The better, on validation, of a tuned FraudMLP and a gradient-boosted tree model |
| LOCAL-DP | The bank alone with DP-SGD at ε = 3, δ = 10⁻⁷, C = 1 (FraudMLP or logistic regression, tuned) |
| LOCAL-DP-same | The bank alone with exactly its federated client's schedule (FraudMLP, 20 epochs, batch 1024, learning rate 10⁻³): the same σ, sampling rate, steps and ε as in FED |
| BIG-DP | Bank 4's LOCAL-DP-same model, scored at the small banks: what a small bank would get if the largest bank simply released its own private model |

**Grids, fixed now:**

- **LOCAL-NP, FraudMLP:** batch ∈ {64, 256, 1024} × learning rate ∈ {10⁻³, 3×10⁻³} × weight decay
  ∈ {0, 10⁻⁴} × class weighting ∈ {off, on}; up to 60 epochs, stopping when validation AP has not
  improved for 5 epochs.
- **LOCAL-NP, trees:** scikit-learn `HistGradientBoostingClassifier` with early stopping on an
  internal split of the training fold; (learning rate, leaves) ∈ {(0.1, 31), (0.05, 15)}.
- **LOCAL-DP:** model ∈ {FraudMLP, logistic regression} × batch ∈ {256, 1024} × epochs ∈
  {5, 10, 20} × learning rate ∈ {10⁻³, 3×10⁻³}. The noise multiplier is re-solved for ε = 3 at
  each schedule.

**Selection:** on seeds 0–2, one configuration per arm is chosen for all three small banks
together: the one with the highest fraud-weighted mean validation AP across them. Bank 3 has 9
validation frauds, so per-bank selection would be noise. That configuration is then fixed for
seeds 3–12. Banks 1 and 4 use the small banks' selected LOCAL-NP configuration, plus
LOCAL-DP-same.

FED had less tuning than the local arms: only the clipping bound and the feature representation,
chosen on pooled validation data with two seeds.

## Outcomes

- **Small banks**, fixed by size: banks 0, 2 and 3. Each has under 10% of the federation's
  training rows and under 500 training frauds (256, 473 and 76).
- **Evaluation rows:** each bank's test and calibration folds together. No arm uses either fold
  for training or selection. Frauds at the small banks: 56, 113 and 19.
- **Measure:** the fraud-weighted mean, over the three small banks, of the difference in average
  precision (AP).

**Primary, confirmatory:**

- **H2 (the headline):** FED − LOCAL-NP > 0. It counts as positive only if all three hold:
  1. the mean gain over seeds 3–12 is at least **0.03 AP**;
  2. the exact two-sided paired sign-flip test over the 10 seeds gives p ≤ 0.05 (smallest
     attainable p: 0.002);
  3. a 95% bootstrap interval over evaluation rows, stratified by bank and class and nested
     over seeds, excludes zero.
- **H1 (reported, not a fallback):** FED − LOCAL-DP > 0, by the same three conditions. H1
  without H2 is a **null result for the headline**. It would mean the federation helps only a
  bank that has to train privately anyway.

**Secondary, descriptive, reported whatever happens:**

- the same differences at each of the five banks;
- FED − BIG-DP at the small banks: does federation add anything over the largest bank's own
  private model?
- **Size sweep:** bank 4's training fold subsampled to 10,000, 30,000 and 100,000 rows; each
  local arm trained on the subsample and scored on bank 4's evaluation rows (1,630 frauds)
  against FED. This gives the bank size at which training alone catches up.
- frauds in the top 2% of each bank's evaluation rows;
- the test fold alone;
- evaluation rows whose approximate customer key (card1 | addr1 | day − D1) appears in no other
  bank's training fold.

**Predictions, written before running:**

- FED beats LOCAL-DP at the small banks by a wide margin. A small bank alone has heavy noise and
  few frauds per batch.
- FED against LOCAL-NP at the small banks is uncertain.
- At banks 1 and 4, LOCAL-NP is expected to beat FED: non-private trees scored 0.542 against
  0.464 for the non-private neural network in a centralised check.
- FED is expected to be close to BIG-DP, because bank 4 carries 75% of the aggregation weight.

## Data roles

| Fold | Use |
|---|---|
| Training | Training |
| Validation | Early stopping and grid selection (seeds 0–2), and nothing else |
| Test and calibration | Read once, by the confirmatory analysis on seeds 3–12 |
| Chronological hold-out | **Never opened.** It is frozen. The script `experiments/federation_benefit.py` does not import the hold-out loader, and a check confirms it |

During selection the script computes and prints validation metrics only.

## Privacy

- **LOCAL-DP, LOCAL-DP-same, BIG-DP:** (ε ≤ 3, δ = 10⁻⁷) per training transaction, add/remove
  adjacency, Poisson sampling, RDP accounting.
- **LOCAL-NP:** no guarantee, and none is needed while the bank releases nothing.
- **FED:** as recorded in each run's `privacy.json`. Under H2 the small bank spends ε ≤ 3 per
  transaction (not per customer) to obtain the gain.
- Hyperparameter selection on validation folds is outside every accountant, in every arm.

## Verification before results are read

1. Every DP run: ε recomputed from (σ, sampling rate, steps) is at most 3 at δ = 10⁻⁷; C = 1.
2. Each neural local run starts from the weights whose hash equals `initial_sha256` of FED run s.
3. The fold hash equals `cfc93209…`; the code hash of this protocol is recorded. FED seeds 0–2
   and 3–12 carry different code hashes (`488628dd…`, `53aecfbb…`) with identical training
   settings; this is disclosed.
4. Re-scoring each FED checkpoint on each bank's test fold reproduces its stored
   `local_eval.json` AP.
5. No hold-out file is opened.
6. Every arm, bank and confirmation seed is complete. A missing cell stays empty and is
   explained.

## Cost

No federated training. About 3 to 4 hours of wall time on the laptop with three parallel
workers; bank 4's private runs dominate (about 5 minutes each).

## Threats to validity

- **The partition favours federation.** Banks share the distribution of features given the
  label by construction. With real, differing banks the gain could be smaller. A replicate on
  banks that differ (for example split by product type) needs new federated runs and is **not**
  part of this protocol; it would be a separate, approved protocol.
- **Customers span banks.** 61% of rows belong to customers with rows in two or more banks, so
  FED trains on other rows of the test customers. Real banks mostly hold their own customers.
  The customer-key analysis addresses this only weakly, because few frauds remain.
- **The mechanism of H1 is already published** (averaging reduces DP noise; local training wins
  through heterogeneity; reported by the critic from Liu et al., arXiv 2206.07902, not yet
  verified in the knowledge base). The new parts are H2, the size at which training alone
  catches up, and the BIG-DP control.
- **Preprocessing was fitted centrally** on all banks' training rows. A bank truly alone would
  fit its own. This favours the local arms.
- **Few frauds at small banks.** The row-level interval is included for that reason; bank 3
  contributes 19 frauds.
- **Same period.** Evaluation rows come from the training period. Nothing is claimed about
  later data.
- **Evaluation rows are not untouched.** FED test-fold AP is stored for every seed and was
  displayed for seeds 0–2. No local model has been scored on them. The grids above were written
  knowing FED's stored scores, which is why they are fixed here.
- One dataset and one simulated partition.

## What will not be done after results are seen

No change to the small-bank definition, the grids, the minimum gain, the evaluation rows or the
tests. No extra arm added to rescue a result. No scoring of the hold-out.
