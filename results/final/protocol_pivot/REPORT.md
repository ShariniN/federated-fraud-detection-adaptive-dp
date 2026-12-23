# Pivot study: report

Written 21 Dec 2026 after the screening and confirmation runs recorded in
[PROTOCOL.md](PROTOCOL.md). Tables come from [SCREENING.md](SCREENING.md) and
[CONFIRMATION.md](CONFIRMATION.md) (`selection.json`, `confirmation.json`).

## Answer

Uncertainty-adaptive clipping does **not** reliably catch more borderline fraud than standard
private federated averaging, even with its strength and clipping bound tuned on validation data.
Every outcome points the same way:

- **Pre-registered primary test (10 fresh seeds):** 4.6 more borderline frauds caught at 1,181
  alerts. Adaptive clipping was ahead in 7 seeds and behind in 2; p = 0.17. Not significant.
- **Same outcome on validation:** lower in 9 of 10 seeds (−7.9, p = 0.02), the opposite
  direction.
- **Screening:** predicted a loss at both privacy budgets.
- **Overall cost:** 9.3 fewer frauds caught in total at 1,181 alerts, and hold-out AP lower in 7
  of 10 seeds (−0.006).

At best it trades frauds that are easy to catch for a few borderline ones.

Together with the final four-arm comparison (`../protocol_delta1e-7/FINAL_REPORT.md`), neither
proposed component improves on DP-FedAvg in this setting. The study instead explains why. Each
reason below is backed by a measurement or a derivation.

## Why uncertainty-aware differential privacy does not help here

### 1. Per-sample clipping already scales each row by its uncertainty

For a two-class softmax with cross-entropy, the gradient with respect to the logits is p − e_y.
Its two components are −(1 − p_true) and +(1 − p_true). By the chain rule, every parameter's
per-sample gradient is that vector pushed back through the network:

    ‖∇θ ℓ_i‖ = u_i · k_i,   u_i = 1 − p_true (the LAC score),   k_i = ‖J_iᵀ (e_other − e_y)‖

So a row's gradient norm is its uncertainty score times a factor k_i that depends only on its
features and the network.

**Measured:** the log gradient norm correlates 0.986 with the log LAC score, on 20,000 training
rows (4,000 per bank) under the final A checkpoint (`experiments/pivot_mechanism.py`). The median
gradient norm is 22.8 for fraud rows and 0.005 for legitimate rows.

**Consequences:**
- **Uniform clipping already favours hard rows.** At C = 1, fraud rows are 4.4% of rows but carry
  67% of the clipped gradient signal.
- **The adaptive bound C·((1 − λ) + λu) rarely binds** at the default λ = 0.5. Confident rows
  already have gradients far below it.
- **At λ = 1 the uncertainty cancels out.** The bound is C·u and the norm is u·k, so a row is
  clipped when k > C (for u above the 0.1 floor). Clipping then depends on the feature factor,
  not on uncertainty.

So "uncertainty-adaptive" clipping cannot add much to what DP-SGD with cross-entropy already
does. The screening confirms this: no λ > 0 setting beat λ = 0 on validation.

### 2. Uncertainty-weighted aggregation measures fraud prevalence

- **The proposed statistic, mean LAC on all validation rows**, is dominated by fraud rows.
  - Bank 1 has 14.6% fraud and releases about 0.12; the others release 0.01–0.04.
  - Weighting by it cut bank 1's weight from 0.116 to 0.051, and that bank holds 49% of all
    training fraud.
  - The weighted arm was worse than DP-FedAvg in every seed of the final comparison.
- **The corrected statistic, LAC on legitimate rows only**, is 0.0011–0.0026 at every bank
  (`experiments/pivot_benign_weights.py`).
  - That is far below the 0.05 floor in the weighting formula and below the Laplace noise on the
    release.
  - The weights equal the size weights to three decimals, so the correction is a no-op.
- So on these data the statistic either encodes prevalence or carries nothing. This is why the
  corrected arms (C2/D2) were not run.

### 3. SMOTE's privacy guarantee is void for real frauds

In the SMOTE run, each real fraud shapes on average 14.4 synthetic rows. Under group privacy, the
reported ε = 0.93 becomes ε ≈ 14 with δ > 1 for a typical real fraud, which is no guarantee at
all ([SMOTE_PRIVACY.md](SMOTE_PRIVACY.md)). Saran and Görür (2026) state the same problem as
open. Any private alternative to SMOTE has to work inside the per-transaction bound, and
finding 1 shows that the clipping step already does the main thing such an alternative would
try to do.

## Screening (validation only; seeds 0–2)

| ε | C | λ | Validation AP | Borderline frauds at budget (of 566) |
|---|---|---|---|---|
| 3 | 1 | 0 | **0.4417** | **91.0** |
| 3 | 1 | 0.5 | 0.4378 | 82.7 |
| 3 | 1 | 1 | 0.4392 | 83.7 |
| 3 | 0.3 | 0 | 0.4365 | 83.0 |
| 3 | 0.3 | 0.5 | 0.4342 | 78.7 |
| 3 | 0.3 | 1 | 0.4347 | 80.0 |
| 3 | 0.1 | 0 | 0.4325 | 86.0 |
| 3 | 0.1 | 1 | 0.4328 | 74.0 |
| 1 | 1 | 0 | 0.4000 | 72.7 |
| 1 | 1 | 1 | 0.3902 | 61.3 |
| 1 | 0.3 | 0 | 0.4005 | 67.0 |
| 1 | 0.3 | 1 | 0.3972 | 61.3 |

**Selection, by the rule written beforehand:**
- At ε = 3: baseline C = 1; method C = 1, λ = 1; paired gain −7.3.
- At ε = 1: method C = 0.3, λ = 1; gain −11.3.
- The confirmation therefore ran at ε = 3.

Tightening the budget to ε = 1 costs about 0.04 AP and does not make adaptive clipping useful.

## Confirmation (hold-out; seeds 3–12; 72/72 verification checks)

| Outcome | DP-FedAvg (C 1) | Adaptive clipping (C 1, λ 1) | Difference | Wins/losses | Sign-flip p |
|---|---|---|---|---|---|
| **Borderline frauds at 1,181 alerts (primary, of 611)** | 58.3 | 62.9 | +4.6 | 7/2 | 0.17 |
| Hold-out AP | 0.4266 | 0.4205 | −0.0061 | 3/7 | 0.13 |
| All frauds at 1,181 alerts | 732.5 | 723.2 | −9.3 | 3/6 | 0.15 |
| F1 at validation-tuned threshold | 0.4355 | 0.4307 | −0.0048 | 3/7 | 0.17 |
| Borderline frauds at budget, validation | 83.7 | 75.8 | −7.9 | 1/9 | 0.02 |

The verification checked, for every run:
- the code and fold hashes;
- δ, C, λ, ε and 20 rounds;
- monitoring off;
- every bank's ε within its target;
- identical initial weights for both arms within a seed, and different weights across seeds;
- the alert budget of 1,181.

## Corrections to earlier claims

- **Borderline recall 0.236 against 0.166, "in every run"** (final comparison): that recall was
  measured at each arm's own threshold, and adaptive clipping's thresholds were lower. Part of
  the gain came from alerting more, not from ranking better.
- **"More borderline frauds in 5 of 6 paired runs"**: that set was defined by one of arm A's own
  models. With a reference model that is not a compared run and 10 fresh seeds, the effect is
  not significant, and it reverses on validation.

## Disclosures

- **The hypothesis came from this hold-out.** The borderline idea came from inspecting this
  hold-out in the final comparison. The confirmation reused the same hold-out rows, with fresh
  training seeds.
- **The reference model shares arm A's configuration.** It is A-configured (seed 99), not one of
  the compared runs, but it may share A's view of which rows are hard. That could favour A on
  validation, and the validation and hold-out results disagree.
- **Hold-out values were visible during screening.** Every run writes its hold-out AP to
  `summary.json`, and the queue log prints it. Four screening hold-out values were displayed
  during monitoring before the display was narrowed. Selection used validation only, by the
  written rule.
- **The earlier protocol now needs its archived code.** `experiments/run_queue.py` changed for
  this study, so the code hash is now `53aecfbb…`. To re-verify the earlier protocol, restore
  `../protocol_delta1e-7/training_code_488628dd.zip` first. The code of this study (hash `53aecfbb…`,
  also used by the federation-benefit and personalisation protocols) is archived here as
  `training_code_53aecfbb.zip`; `src/` changed again on 23 Dec 2026 for secure aggregation.
- **Nothing more will be run against this hold-out.** Any new attempt needs data this project
  has not used.

## Files

| File | Contents |
|---|---|
| `PROTOCOL.md`, `protocol.json` | Design and selection rule, recorded before the runs |
| `reference/` | The seed-99 reference model that defines the borderline set |
| `screening/`, `SCREENING.md`, `selection.json` | 30 new screening runs and the rule's selection |
| `confirmation/`, `CONFIRMATION.md`, `confirmation.json` | 20 confirmation runs, verification and the test |
| `SMOTE_PRIVACY.md` | The group-privacy argument |
| `experiments/pivot_eval.py`, `pivot_mechanism.py`, `pivot_benign_weights.py` | Scoring, mechanism analysis and weight analysis |
