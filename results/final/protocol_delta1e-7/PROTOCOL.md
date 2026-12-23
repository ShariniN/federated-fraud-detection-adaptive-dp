# Final four-arm comparison: protocol

Recorded 6 Dec 2026, 11:10, **before any run of this protocol started**. The machine-readable
copy is `protocol.json`. Results of this protocol are stored only under this folder, apart from
earlier protocols (see `../federated/dataset_selection/ERRATUM.md`).

**Do not edit `src/`, `experiments/_common.py`, `experiments/run_flower.py`,
`experiments/run_queue.py` or `experiments/configs/` until the 12 runs finish.** Every run
records a SHA-256 of those 55 files. Verification requires all 12 runs to match
`488628dd02e9dfbde1913b1ede886f9d8418c7e783de4c12850043b45ab8c7a3`.

## Design

| Item | Setting |
|---|---|
| Data | `data/final/full`: 480 scaled features, chronological split. Fold hash `cfc932094e5b6cf76907c6e225d74185fe03b35f2fcf60bee7f9553688cf8fc0` (same banks and folds for every run) |
| Banks | 5 simulated banks; 70/10/5/15% train/validation/calibration/test roles within the earlier 90% |
| Hold-out | latest 10%: 59,054 transactions, 2,213 frauds |
| Arms | A `baseline_dp_fedavg`: uniform clipping, size-weighted FedAvg |
| | B `component1_only`: adaptive clipping (λ = 0.5, minimum scale 0.1), size-weighted |
| | C `component2_only`: uniform clipping, uncertainty weighting (marginal LAC statistic, u_floor 0.05) |
| | D `full_system`: adaptive clipping (λ = 0.5) and uncertainty weighting |
| Seeds | 0, 1, 2. The seed sets the initial weights, which are identical across arms within a seed; each run records `initial_sha256` |
| Training | 20 rounds × 1 local epoch, Poisson batches of expected size 1,024, Adam 10⁻³, FraudMLP 480→32→16→2 |
| Engine | Flower 1.30 (`run_simulation`, Ray backend, 1 client actor), `experiments/run_queue.py --plan final4` |
| Clipping bound | C = 1.0 (selected earlier on validation data) |
| Privacy target | ε = 3 per bank for training transactions at a common δ = 10⁻⁷ (≤ 1/(10·n) for every bank) |
| Federated monitoring | **disabled**: the server sends no evaluation messages |

Per-bank noise, solved before training (budget-first, RDP):

| Bank | Training rows | Sampling rate q | DP-SGD steps | σ at δ = 10⁻⁷ | 1/(10n) |
|---|---|---|---|---|---|
| 0 | 11,048 | 0.0909 | 220 | 2.6465 | 9.05×10⁻⁶ |
| 1 | 43,314 | 0.0233 | 860 | 1.4746 | 2.31×10⁻⁶ |
| 2 | 29,444 | 0.0345 | 580 | 1.7285 | 3.40×10⁻⁶ |
| 3 | 10,395 | 0.0909 | 220 | 2.6465 | 9.62×10⁻⁶ |
| 4 | 277,839 | 0.0037 | 5,440 | 0.8667 | 3.60×10⁻⁷ |

## What each bank releases, by data role

| Data role | Released to the server | Guarantee |
|---|---|---|
| Training transactions | Model weights after local DP-SGD, plus accounting metadata (n, σ, q, steps, ε, round, wall time) | (ε ≤ 3, δ = 10⁻⁷)-DP per bank; add/remove adjacency of one transformed transaction; Opacus RDP accountant over all rounds |
| Validation transactions, arms C and D | One Laplace-noised mean LAC score per round (ε_u = 0.05) | Pure ε-DP, ε_u total = 20 × 0.05 = 1.0; replacement adjacency with the validation size m treated as public |
| Validation transactions, arms A and B | Nothing | Not released |
| Calibration and test transactions | Nothing | Not released |

The two guarantees cover different transactions under different neighbouring relations and are
reported separately, not combined into one number. They are per transaction, not per customer: a
customer may have many transactions, possibly at several banks.

### Outside the guarantees (offline research evaluator)

In this simulation the server process also acts as the offline research evaluator. It reads every
bank's validation fold (per-round pooled monitoring, F1 thresholds), every bank's test fold
(`local_eval.json`) and the hold-out (`holdout.json`, `summary.json`). These outputs are research
artefacts, not messages from banks, and they are not covered by any guarantee. The shared
preprocessing (imputer, frequency maps, Yeo-Johnson, scaler) was fitted centrally on all banks'
training rows before the federation, and every guarantee is conditional on it.

## Outcomes and analysis (fixed before training)

- **Primary outcome:** paired chronological hold-out average precision.
- **Secondary outcomes:**
  - F1 at the threshold that maximises F1 on the pooled validation folds;
  - frauds caught at exactly 1,181 alerts (the top ⌊0.02 × 59,054⌋ scores; ties keep
    transaction order).
- **Confirmatory comparisons:** D vs A (primary hypothesis) and B vs A (RQ3), on hold-out AP.
  Each uses an exact two-sided paired sign-flip test over seeds 0-2, Holm-adjusted over the two.
  **With 3 pairs the smallest attainable two-sided p is 0.25, so no comparison can be
  statistically significant at 0.05.** Results are therefore reported descriptively:
  - per-seed paired differences, wins and losses, and mean differences;
  - a transaction-level bootstrap interval, which reflects test-set sampling only (not
    training-seed variance) and is not a significance test.
- C vs A is exploratory.

## Verification criteria (all must hold before reporting)

1. 12 runs (4 arms × 3 seeds), each with `summary.json`, `privacy.json` (ledger version 2) and a
   finite `global_model.npz` of shapes 480×32, 32, 32×16, 16, 16×2, 2.
2. Re-scoring each checkpoint on the hold-out reproduces `summary.json`'s AP to 10⁻¹⁰.
3. Every run records the code and fold hashes above, δ = 10⁻⁷, C = 1, 20 rounds, and
   `federated_eval: false`. `federated_eval` is empty in every round of every `history.json`.
4. For every bank, ε recomputed from (σ, q, steps) at δ = 10⁻⁷ equals the recorded ε and is
   ≤ 3; steps = ⌈n/1024⌉ × 20; σ equals the table above.
5. `initial_sha256` is identical across the four arms within each seed and differs between seeds.
6. Recorded training-reply fields are exactly the allow-list. `uncertainty` appears in every
   round for C and D and never for A and B. ε_u total = 1.0 for C and D, 0 for A and B.

## Engine check before the comparison

A 3-round run of arm D (seed 0) through Flower and through the in-process engine
(`engine_check/`, outside `federated/`). Required: identical per-bank (σ, q, steps, ε) and
ε_u total = 3 × 0.05 = 0.15 in both. Hold-out AP is reported but cannot be equal, because DP
noise uses fresh randomness.
