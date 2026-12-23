# Secure aggregation: verification protocol

Recorded 23 Dec 2026, **before any run of this protocol**. The researcher approved adding secure
aggregation ("go ahead with secure aggregation", 23 Dec 2026). This is a verification of a
protocol property and its cost, not a test of a fraud-detection hypothesis.

## What is added

`src/federated/secure_aggregation.py`, wired into the Flower engine (`src/federated/flower_engine.py`):

1. **Key setup, once per run.** A Flower `query` round. Each bank generates an X25519 key pair,
   keeps the private key in its own node state, and returns its public key and its training-row
   count. Both are public. The server relays every public key to every bank.
2. **Each round, each bank:**
   - scales its weights by n_k / N;
   - clips each value to [−4, 4] and encodes it with 24-bit unbiased stochastic rounding;
   - adds one pairwise mask per other bank, modulo 2³².
   Masks come from ChaCha20 keyed by HKDF-SHA256 of the pair's shared secret, the run nonce, the
   round and the pair. ChaCha20 is a cryptographically secure generator, unlike Flower's
   built-in `numpy` `RandomState` masks.
3. **The server** adds the masked uploads modulo 2³². The masks cancel in the sum, and the server
   decodes it to the size-weighted average.

The training-time privacy mechanism (local DP-SGD, ε ≤ 3 at δ = 10⁻⁷ per bank) is unchanged.

## Claims to verify

| # | Claim | How it is checked |
|---|---|---|
| 1 | The server's decoded aggregate equals size-weighted FedAvg of the banks' updates, within the quantisation bound | In audit mode each bank writes its unmasked scaled update to its own diagnostics folder (never sent), and the server stores its decoded aggregate. Every round of every secure run: max \|server − Σ bank files\| ≤ 5 × 2 × 4 / (2²⁴ − 1) ≈ 2.4 × 10⁻⁶ |
| 2 | The server receives only masked uploads | Each reply carries one `uint32` vector and no model arrays; no value was clipped; the upload is the same size as a float32 model (4 bytes per parameter) |
| 3 | Differential privacy is unchanged | For each seed and bank, σ, sampling rate, steps and ε are identical between the plain and the secure run, and ε recomputed from them is at most 3 |
| 4 | Matched starting point | The initial weights' hash is identical between the plain and the secure run of a seed, and equal to the earlier final-comparison run of that seed |
| 5 | The frozen data are not touched | No run writes `holdout.json` or `local_eval.json`; every summary says `holdout_scored: false` |
| 6 | Cost | Key-setup time, mean seconds per round (secure against plain), bytes per upload |
| 7 | Model quality is not harmed | Descriptive only: final pooled-validation AP of secure and plain runs, beside the earlier final-comparison runs of the same seeds. DP noise and Poisson sampling draw fresh randomness, so runs are not expected to match exactly |

## Runs

| Item | Setting |
|---|---|
| Arms | `plain` (size-weighted FedAvg) and `secure` (secure aggregation with audit files) |
| Seeds | 0, 1, 2 |
| Configuration | Arm A of the final comparison: 480 features, C = 1, δ = 10⁻⁷, ε ≤ 3 per bank, 20 rounds, federated evaluation off |
| Data used | Each bank's training fold (training) and the pooled validation folds (monitoring) only |
| Data never used | The chronological hold-out is never loaded (`EvalData(..., holdout=False)`), and no bank's test or calibration fold is read |
| Runner | `experiments/secure_aggregation_check.py`. It is a new script, not a wrapper of a guarded one: it uses the engine's hold-out-free path |
| Cost | 6 Flower runs of about 7 minutes; about 15 minutes with three in parallel |

## What would count as failure

Any round where claim 1 fails, any clipped value, any difference in per-bank (σ, q, steps, ε), or
any hold-out or test-fold output. Each would be reported and the implementation fixed. Claim 7 is
descriptive and cannot fail.

## Limits, stated in advance

- **Honest-but-curious server and banks.** Public keys are relayed without authentication, so a
  malicious server could substitute keys and read updates.
- **No dropout recovery.** Every bank must answer every round, or the round fails.
- **Collusion.** One bank's update stays hidden from the server colluding with up to three of the
  other four banks. With all four, the remaining update follows from the sum.
- **Metadata in clear.** n, σ, q, steps, ε and wall time still travel unprotected.
- **Size weighting only.** Uncertainty weighting, median and trimmed mean are refused.
- **What it protects.** Secure aggregation protects bank-level information that record-level DP
  does not cover, such as one bank's update revealing its fraud mix. It does not change ε.
- **A research implementation**, without the engineering a deployment would need.

## Erratum, added after the runs (23 Dec 2026)

The "Data never used" row above overstates the case. The hold-out loader was never called, and no
model was scored on test or calibration rows. However, the bank loader reads the label files of
all four folds into memory and memory-maps their features, so test and calibration labels were
loaded, although nothing used them. A per-bank field `secagg-clipped` (a count of clipped values,
0 throughout) is also sent in clear; the limits section omitted it.
