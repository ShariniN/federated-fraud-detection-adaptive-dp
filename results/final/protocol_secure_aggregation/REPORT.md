# Secure aggregation: report

Written 23 Dec 2026 after the runs and the checks in [PROTOCOL.md](PROTOCOL.md), which was recorded
before any run. Numbers come from [RESULTS.md](RESULTS.md), `results.json` and `VERIFICATION.json`.

## Answer

**Secure aggregation works in the federation and passes every check: 65 of 65.**

- **Correctness.** In every one of the 60 rounds of the three secure runs, the server's decoded
  aggregate equalled the size-weighted average of the banks' unmasked updates. The largest
  difference was 1.9 × 10⁻⁶, inside the proven quantisation bound of 2.4 × 10⁻⁶.
- **What the server sees.** It received only one masked 32-bit vector per bank per round, never
  the model weights. No value needed clipping.
- **Privacy budget.** For every seed and bank, σ, sampling rate, steps and ε were identical with
  and without secure aggregation, and ε recomputed from them was at most 3.
- **Cost.** A one-off key exchange of about 13 seconds per run, and uploads the same size as
  before: 63,816 bytes, 4 bytes per parameter. The masking work was too small to measure against
  rounds of about 20 seconds (see the timing caveat below).

## What this adds to the system

| Who is looking | Before | With secure aggregation |
|---|---|---|
| The server, during training | Each bank's noisy update, separately | Only the sum of all five banks' updates |
| Anyone with the final model | Protected by DP (ε ≤ 3 per transaction) | Unchanged |

Record-level differential privacy hides whether any one transaction was used. It does not hide
bank-level information that one bank's update can carry, such as its mix of fraud. Secure
aggregation removes the server's view of single updates, so the two protections cover different
risks.

## Model quality (descriptive)

Final pooled-validation AP:

| Seed | Plain | Secure | Earlier run, same settings |
|---|---|---|---|
| 0 | 0.440 | 0.434 | 0.438 |
| 1 | 0.443 | 0.429 | 0.442 |
| 2 | 0.440 | 0.442 | 0.445 |

The secure runs average 0.006 below the plain runs. This difference comes from DP noise, not from
secure aggregation:

- The correctness check shows that the secure aggregate is the same function of the banks'
  updates, to within 2 × 10⁻⁶ per weight.
- Each bank's DP noise is about 10⁻³ per weight per step, and it is drawn fresh in every run, so
  repeated runs with identical settings differ by about this much. Plain against the earlier run
  of seed 2: 0.440 against 0.445.

Three seeds cannot show a difference this small either way. The mechanism gives no route by which
secure aggregation could lower accuracy.

## Disclosures

- **One run was repeated.** The first attempt at secure seed 1 crashed before training: Flower's
  simulation engine (Ray) could not open a network port because three runs started in the same
  second. It had exchanged no keys and trained nothing. It was rerun alone and passed. The crash
  log is kept in `secure/seed_1/stdout.log`.
- **Timing is confounded.** Plain runs and most secure runs shared the CPU three at a time, while
  the rerun ran alone, so the per-round times (plain 20.4 s, secure 18.2 s) reflect machine load,
  not secure aggregation. In isolation, masking and summing five uploads of this model takes
  about 0.05 s (`F-0012`, unit tests).
- **A comment changed after the runs.** The module's docstring was corrected (citation and the
  clear-text field) after the runs; no executable line changed. The training-code hash recorded in
  `protocol.json` is the one the runs used.
- **Audit files** (each bank's unmasked scaled update) were written only for this verification,
  into each bank's own diagnostics folder. A deployment would not write them.
- **Data used.** Models were trained on each bank's training fold and monitored on the pooled
  validation folds. The hold-out loader was never called. No model was scored on any test or
  calibration row: every summary records `holdout_scored: false`, and no run wrote `holdout.json`
  or `local_eval.json`. The bank loader still reads the label files of all four folds into memory
  and memory-maps their features; the test and calibration labels were loaded but never used.
- **One new field in clear.** Each bank also reports `secagg-clipped`, the number of its values
  that fell outside the clipping range. It depends on the update. It was 0 in every round, and it
  belongs with the other clear-text metadata.

## Limits

- **Not a new protocol.** It integrates and verifies pairwise-masking secure aggregation, after
  Bonawitz et al. (arXiv:1611.04482), in a DP federated fraud system on Flower's Message API.
  Flower's own version targets the older API and draws its masks from a non-cryptographic
  generator.

- **Honest-but-curious server and banks.** Public keys are relayed without authentication, so a
  malicious server could substitute keys and read updates.
- **No dropout recovery.** Every bank must answer every round, or the round fails.
- **Collusion.** One bank's update stays hidden from the server colluding with up to three of the
  other four banks. With all four, it follows from the sum.
- **Metadata in clear.** Training-row counts, σ, sampling rate, steps, ε, wall time and the
  clipped-value count are still sent unprotected.
- **Size-weighted averaging only.** Uncertainty weighting, median and trimmed mean need each
  bank's update or statistic and are refused.
- **ε is unchanged.** A smaller privacy budget through distributed noise, which secure aggregation
  can enable, was not attempted. It would need its own accounting.
- **A research implementation.** It has been verified for correctness, but it has not been
  security-audited and lacks the engineering a deployment would need.

## Files

| File | Contents |
|---|---|
| `src/federated/secure_aggregation.py` | Key agreement, round keys, masks, encoding and decoding |
| `src/federated/flower_engine.py` | Key-setup query round, masked uploads, secure sum in the strategy |
| `tests/test_secure_aggregation.py`, `tests/test_secure_aggregation_flower.py` | 11 tests, 7 on the module and 4 through the real Flower handlers |
| `experiments/secure_aggregation_check.py` | These runs, the checks and the report |
| `plain/`, `secure/` | Run folders: history, privacy ledger, model, bank-side and server-side audit files |
