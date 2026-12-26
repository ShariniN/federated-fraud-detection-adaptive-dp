# Hybrid post-quantum key agreement for secure aggregation: verification results

80/80 verification checks passed (see `VERIFICATION.json`). Binned private federation on the Bank Account Fraud training and validation months, 5 banks, 20 rounds, seeds 0, 1, 2.

## Cost

| Measure | X25519 only | Hybrid X25519 + ML-KEM-768 |
|---|---|---|
| Key setup, seconds per run (mean) | 14.0 | 13.1 |
| Key-setup query rounds | 1 | 3 |
| Key-setup traffic through the server, bytes (public keys, ciphertexts, confirmation tags) | 160 | 17,280 |
| Seconds per training round (mean) | 7.0 | 6.3 |
| Bytes per masked upload | 4,880 | 4,880 |

## Model quality (descriptive)

Final pooled-validation AP. DP noise and sampling draw fresh randomness, so the arms are not expected to match exactly.

| Seed | X25519 only | Hybrid |
|---|---|---|
| 0 | 0.1651 | 0.1653 |
| 1 | 0.1665 | 0.1731 |
| 2 | 0.1663 | 0.1661 |
