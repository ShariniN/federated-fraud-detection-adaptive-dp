# Secure aggregation: verification results

65/65 verification checks passed (see `VERIFICATION.json`).

## Cost

| Measure | Plain | Secure |
|---|---|---|
| Mean seconds per round (5 banks, 20 rounds, 3 seeds) | 20.4 | 18.2 |
| One-off key setup, seconds | not applicable | 12.6 (per run) |
| Bytes per upload | 63,816 (float32) | 63,816 (uint32) |

## Model quality (descriptive)

Final pooled-validation AP. DP noise is fresh in every run, so the three columns are not expected to match exactly.

| Seed | Plain (this protocol) | Secure (this protocol) | Earlier final comparison, arm A |
|---|---|---|---|
| 0 | 0.4402 | 0.4341 | 0.4378 |
| 1 | 0.4430 | 0.4293 | 0.4420 |
| 2 | 0.4398 | 0.4416 | 0.4453 |
