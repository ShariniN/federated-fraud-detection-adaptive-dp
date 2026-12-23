# Federation benefit: report

Written 23 Dec 2026 after the runs, the verification (294/294 checks) and the pre-declared
analysis. The design is in [PROTOCOL.md](PROTOCOL.md), recorded before any run. Every number
below comes from [RESULTS.md](RESULTS.md) or `results.json`.

## Answer

**The pre-declared headline is not met.** Small banks do not get a better detector from the
private federation than from the best model they can build alone without privacy noise. The
fraud-weighted mean difference is −0.025 AP: the federation is behind in 9 of 10 seeds, and the
row-level interval includes zero.

Three other results are clear:

1. **Against a bank that trains privately alone, the federation wins by a wide margin:** +0.175
   AP at the small banks, ahead in 10 of 10 seeds (p = 0.002), row-level interval
   [+0.129, +0.215]. This meets all three pre-declared conditions. Under the protocol it is a
   null result for the headline, not a fallback win.
2. **The smallest bank gains a lot even against training alone without noise.** Bank 3, with 76
   training frauds, scores 0.394 in the federation against 0.123 alone (10 of 10 seeds,
   Holm-adjusted p = 0.01). This is a pre-declared secondary result on 19 evaluation frauds.
3. **The federation adds nothing over the largest bank's own private model.** At the small banks
   the difference is +0.0003 AP (p = 0.95).

## Results

Mean average precision over seeds 3 to 12, on each bank's test and calibration folds:

| Bank | Training frauds | Federation (private) | Alone, no noise (trees) | Alone, private, tuned | Largest bank's private model |
|---|---|---|---|---|---|
| 3 | 76 | 0.394 | 0.123 | 0.067 | 0.388 |
| 0 | 256 | 0.339 | 0.393 | 0.170 | 0.337 |
| 2 | 473 | 0.332 | 0.392 | 0.179 | 0.334 |
| 4 | 5,781 | 0.377 | 0.602 | not run | not applicable |
| 1 | 6,329 | 0.672 | 0.810 | not run | not applicable |

The tuned private model alone was run at the small banks only, as the protocol specifies. With
its exact federated schedule, bank 4 alone scores 0.375 and bank 1 alone 0.666.

Bank 4's training data, cut down and used alone (the federation scores 0.377 on the same rows):

| Training rows used alone | Alone, no noise | Alone, private, tuned |
|---|---|---|
| 10,000 | 0.370 | 0.150 |
| 30,000 | 0.459 | 0.239 |
| 100,000 | 0.553 | 0.312 |
| 277,839 (all) | 0.602 | not run |

## Reading

- **Privacy noise is the binding cost, not lack of data.** Without noise, a tree model matches
  the federation with about 10,000 rows of bank 4's data (roughly 200 frauds) and reaches 0.60
  with all of them. With noise, a bank alone needs well over 100,000 rows to approach the
  federation.
- **A private federation is worth joining in two cases:** when the bank must train privately
  anyway (for example because it releases its model), or when it has very few frauds. Bank 3
  has about as many training rows as a 10,000-row slice of bank 4 but only 76 frauds, and alone
  it scores 0.123.
- **Banks 1 and 4 lose the most** against their own non-private models (−0.137 and −0.226 AP).
  They give more than they get.
- **In this federation the shared model is close to bank 4's model.** Bank 4 carries 75% of the
  aggregation weight, and its private model alone does as well at the small banks.
- **The tree model matters.** The best non-private local model was a gradient-boosted tree model,
  chosen on validation data. The federation trains a neural network, because trees under DP
  scored worse in an earlier check.

All predictions written before the run held: the federation beat private local training by a
wide margin; the comparison with non-private local training was the uncertain one; banks 1 and 4
did better alone without noise; and the federation was close to the largest bank's private model.

## Scope and disclosures

- **Simulated partition.** Banks share the distribution of features given the label, and 61% of
  rows belong to customers with rows in several banks. Both favour the federation, so the
  federation's deficit against non-private local models is, if anything, understated. Nothing is
  claimed for banks that differ.
- **The customer-overlap subset** left 11, 23 and 2 frauds at the small banks, too few to read
  (H2 +0.004, p = 0.80).
- **Evaluation rows were not untouched.** The federated models' test-fold AP was stored for every
  seed and displayed for seeds 0 to 2 before this protocol. No local model had been scored on
  them.
- **The raw transaction file** was read by the customer-overlap analysis only: the columns
  TransactionID, TransactionDT, card1, addr1 and D1, and only for rows selected through the
  banks' fold indices. No row of the frozen chronological test period was scored or used.
- **One dataset, one partition, one federated model family.** The size at which training alone
  catches up comes from subsampling one bank.
- **Small evaluation sets.** Bank 3's result rests on 19 evaluation frauds. Its seed-level result
  is consistent, but the row-level uncertainty is large.
- **Privacy.** Local private models: ε ≤ 3 at δ = 10⁻⁷ per training transaction, recomputed for
  every run. Hyperparameter selection on validation folds is outside every accountant.
- **Deviation in execution, none in analysis.** The analysis was started twice because the
  laptop slept; the second copy was stopped, and the first produced the results. The analysis is
  seeded, so both would give the same output.
