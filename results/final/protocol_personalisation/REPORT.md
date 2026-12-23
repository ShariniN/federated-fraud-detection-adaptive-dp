# Federate privately, then personalise locally: pilot report

Written 23 Dec 2026 after the runs, the verification (105/105 checks) and the pre-declared
analysis. The design is in [PROTOCOL.md](PROTOCOL.md), recorded before any run. Every number
below comes from [RESULTS.md](RESULTS.md) or `results.json`. **A pilot on previously read rows:
nothing here is a confirmed finding.**

## Answer

**The pilot is inconclusive.** At the two mid-sized banks (0 and 2), letting a bank combine the
shared private model with its own tree model scores 0.0076 AP higher on average than letting it
pick the better of the two. That is half the pre-declared minimum of 0.015. The combination is
ahead in 6 of 10 seeds (p = 0.18), and the 95% interval, which allows for both evaluation-row and
validation-row noise, runs from −0.011 to +0.045. A gain of the size seen in the earlier
validation check (0.02 to 0.04) is neither confirmed nor ruled out.

Three other results are clear enough to report:

1. **At the smallest bank, choosing on validation data backfires.** Bank 3 has 9 validation
   frauds. Choosing among four scorers on them gives 0.313 AP; simply using the shared model
   gives 0.394. In 16% of bank and seed pairs the personalised choice is more than 0.01 below the
   shared model, almost all at bank 3.
2. **At the large banks the bank's own tree model is always chosen**, in 20 of 20 bank and seed
   pairs. Adding the shared score never helped there.
3. **Fine-tuning the shared network on the bank's own data, the published way to personalise,
   does not help at the small banks.** Early stopping kept the shared model almost unchanged,
   because the network overfits the bank's rows from the first pass (checked on training rows
   only). At the large banks fine-tuning helps (+0.072 and +0.129 over the shared model) but
   stays well below the bank's own tree (0.745 against 0.810 at bank 1; 0.506 against 0.602 at
   bank 4).

## Results

Mean AP over seeds 3 to 12 on each bank's test and calibration folds:

| Bank (training frauds) | Shared model (DP) | Own tree | Tree + shared score | Blend | Personalised (chosen on validation) | Better of shared and own |
|---|---|---|---|---|---|---|
| 3 (76) | **0.394** | 0.123 | 0.273 | 0.361 | 0.313 | 0.295 |
| 0 (256) | 0.339 | 0.393 | **0.420** | 0.406 | 0.404 | 0.386 |
| 2 (473) | 0.332 | 0.392 | 0.392 | **0.402** | 0.394 | 0.392 |
| 4 (5,781) | 0.377 | **0.602** | 0.593 | 0.517 | 0.602 | 0.602 |
| 1 (6,329) | 0.672 | **0.810** | 0.805 | 0.769 | 0.810 | 0.810 |

Descriptive, not tests:

- **Combining helps a little at banks 0 and 2 on average.** The blend beats the bank's own tree
  by 0.012 (7 of 10 seeds, p = 0.08), and the tree given the shared score beats it by 0.009
  (p = 0.13).
- **Choosing once per bank instead of once per seed is a little better.** With the choice made
  from the mean validation score over seeds, the primary contrast is +0.014 (7 of 10, p = 0.055).
  This rule was not the pre-declared one.
- **Frauds caught in the top 2%** barely move: 25.3 against 25.7 at bank 0, and 55.3 against 54.3
  at bank 2, with the bank's own tree as the reference.
- **The shared model's score on a bank's own training rows** is not inflated relative to new
  rows (bank 0: 0.433 on training rows, 0.523 on validation rows; bank 2: 0.353 and 0.356). The
  leakage concern for the stacked tree does not show up.

## Reading

- On these rows, combining the shared model with a bank's own tree adds at most about 0.01 AP at
  the mid-sized banks. That is too small to measure reliably with 169 evaluation frauds, and
  smaller than the earlier validation check suggested.
- What a bank should do depends on how much fraud it has seen, and the simplest rule fits the
  results best:
  - **under about 100 training frauds:** use the shared private model as it is;
  - **a few hundred training frauds:** the bank's own tree, or a blend with the shared score,
    which may add about 0.01;
  - **thousands of training frauds:** the bank's own tree.
- Choosing on validation data is the weak link at the smallest bank. A fixed rule by fraud count
  would have done better there than any validation-based choice.

## Scope and disclosures

- **Rows read before.** The evaluation rows were read by the previous experiment, whose results
  suggested this idea. The validation folds had selected the tree settings, and seeds 0 to 2 had
  been inspected in a feasibility check.
- **Simulated partition.** Banks share the distribution of features given the label, and
  customers span banks and folds.
- **Privacy.** The shared model is DP for every bank's training rows. Every personalised scorer
  is non-private for the bank's own rows and must stay inside the bank (see the protocol's
  privacy conditions). The comparison with the shared model used directly is not like-for-like.
- **Not tested:** a control that uses the largest bank's own private model in place of the
  federated model. The previous experiment found the two equal at the small banks.
- **The fine-tuning comparator** used one fixed setting (learning rate 10⁻³, batch 256, early
  stopping on 15% of the training fold). Other settings were not tried.
