# Does the neural network gain from the same bins? Plan

Written 1 January 2027, before the first run. Exploratory check, validation data only (knowledge base
E-0010, question Q-0009). It cannot be a confirmatory test and will not be reported as one.

## Question

FedBin differs from the benchmark in two ways: its inputs are binned, and its model is a logistic
regression instead of the small neural network (FraudMLP). Binned against unbinned logistic regression
has been measured. The neural network on binned inputs has not. Is the gain due to the bins, to the
model, or to both?

| | Unbinned inputs | Binned inputs |
|---|---|---|
| Logistic regression | stored (`fedlr_raw`) | stored (FedBin) |
| Neural network | stored (the benchmark) | **this check** |

## Data

Bank Account Fraud, Base file, the five banks of `protocol_baf`. Training months 0-4 and validation
month 5 only, from `data/baf/fed_bin{16,32,64}`, whose test and calibration folds are empty. No sealed
feature, sealed label or score on a sealed row is read. The script does not call any function that
opens them.

## Runs

The same Flower DP-FedAvg with secure aggregation as FedBin: epsilon at most 3 per bank at
delta 1e-7, clipping bound 1, size weighting, one local epoch per round.

1. **Tuning, seeds 0-2.** FraudMLP over FedBin's own 12 settings: 16, 32 or 64 bins; learning rate
   0.003 or 0.01; 20 or 40 rounds; batch 1024. 36 runs. The setting is chosen by the rule used for every
   other arm: the highest fraud-weighted mean validation AP over the two small banks.
2. **Comparison, seeds 3-12.** The chosen setting, 10 runs, paired by seed with the stored runs of
   the other three cells at their own chosen settings. These seeds were not used for the choice.

Main measure: pooled validation AP over the five banks, mean over seeds 3-12. Also reported: the
small-bank AP, wins and losses over seeds, and a row-and-seed bootstrap interval. No significance claim
is made, because both models were tuned on these same validation rows.

## Readings, fixed now

With d = binned network minus FedBin, and g = binned network minus the unbinned network:

- **d between -0.01 and +0.01:** the bins explain the gain. Logistic regression is the simpler and
  smaller choice, not a better one.
- **d above +0.01:** the binned network is better. The thesis must say so, and that FedBin's choice of
  model was not the best one.
- **d below -0.01 and g above +0.01:** the bins help both models, and logistic regression makes better
  use of them under this privacy budget.
- **d below -0.01 and g at most +0.01:** the gain from binning holds for logistic regression only,
  and the headline must be limited to it.

Every outcome is reported. The claim that binned logistic regression beats unbinned logistic regression
does not depend on this check.

## Known limits

- The stored runs used the training code before the post-quantum key exchange was added. The change
  touches key setup only, not training, noise or averaging. Three FedBin settings re-run on the new
  code in `protocol_pq_secure_aggregation` (x25519 arm, seeds 0-2) scored 0.1651, 0.1665 and 0.1663
  against 0.1676, 0.1694 and 0.1699, a difference well under the 0.01 margin. Noise is drawn fresh in
  every run.
- The benchmark network was tuned over 12 settings of its own (two batch sizes, three learning rates,
  two lengths), not over this grid.
- One dataset, one partition, one network size.

## Record

- 1 January 2027, 16:35. First start. Stopped at about 16:41, three rounds into the first run and before
  any run had finished, because the laptop was on battery and ran at under half speed. The script now
  waits for mains power before each run, allows 90 minutes instead of 45 and tries up to 5 times. The
  unfinished run was discarded. Nothing else in the plan changed.
