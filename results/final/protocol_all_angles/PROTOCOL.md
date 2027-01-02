# Does the gain from bins survive other reasonable choices?

DRAFT of 2 January 2027. Nothing has been run on real data. It still needs an independent review, and may change until this line is replaced by the date it was fixed.

Seen before writing: stage 1 of `../protocol_when_bins/`, where bins gained 0.035 and 0.036 on BAF with five equal random banks, and beat flags for the most common values by 0.029 and 0.031.
Flags are therefore kept only on the present choice, as a check.

## Question

FedBin's cleaning and scaling were carried over from an earlier dataset and never varied on Bank Account Fraud (BAF). If the cleaning, scaling,
number of bins, class balance, training settings, banks or months are changed one at a time, does binning still beat unbinned inputs under the same
private training?

## What this can and cannot show

- Exploratory. It describes how far one result depends on choices made along the way. It is not a new test of FedBin, and **FedBin's settings stay as they are whatever this shows**.
- Month 5 also chose FedBin's settings, so the present choice has an advantage over every change scored on month 5. The two rows scored on months 3 and 4
  do not have that advantage in full: no model was ever scored on those months, but FedBin's settings were chosen with models trained on them.
- One dataset, made by a generator. Logistic regression only. The neural network on the same bins is a separate check (`../baf_mlp_bins/`).

## Data

BAF Base, months 0 to 5. Rows of months 6 and 7 are dropped as soon as the file is read, and no number about them is printed. Banks are the five `device_os` groups
unless a row says otherwise. `prepare` stops unless its version of the present inputs equals, number for number, the folds that every other study reads.

## Models

Private federated logistic regression on the fast engine of `../protocol_when_bins/`: 20 rounds, batch 1024, C = 1, ε = 3 at δ = 10⁻⁷ per bank.

- **No bins**, **bins** (32 of equal width), **both** (bins and plain inputs, from `../protocol_both_bins/`) and **flags** (no bins; one flag per input for its most
  common value, from the pooled training rows, so a control and not private; on the present choice only).
- Each gets five learning rates (0.001 to 0.1) and five seeds. The rate is chosen on one half of the scoring rows over the other seeds and scored on the other half, both ways
  round, as in `../protocol_when_bins/`. Where any model picks 0.1 more than half of the time, 0.3 is added for all models of that row; the present choice and the rows on bins
  share one unbinned model, so they get it together. Tuning is outside ε for all of them.

## The changes, one at a time, made for every model alike

| Area | Change | Note |
|---|---|---|
| Missing values | the mean in place of the median | |
| Missing values | no flags for missing values | |
| Outliers | 1% most unusual training rows dropped (Isolation Forest, labels not used) | utility only: the choice of rows is outside ε |
| Scaling | standardised only, without the power transform | |
| Scaling | min-max | plain values on [−1, 1], see below |
| Scaling | by rank, to a normal shape | |
| Scaling | each bank fits its own medians and power transform | needs no shared statistics, but the fit is still outside ε |
| Scaling | published ranges | nothing is fitted; see below |
| Scaling | published ranges, log of counts and durations | nothing is fitted; see below |
| Bins | 8, 16, 64, 128 | against the unbinned model in use now |
| Bins | 32 of equal frequency | utility only: the edges come from the data |
| Balance | class weights 0.505 and 50 (what "balanced" gives at an assumed 1% fraud rate) | weights multiply each loss before clipping |
| Balance | one in ten honest rows kept, by independent coin flips | noise recalculated for the smaller banks |
| Training | clipping bound 0.5, and 2 | |
| Training | batch 4096 | noise recalculated |
| Banks | 5 equal random banks, and 10 | noise recalculated |
| Time | trained on months 0 to 2, scored on 3; trained on 0 to 3, scored on 4 | inputs refitted on those training months |

24 rows with the present choice.

**Fair scales.** Min-max and the published ranges are linear, so an input with a long tail sits near one end of its range. On [−5, 5] that end is −5, which
would make every row of plain inputs long and use up the clipping bound, and bins would win for a bad reason. Plain values are therefore used on [−1, 1] in those three
rows. Which bin a value falls in does not change.

**Published ranges.** The datasheet of BAF lists the range of every input and which codes mean "missing". These are used in place of anything learned
from the rows: a missing value takes the bottom of the range and keeps its flag. The log is used for the nine inputs that are counts or durations by their description. The
names of the categories still come from the file, because the datasheet gives only how many there are. The published ranges look like the smallest and largest values in the
authors' own data. So the claim is "no statistic fitted by us", treating the datasheet as public, and not "the preparation is now private".

**Left out.** SMOTE and other made-up rows, because one real row then shapes several and the stated ε no longer protects it. The tabular ResNet, because it is slow to train
privately here and scored lowest in four earlier comparisons. Trees, because they need a different private method.

## Measure and readings, fixed before the first run

Gain = tuned AP with bins minus tuned AP without, with a 95% interval from 200 resamplings of scoring rows and seeds. The intervals are not corrected for the number of rows.

| Reading of a row | Condition |
|---|---|
| holds | interval above zero and gain at least 0.02 |
| smaller | interval above zero and gain under 0.02 |
| no clear gain | interval includes zero |
| bins lose | interval below zero |

- **"Bins help on BAF under every choice tested"** may be written only if the present choice and all changes read "holds". Otherwise every row that does not is named wherever the result is stated.
  The number of rows that hold is not a score: it depends on which changes were thought of.
- If the present choice itself does not hold, the study stops being about robustness and that is the finding.
- "Both" and "flags" are read the same way and reported beside it.
- The gain at the frozen rate of 0.003 is reported beside the tuned one.
- If the gain holds with published ranges, the thesis may say that FedBin works on BAF with no statistic fitted to customer data by this project. It may not say that the privacy
  gap in the preparation is closed for real banks.

## Cost and order

1,575 runs. It runs after `protocol_both_bins`, `protocol_attack_bins` and `protocol_fair_reliable`, in gaps, and is the first to be cut if 9 January gets close.
