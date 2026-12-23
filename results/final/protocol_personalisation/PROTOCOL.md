# Federate privately, then personalise locally: pilot protocol (IEEE-CIS)

Recorded 23 Dec 2026, **before any run of this protocol**. The researcher asked for it to be run
on IEEE-CIS. The protocol and the script `experiments/personalisation.py` are frozen once the
first run starts.

## What this is, and what it is not

This is a **pilot on previously read rows**. The experiment before it
(`../protocol_federation_benefit/`) already scored the federated model and each bank's own tree
model on these evaluation rows, and those results suggested the idea tested here. A pilot can
show whether the idea is worth a proper test and how large the effect might be. It cannot
confirm a finding. No result from this protocol is reported as confirmed.

## The method

For each bank and seed, four candidate scorers:

| Candidate | What it is |
|---|---|
| FED | The stored DP-FedAvg global model of that seed (ε ≤ 3, δ = 10⁻⁷ per bank) |
| LOCAL | The bank's own non-private tree model (`HistGradientBoostingClassifier`, learning rate 0.05, 15 leaves, early stopping on an internal split of the training fold). Settings fixed by the previous experiment |
| STACK | The same tree with one extra input: the FED logit of each row |
| BLEND | The mean of the FED logit and the LOCAL logit. No tuned weight |

- **PERSONALISED:** for each bank and seed, the candidate with the highest average precision (AP)
  on that bank's own validation fold. This is what a bank would do in practice.
- **BETTER-OF-TWO:** the same rule restricted to FED and LOCAL. It is the baseline that isolates
  what combining the two adds.
- **FINETUNE** (comparator, never chosen): the FED network fine-tuned on the bank's own rows
  without noise, with early stopping on a held-out 15% of the training fold. This is the
  published way to personalise a private federated model.

## Primary question

**Does combining the federated score with the bank's own model add anything, at the two
mid-sized small banks?**

- **Banks:** 0 and 2 (256 and 473 training frauds; 169 evaluation frauds together). Bank 3 is
  reported separately: it has 19 evaluation frauds, and its result on these rows is already
  known.
- **Measure:** the fraud-weighted mean of AP(PERSONALISED) − AP(BETTER-OF-TWO) on each bank's
  test and calibration folds, seeds 3 to 12.
- **A pilot signal requires all three:**
  1. a mean gain of at least **0.015 AP**;
  2. an exact two-sided paired sign-flip test over the 10 seeds with p ≤ 0.05;
  3. a 95% bootstrap interval above zero. Each draw resamples the evaluation rows and the
     validation rows (so the bank's choice is redone in every draw), stratified by class, and
     resamples the seeds.
- **Power.** The seeds vary the federated model only; the local tree and the rows are almost
  fixed. The row-level interval is therefore the binding test. With 169 evaluation frauds and
  49 and 64 validation frauds, it may be too wide to detect a gain of 0.02 to 0.03. An
  inconclusive pilot is a likely outcome and will be reported as such.

## Descriptive results (reported whatever happens; no pass or fail)

- The AP of every scorer at every bank, and how often each candidate is chosen.
- The primary contrast at each bank, on the test fold alone, and with one choice per bank
  instead of one per seed.
- STACK and BLEND each against LOCAL at banks 0 and 2.
- PERSONALISED against FINETUNE at banks 0 and 2.
- PERSONALISED against LOCAL at the small banks. Bank 3's gap on these rows (+0.27) was already
  known and supplies most of that number.
- PERSONALISED against FED at each bank. **This is not a like-for-like comparison:** FED is a DP
  model, while the personalised model is non-private for the bank's own rows and is never
  released. A bank's own tree already scores above FED at four of five banks with no federation
  at all.
- FED's AP on a bank's training rows against its validation rows, to show how far the federated
  score on training rows differs from the score on unseen rows.
- The share of bank and seed pairs where PERSONALISED is more than 0.01 AP below LOCAL or FED.

## Data roles

| Fold | Use |
|---|---|
| Training | Fits LOCAL, STACK and FINETUNE. STACK's extra input on training rows is the FED logit of those rows |
| Validation | The per-bank choice between candidates, and nothing else |
| Test and calibration | Read by the analysis. Already read once by the previous experiment |
| Chronological test period | **Never opened.** It is frozen |

## Privacy conditions of the method

- FED is DP for every bank's training rows. A bank's use of FED is post-processing, so the other
  banks' guarantees are unchanged.
- LOCAL, STACK, BLEND, FINETUNE and PERSONALISED have **no** DP guarantee for the bank's own
  rows. The method requires that:
  1. these models, their scores and the bank's choice of candidate never leave the bank;
  2. nothing derived from them (weights, scores, or decisions used as labels or filters) enters
     any later federated round;
  3. the adversary considered is the server and the other banks. Attacks through the bank's own
     decisions (for example, observing which transactions it blocks) are out of scope, as they
     are for any bank that uses its own model.
- A bank that would otherwise stay alone spends ε ≤ 3 per transaction by joining. That cost sits
  beside any gain reported here.
- Guarantees are per transaction, not per customer, and are conditional on the centrally fitted
  preprocessing, as in the earlier protocols.

## Verification before results are read

1. Script hashes are recorded at the first run and unchanged; the fold hash is as before.
2. FED scores on the evaluation rows equal those stored by the previous experiment.
3. The local tree reproduces the previous experiment's stored scores (AP within 10⁻⁴).
4. No file of the frozen period is opened.
5. All 50 bank and seed fits are complete.

## Cost

No DP training and no federated training. Per bank and seed: two tree fits and one short
fine-tune. About 40 minutes with three workers, then the analysis.

## Known threats

- **Rows read before.** The idea came from results on these rows.
- **Validation folds reused.** They selected the tree settings, and they were inspected for seeds
  0 to 2 in a feasibility check. Seeds 3 to 12 validation scores have not been looked at.
- **Same period.** Evaluation rows come from the training period, and customers repeat across
  folds and banks. A tree may gain from having seen the same customers.
- **Simulated partition.** Banks share the distribution of features given the label, the case in
  which personalisation has least to gain from differences between banks.
- **The federation may not be what helps.** The previous experiment found the federated model no
  better than the largest bank's own private model at the small banks. A control that uses that
  bank's score in place of FED is not part of this pilot.
- **Prior art.** A DP general model combined with a non-private local model exists in the
  literature (Peterson et al., arXiv:1912.06733; Kanani et al., arXiv:2103.07491; and, not yet
  opened for this project, Bietti et al., arXiv:2202.05318, and Hu, Wu and Smith,
  arXiv:2108.12978). As tested here the method is an ensemble of a federated score and a local
  tree; what would be new is its use with a tree model in a five-bank tabular setting and the
  dependence of the benefit on a bank's fraud count.

## Fixed now for any later confirmation on data not used before

If a second dataset is added, these hold whatever this pilot shows:

- That test carries every claim; this pilot carries none.
- Its primary contrast is the one above: PERSONALISED against BETTER-OF-TWO, in AP, with a
  minimum effect of 0.015, the same two tests, and a time-based test split.
- The candidates are FED, LOCAL, STACK and BLEND, with the same choice rule. The pilot may drop
  STACK or BLEND only if it is chosen in fewer than 10% of bank and seed pairs at the mid-sized
  banks.
- "Mid-sized" means 100 to 1,000 training frauds; "very small" means under 100.

## What will not be done after results are seen

No change to the primary banks, the candidates, the minimum effect or the tests. No result from
this pilot is described as confirmed, and none is described as beating the published benchmark.
