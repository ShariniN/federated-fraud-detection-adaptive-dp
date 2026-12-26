# Replication on data not previously scored: the binned private federation on two Bank Account Fraud variants

Recorded 26 Dec 2026, **before any run of this protocol**, after the researcher asked for further
testing ("continue doing as much testing as you can", 26 Dec 2026), and revised the same day after an
independent critique, still before any confirmatory run (see "Amendments before the first run").
No label of the two variant files has been read.

## Question

On the BAF Base file, the binned private federation (FedBin) beat the DP-FedAvg benchmark by
+0.0462 pooled AP at ε ≤ 3 (`../protocol_baf_binned/RESULTS.md`, contrast B1). That method was
conceived after validation pilots and tested once on Base's test window, which is now spent. **Does
the same result hold, with every setting frozen, on test data no model has been scored on?**

**Scope, stated in advance.** The BAF paper says every file of the suite is sampled from the same
generative model; its variants differ by biases induced through `customer_age` and the label, not
through `device_os`. The idea, the bins and the learning rates were all chosen on data from this
generator. A positive result therefore shows that the gain was not specific to the Base sample. It
does not show that the gain holds beyond this generator, on real data, or on IEEE-CIS.

## Data

The BAF suite ships five variant files beside Base, generated from the same real source with
different controlled biases. Variants I and II have Base's 32 columns; III and V add two columns and
IV differs, so only I and II are used. No model in this project has been fitted to or scored on
either file.

- **Banks:** one per value of `device_os`, as in Base. Training-row shares, measured on months 0–4
  without labels: Variant I linux 34.1%, other 33.7%, windows 26.0%, **macintosh 5.4%**, x11 0.7%;
  Variant II linux 34.7%, windows 31.0%, other 28.6%, **macintosh 4.8%**, x11 0.8%. Bank 1
  (macintosh) is under 10% in both, as the small-bank rule requires.
- **Roles:** months 0–4 training, month 5 validation, months 6–7 sealed test window (features and
  labels stored apart, labels opened once by the analysis).
- **Overlap with spent data, removed before any model is fitted.** Rows were compared on their model
  inputs (every column except the label, the month and `device_os`), without labels: 23,203 of Variant
  I's 205,010 test-window rows and 23,314 of Variant II's 205,010 are identical to a Base row, all of
  them rows of Base's test window (months 6–7), which has been read. **Every test-window row whose
  model inputs match any Base row is removed** (11.1–11.4% in every bank). Including `device_os` in
  the comparison gives the same counts. About 15% of each variant's training rows (104,235 of 675,668
  for Variant I; 104,322 of 675,666 for Variant II) duplicate a Base row; none duplicates a Base
  test-window row. That overlap does not touch the test windows and is disclosed. Overlap between the
  two variants is not removed; the two replications share a generator and are not independent
  datasets.
- Preprocessing is refitted on each variant's own months 0–4, by `experiments/baf_prepare.py`
  unchanged. The fixed bins (32 per continuous input over [−5, 5]) are applied to that output.

## Arms, all frozen from the Base studies (no grid, no selection seeds)

| Arm | Frozen configuration (selected on Base's validation month) |
|---|---|
| FED, the benchmark | DP-FedAvg, FraudMLP, batch 1024, learning rate 0.003, 40 rounds, C = 1, δ = 10⁻⁷, secure aggregation |
| FED-BIN, the method | DP-FedAvg, logistic regression on 32 fixed bins, batch 1024, learning rate 0.003, 20 rounds, C = 1, δ = 10⁻⁷, secure aggregation |
| FED-LR-RAW, control | FED-BIN's schedule on the 51 unbinned inputs |
| LOCAL-NP | Each bank's own non-private gradient-boosted trees, learning rate 0.05, 7 leaves, minimum leaf 100 |
| LOCAL-BIN | Each bank's own non-private logistic regression on the same bins, L2 strength chosen on its validation month from {0.01, 0.1, 1, 10} |
| EBM-merged | Five banks' DP-EBMs (ε = 3, every column continuous with fixed bounds) averaged by size |
| Ceiling | Gradient-boosted trees on all banks' training rows pooled, no privacy (LOCAL-NP's configuration) |

FED-LR-RAW is also exactly the benchmark grid's point `fed_lr_b1024_lr0.003_r20` from Base, so it
serves as a second benchmark.

Secure aggregation uses X25519 key agreement, as in the Base studies (the hybrid option changes
only key setup, `../protocol_pq_secure_aggregation`).

## Outcomes

**Primary, confirmatory: B1 on each variant.** FED-BIN − FED, AP over all five banks' test-window
rows pooled, at ε = 3, seeds 3–12, minimum gain 0.02 AP. Two contrasts (Variant I, Variant II),
Holm-adjusted together.

- **Positive** on a variant: mean gain at least 0.02; exact two-sided paired sign-flip p over the 10
  seeds at most 0.05 after Holm over the two variants; a 97.5% bootstrap interval over test rows
  (stratified by bank and class, nested over seeds, 2,000 draws) above zero; and both guards hold
  (FED-BIN's pooled AP above FED-LR-RAW's; the fraud-weighted mean of the per-bank gains at least
  0.02).
- **No gain:** the interval's upper end is below 0.02. **Inconclusive:** anything else.
- The result **held on both variants** if positive on both, **held on one variant** if positive on
  one, and **did not hold** otherwise. A failure is reported as plainly as a success. A positive
  reading shows a gain of at least 0.02; it does not show that Base's +0.046 itself replicated unless
  the interval covers it.

**Secondary, descriptive, reported whatever happens:**

- FED-BIN − LOCAL-NP and FED-BIN − LOCAL-BIN at bank 1 (Base's B2; its interval was about ±0.04, so
  no claim rests on it here), and at every bank;
- **Second benchmark:** FED-BIN − FED-LR-RAW, pooled, with the same 97.5% row-level interval;
  FED-BIN − EBM-merged, pooled;
- **How the frozen settings carry over:** each federated arm's pooled validation AP on the variant's
  month 5 beside its value on Base's month 5 (seeds 3–12);
- **Privacy–accuracy curve** on Variant I: FED, FED-LR-RAW and FED-BIN at ε ∈ {1, 8} with seeds 3–7,
  beside ε = 3; pooled AP and frauds found in the top 2%. **No trend will be interpreted:** the
  schedules were tuned at ε = 3, FED runs 40 rounds and FED-BIN 20 (so FED carries more noise at
  every ε), and five seeds cannot give a sign-flip p below 1/16;
- the ceiling against FED-BIN; frauds found in the top 2% per arm, pooled and per bank.

**Predictions, written before running:** B1 positive on both variants, with a gain near Base's
+0.046; FED-BIN close to the pooled-tree ceiling; the gap to FED widest at ε = 1 and narrowest at
ε = 8.

## Privacy

As in the Base studies: FED, FED-BIN, FED-LR-RAW (ε ≤ the stated level, δ = 10⁻⁷) per training
application, add/remove adjacency, Poisson sampling, RDP accounting, per-sample clipping at C = 1;
the noise multiplier is re-solved for each ε. EBM-merged as audited on 26 Dec. LOCAL-NP, LOCAL-BIN
and the ceiling are non-private references. The central preprocessing fit is outside every
guarantee.

## Verification before results are read

1. The study script, `baf_prepare.py`, the imported study code (`baf_study`, `baf_binned`,
   `federation_benefit`, `personalisation`) and the training code unchanged since the first run; the
   fold hash recorded; the frozen settings equal the two Base `selection.json` files.
2. Every federated run: ε recomputed at most the stated level at every bank; C = 1; the frozen
   rounds; secure aggregation on in every round with no value clipped; no test file written.
3. The variant's test window contains no row whose features match a Base row; the federation folders
   hold no test or calibration rows.
4. The binned training and validation folds hold the same rows and labels as the variant's folds and
   equal their fixed-bin transform, one bin per continuous input.
5. Every arm, seed, ε and variant complete; sealed labels read by the analysis only; no label read
   before every score was stored; the analysis refuses to run a second time.

## Cost

90 federated runs (two variants × ten seeds × three federated arms at ε = 3, plus thirty for the
curve), one at a time: roughly four to five hours on the laptop.

## What was looked at before the first run

- Group sizes per `device_os` and feature-level overlap counts, without labels (above).
- A dry run of every stage on 26 Dec with the variants' **validation month** standing in for the
  test window (seed 100, outputs under `results/final/baf_pilot/dryrun_repl`). It produced
  arm-against-arm validation numbers. Nothing in this protocol was adjusted after seeing them.

## Amendments before the first run

Made on 26 Dec after the critique, before any confirmatory run: a bug fixed (the own-tree and
ceiling fits called a function that does not exist in the module used; the fix uses the frozen tree
configuration with its minimum leaf size); the overlap key restricted to model inputs (same counts);
FED-LR-RAW added to the curve; the second-benchmark interval and the carry-over table added; checks
widened (imported code and training code hashed, frozen settings compared with the selections,
binned folds checked fully, labels read once, scores stored before any read); wording changed from
"untouched" to "not previously scored, same generator". `protocol.json`, first written when the data
were prepared, was deleted and is re-recorded by the first run.

**Code changes since Base.** `src/federated/secure_aggregation.py` and `flower_engine.py` gained the
optional post-quantum key agreement on 26 Dec (`../protocol_pq_secure_aggregation`). The X25519 path
used here is unchanged and is tested to give byte-identical uploads; the training-code hash differs
from the Base studies'. A Base run cannot be reproduced bit for bit as a check, because DP noise and
sampling draw fresh randomness in every run.

## Threats to validity

- **Sibling data, not a new dataset.** Both variants come from the same generator and source as
  Base, with the same columns and bank key. This tests whether the result survives fresh draws and
  different controlled biases, not whether it holds on real or differently built data.
- **Simulated banks, one usable small bank,** as before.
- **Frozen settings** may be slightly off for a variant; both arms share that handicap.
- **The missing baseline:** federated differentially private boosted trees (Maddock et al., CCS 2022)
  are not implemented; merged DP-EBM is the nearest stand-in.
- **Real data:** none. A non-synthetic fraud dataset would need the researcher to download it.

## What must not be claimed, whatever the result

Two independent replications; external validation; generality to real data, IEEE-CIS or data with
many inputs; robustness to other bank splits; that Base's +0.046 replicated (only a gain of at least
0.02 is tested); that FED-BIN beats a benchmark tuned on the variants; any privacy–utility trend;
anything about bank 1 or other single banks; closeness to the ceiling (no criterion was set);
novelty.

## What will not be done after results are seen

No change to the arms, the frozen settings, the overlap rule, the contrasts, the minimum gain or the
tests. No further method is tested on these test windows.
