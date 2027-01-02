# Attack: does the model give away whose transaction it was trained on?

Written and published on 2 January 2027, before any run of this protocol. No model of this study has been attacked yet on real data.

## Questions

1. Without privacy, does a model on binned inputs give away more about its training rows than the same model on plain inputs, above all about unusual rows? A bin that only
   one row falls in has a weight that only that row can move.
2. With the privacy used in this project (ε ≤ 3 per bank), is the attack close to guessing?
3. Does the noise in our training code match the ε we report, as far as an attack can tell?
4. Can a transaction be rebuilt from what its bank sends?

An earlier test of the project's older network on IEEE-CIS (`results/attacks/table_mia.md`) found almost nothing even without privacy (AUC 0.51). An attack that finds nothing
anywhere shows nothing, so this design has cases where it has to succeed.

## Design

- **Data:** Bank Account Fraud, months 0 to 4, for training; month 5 only for each model's average precision. No test window is opened.
- **Model:** the study's private federated logistic regression with its frozen settings: learning rate 0.003, batch 1024, 20 rounds, clipping bound 1, δ = 1e-7.
  Inputs: none (plain), bins (32 equal-width) and both (`protocol_both_bins`).
- **Part 1, five banks of about 44,000 rows,** each with about 76 frauds (bank 0 has more, because planted rows are labelled as frauds). 128 models for each of seven arms:
  plain training for the three inputs, clipping without noise for bins, and private training for the three inputs.
- **Rows attacked, all in bank 0.** For every model, a fair coin decides for each row whether it is in the training data. Everything else is fixed and known to the attacker,
  and so are the starting weights. This is a strong attacker on purpose.

| Group | Rows |
|---|---|
| ordinary | 400 real legitimate transactions |
| fraud | 150 real frauds |
| rare | up to 100 real rows with an input in a bin that at most 5 of the fixed rows use (the exact number is in `FACTS.json`). Rare under this binning, not unusual in general |
| planted | 40 made-up frauds, each with one input moved to a bin that no real row uses |
| worst | 4 made-up frauds with every input in such a bin |

- **What the attacker sees:** the final model, as every bank does; or bank 0's own updates in every round, which the server would see without secure aggregation.
- **Attack:** the likelihood-ratio attack of Carlini et al. (2022). For each row, two bell curves with one shared spread are fitted to other models, with and without the row, and
  the models left out are attacked. Part 1 does this in eight rounds, so every model is attacked once. Two signals: the row's margin under the change of the model; and, for binned
  inputs, the weights of the row's own bins, with rarer bins counting more.
- **Part 2, checking the noise:** one bank of about 4,092 rows with the four worst-case rows, private training at ε = 3, 3,000 models. The same is run with half and an eighth of the
  noise, which is **broken on purpose**. The signal is the margin in the bank's own updates. The curves are fitted on the first 1,500 models and the other 1,500 are attacked.
  Two checks are made:
  - **Ceiling.** The noise we account for allows no attack an AUC above a certain value, whatever it uses. It follows from the worst-case pair of distributions of Zhu, Dong and Wang
    (2022, theorems 10 and 11) and is found by simulation. Here it is about 0.65.
  - **Least ε.** From the clearest 10% of the guesses, the method of Steinke et al. (2023, corollary 5.4) gives a lower bound on the true ε with 95% confidence. δ is ignored in it,
    which moves it by less than 0.002.

- **Part 3, rebuilding a transaction** (added the same afternoon, before any run). One gradient step at the starting weights, for 250 frauds and 250 honest transactions, with plain and binned
  inputs. No model is trained. The attacker sees the sum of the clipped gradients and says which of the 32 bins each of the 18 inputs was in, by the most likely value given how common each bin is.
  Five views: the transaction alone without privacy; among 1,023 rows the attacker does not know, without noise; among 1,023 rows the attacker knows exactly, without noise; the same with
  this project's noise; and that last view repeated over a whole training (20 appearances, the noise of every step). The attacker is also told how strongly the row enters. The last view keeps the
  gradient fixed, so it is a simplified stand-in for training, in the attacker's favour. Compared with always answering the most common bin.

## Readings, fixed now

- **The attack works** if, without privacy and with bins, the planted rows are found with an AUC whose 95% interval is above 0.9 (bank 0's updates, own bins). If not, the whole of
  part 1 is reported as uninformative. This is nearly certain to hold, since such a weight moves only if the row is in; it shows that the code works. The planted rows are therefore also
  reported with the margin, for all three inputs.
- **Bins give away more** if, without privacy, the AUC on the rare rows is higher with bins than with plain inputs, 95% interval of the difference above 0 (bank 0's updates, margin,
  which both inputs have). If not, no such difference was shown.
- **Close to guessing** if, in a private arm, the upper end of the 95% interval of the AUC is below 0.55 for every group of real rows, signal and view. Every exception is listed next to
  the ceiling. **Frauds are likely to be an exception even if everything is right**: the ceiling in part 1 is about 0.64, and made-up frauds under similar privacy gave 0.58.
- **The noise check can see a fault** if, with half of the noise, the whole AUC interval is above the ceiling, and with an eighth of it also the least ε is above 3.
  **Our code passes** if, with the right noise, the AUC interval is not wholly above the ceiling and the least ε is at most 3. If it does not pass, the reported ε is wrong somewhere:
  every other run stops until the cause is found.

- **Rebuilding works** if, for the transaction alone and among known rows without noise, over 99% of the inputs are placed in the right bin. If not, part 3 is uninformative.
- **The noise prevents rebuilding here** if, in both private views and for both kinds of input, the attacker does not do better than the most common bin (the 95% interval over transactions
  of the difference is not above zero). Every view where it does better is named with its size.

Intervals come from redrawing the attacked models. They leave out the choice of rows, the fitting of the curves and the single set of starting weights, so they are too narrow. Also
reported: the share of rows caught at 1% and, where enough rows were out, at 0.1% false alarms; the planted and worst rows under privacy; each arm's average precision; the largest ε,
recomputed.

The attack code was practised on made-up data only. On made-up rows, 240 models gave an AUC of 0.58 with the right noise and 0.86 with a quarter of it. An independent review of this plan
found the design valid, and added the ceiling, the half-noise arm, the warning about frauds and the limits on the intervals. All of this was before any run.

## Limits, known now

- A least ε far below 3 is expected even if the code is right, because attacks are weaker than the guarantee. Passing rules out a fault about as large as the broken arms that are caught,
  not a small one.
- A failed attack is evidence about this attack. The guarantee comes from the proof and the accounting, not from here.
- One dataset, one model type, one set of settings. Each ε covers one transaction, not one customer.
- The value range of the bins is fixed in advance, but the scaling before it is fitted on pooled training rows, outside the privacy guarantee. This attack does not test that.

## What must not be claimed

- That privacy "removes" the leak. It limits it.
- That attacking models trained on rare rows, or auditing private training, is new. Only the comparison of binned with plain inputs on this kind of model was not found in our search.

## Stop

With everything else, on 9 January 2027.
