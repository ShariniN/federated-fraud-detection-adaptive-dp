# Is the model fair to older customers, and can its uncertainty be trusted?

Written and published on 2 January 2027, before any run of this protocol. Descriptive: month 5 of Bank Account Fraud (BAF) also chose FedBin's settings.

## Why

The project's midpoint report said that group fairness could not be measured, because IEEE-CIS has no demographic fields. BAF has the customer's age. The project also promised to
check how reliable the model's uncertainty is, and for the binned model (FedBin) that was never done. Two published results make both worth checking: private training can cost small groups more
than others (Bagdasaryan and Shmatikov 2019), and on BAF Base the best of 100 non-private LightGBM models, tested on months 6 and 7, had a flag ratio of about 0.3: honest older applicants were
flagged more than three times as often as younger ones (Jesus et al. 2022, section 4). That figure is the reference for the size of a gap here, though month and models differ.

## Design

- **Data:** the five banks of the FedBin study (by device type), BAF Base, trained on months 0 to 4, scored on month 5: 119,323 applications. No test window is opened. The customer's age comes
  from the original file, for month 5 rows only, and is matched by row number; the script checks the month and that the model's own age input rises with it.
- **Models, 10 seeds each, FedBin's frozen settings** (logistic regression, learning rate 0.003, 20 rounds, ε ≤ 3 per bank, δ = 1e-7):

| Model | Inputs | Training |
|---|---|---|
| none private | plain | private |
| bins private (FedBin) | 32 bins | private |
| both private | plain and bins | private |
| none plain, bins plain | plain; 32 bins | the same training without clipping or noise |
| bins private, no age | 32 bins, without the customer's age | private |

- **Fairness measure, from the dataset's authors:** customers over 50 against customers of 50 or under. The limit is set so that 5% of all honest customers are flagged. Compared is how often honest
  customers of each group are flagged. The limit is set on a random half of month 5 and used on the other half, then the other way round.
- **Reliability measures:** class-conditional conformal prediction sets at 90%, fitted on one half and checked on the other, as in the project's earlier studies: coverage of frauds and of honest
  customers, overall, by age group and by bank, and the share of applications sent to review. Also the gap between predicted probability and observed fraud rate in 15 equal groups.
- **Intervals** for fairness redraw seeds and the scoring rows (200 shared draws). Reliability is given as mean and spread over seeds.

## Readings, fixed now

- **Unequal:** the 95% interval of the log ratio of the two flag rates, over 50 to others, leaves out zero. The ratio is reported as "flagged so many times as often".
- **Bins, privacy, or removing age makes the gap wider (narrower):** the 95% interval of the change in the size of the log ratio is above (below) zero. Otherwise there is no clear change.
- **Reliable overall:** mean coverage of frauds and of honest customers is within 2 points of 90%. This is expected, because the two halves of one month are drawn at random, and it says little about
  later months.
- **Groups left out:** every age group or bank whose frauds are covered less than 85% of the time is named. The 90% guarantee is for all frauds together, not for a group.

Also reported, with no reading: how many frauds are caught in each age group at the 5% limit, and what happens to that if each age group gets its own limit.

**An unequal result is expected** and will be reported in full. Age is an input, older applicants have a higher fraud rate in BAF, as in the real data it was
made from, and nothing in the training asks for equality.

## Limits, known now

- One attribute, one cut, one month, one synthetic dataset. Nothing here shows how real customers would be treated.
- Equal flag rates are one meaning of fairness among several. A limit per age group uses the customer's age in the decision, which may not be lawful; it is shown to make the cost visible, not as advice.
- All models use the same learning rate, which was chosen for the binned model, so differences between encodings are differences between these settings.
- Taking the limits and conformal thresholds from private data would itself need privacy. Here they are computed without it, as an evaluation.

## Stop

With everything else, on 9 January 2027.
