# FedBin on real data: European Credit Card (confirmatory)

Protocol: `../PROTOCOL.md`. 340/340 checks passed before any scoring label was opened. 275,663 scoring rows, 473 frauds.

**Reading under the protocol: binning hurts.**

| FedBin minus | Mean AP | Wins / losses | Sign-flip p | 97.5% interval, rows and seeds | Passes (at least 0.02) |
|---|---|---|---|---|---|
| Logistic regression, unbinned | -0.1881 | 0 / 10 | 0.0020 | [-0.2248, -0.1464] | no |
| Neural network (BAF benchmark setting) | -0.1595 | 0 / 10 | 0.0020 | [-0.2017, -0.1161] | no |

Against the unbinned alternatives, on the same seeds (3, 4, 5): FedBin 0.4846; lr_003_40 0.7113, lr_01_20 0.7267, lr_4096_40 0.5553, mlp_003_20 0.5903, mlp_01_20 0.6881, mlp_01_40 0.7035. FedBin is not above every logistic regression alternative and not above every network alternative.

Share of the gap between the unbinned model and the non-private trees that FedBin closes: -1374%.

## All models

| Model | AP | SD over seeds | ROC-AUC | Frauds in top 0.2% | Frauds in top 2% | Seeds |
|---|---|---|---|---|---|---|
| **FedBin** (binned logistic regression) | 0.4831 | 0.0068 | 0.9467 | 258.2 | 375.8 | 10 |
| Logistic regression, unbinned | 0.6712 | 0.0032 | 0.8905 | 375.0 | 385.8 | 10 |
| Neural network (BAF benchmark setting) | 0.6426 | 0.0169 | 0.8888 | 357.3 | 368.9 | 10 |
| lr_003_40 | 0.7113 | 0.0053 | 0.9635 | 386.0 | 410.0 | 3 |
| lr_01_20 | 0.7267 | 0.0073 | 0.9587 | 387.7 | 413.3 | 3 |
| lr_4096_40 | 0.5553 | 0.0861 | 0.9156 | 302.0 | 383.0 | 3 |
| mlp_003_20 | 0.5903 | 0.0057 | 0.8669 | 330.3 | 351.3 | 3 |
| mlp_01_20 | 0.6881 | 0.0085 | 0.9132 | 365.3 | 381.0 | 3 |
| mlp_01_40 | 0.7035 | 0.0073 | 0.9152 | 371.0 | 382.3 | 3 |
| fedbin_003_40 | 0.5333 | 0.0058 | 0.9486 | 274.7 | 383.7 | 3 |
| fedbin_01_20 | 0.5949 | 0.0101 | 0.9454 | 312.0 | 383.7 | 3 |
| fedbin_noprivacy | 0.7640 | 0.0002 | 0.9404 | 378.0 | 409.0 | 2 |
| lr_noprivacy | 0.7454 | 0.0043 | 0.9723 | 386.0 | 417.0 | 2 |
| Pooled trees, no privacy (ceiling) | 0.6849 |  | 0.8803 | 350.0 | 377.0 | 1 |

## Time check: trained on day 1, scored on day 2 (descriptive)

| Model | AP | SD over seeds | ROC-AUC | Frauds in top 0.2% | Frauds in top 2% | Seeds |
|---|---|---|---|---|---|---|
| **FedBin** (binned logistic regression) | 0.3304 | 0.0203 | 0.9559 | 87.4 | 149.0 | 5 |
| Logistic regression, unbinned | 0.7480 | 0.0017 | 0.8815 | 156.0 | 161.0 | 5 |
| Neural network (BAF benchmark setting) | 0.5403 | 0.0949 | 0.8335 | 117.2 | 131.2 | 5 |
| Pooled trees, no privacy (ceiling) | 0.4079 |  | 0.7128 | 105.0 | 126.0 | 1 |
