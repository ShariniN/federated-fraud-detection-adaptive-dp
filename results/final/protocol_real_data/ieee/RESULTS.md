# FedBin on real data: IEEE-CIS validation folds (exploratory)

Protocol: `../PROTOCOL.md`. 57/57 checks passed before any scoring label was opened. 53,149 scoring rows, 1,845 frauds.

**Reading under the protocol: exploratory: estimates only, no verdict.**

| FedBin minus | Mean AP | Wins / losses | Sign-flip p | 97.5% interval, rows and seeds | Passes (at least 0.02) |
|---|---|---|---|---|---|
| Logistic regression, unbinned | +0.0339 | 5 / 0 | not tested | [+0.0208, +0.0470] | not tested |
| Logistic regression plus a most-common-value flag (spike control) | -0.0006 | 3 / 2 | not tested | [-0.0127, +0.0100] | not tested |
| Neural network (BAF benchmark setting) | -0.0025 | 2 / 3 | not tested | [-0.0221, +0.0157] | not tested |
| Neural network (this project's IEEE-CIS setting, unclipped inputs) | -0.0011 | 3 / 2 | not tested | [-0.0172, +0.0128] | not tested |

Against the unbinned alternatives, on the same seeds (3, 4, 5): FedBin 0.4360; lr_003_40 0.4209, lr_01_20 0.3763, lr_4096_40 0.3882, lr_asis 0.4190, mlp_asis 0.4312. FedBin is above every logistic regression alternative and above every network alternative.

Share of the gap between the unbinned model and the non-private trees that FedBin closes: 17%.

## All models

| Model | AP | SD over seeds | ROC-AUC | Frauds in top 0.2% | Frauds in top 2% | Seeds |
|---|---|---|---|---|---|---|
| **FedBin** (binned logistic regression) | 0.4346 | 0.0071 | 0.8329 | 103.4 | 638.6 | 5 |
| Logistic regression, unbinned | 0.4007 | 0.0066 | 0.8077 | 98.8 | 610.0 | 5 |
| Logistic regression plus a most-common-value flag (spike control) | 0.4352 | 0.0057 | 0.8308 | 103.0 | 636.4 | 5 |
| Neural network (BAF benchmark setting) | 0.4371 | 0.0114 | 0.8597 | 104.4 | 627.0 | 5 |
| Neural network (this project's IEEE-CIS setting, unclipped inputs) | 0.4357 | 0.0068 | 0.8491 | 104.4 | 634.0 | 5 |
| lr_003_40 | 0.4209 | 0.0043 | 0.8251 | 100.0 | 621.7 | 3 |
| lr_01_20 | 0.3763 | 0.0049 | 0.7805 | 101.0 | 578.3 | 3 |
| lr_4096_40 | 0.3882 | 0.0026 | 0.7954 | 94.7 | 602.3 | 3 |
| lr_asis | 0.4190 | 0.0076 | 0.8156 | 100.0 | 630.3 | 3 |
| mlp_asis | 0.4312 | 0.0050 | 0.8510 | 105.0 | 627.0 | 3 |
| fedbin_noprivacy | 0.5145 | 0.0017 | 0.8762 | 102.5 | 722.0 | 2 |
| lr_noprivacy | 0.4665 | 0.0024 | 0.8707 | 100.5 | 676.0 | 2 |
| Pooled trees, no privacy (ceiling) | 0.5983 |  | 0.9081 | 104.0 | 831.0 | 1 |

## AP per bank (descriptive)

| Model | Bank 0 | Bank 1 | Bank 2 | Bank 3 | Bank 4 |
|---|---|---|---|---|---|
| **FedBin** (binned logistic regression) | 0.4872 | 0.6239 | 0.3606 | 0.1947 | 0.3873 |
| Logistic regression, unbinned | 0.4846 | 0.5974 | 0.3227 | 0.2108 | 0.3483 |
| Logistic regression plus a most-common-value flag (spike control) | 0.4904 | 0.6222 | 0.3911 | 0.2118 | 0.3884 |
| Neural network (BAF benchmark setting) | 0.5092 | 0.6318 | 0.3744 | 0.2257 | 0.3914 |
| Neural network (this project's IEEE-CIS setting, unclipped inputs) | 0.5165 | 0.6288 | 0.3622 | 0.2009 | 0.3895 |
