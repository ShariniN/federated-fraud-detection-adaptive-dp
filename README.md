# Differentially private federated fraud detection with binned inputs

Final-year project (BSc (Hons) Software Engineering). Five simulated banks train one fraud
detector together with the **Flower** federated-learning framework. In the federated protocol a bank
never sends its transactions. Each bank's training rows are protected by differential privacy, and
secure aggregation lets the server see only the banks' combined model update. Accounting details such
as each bank's row count are still sent in clear.

## Main result

**FedBin** is the project's proposed method. Each continuous input is split into 32 equal-width
bins, and a logistic regression on those bins is trained with private federated averaging
(DP-FedAvg) and secure aggregation.

On the synthetic Bank Account Fraud (BAF) data, binning the inputs raised the private federated model's
average precision (AP) by 0.03 to 0.04 against the same model on unbinned inputs, and by 0.03 to
0.05 against the neural-network benchmark. The accounted privacy budget was the same: ε ≤ 3 per
bank at δ = 10⁻⁷.

Test-window AP over all five banks, mean of 10 seeds:

| Data | FedBin | Same model, unbinned inputs | Benchmark (neural network, DP-FedAvg) | Gain over the benchmark |
|---|---|---|---|---|
| Base | 0.1674 | 0.1235 | 0.1212 | +0.0462 |
| Variant I (replication) | 0.1471 | 0.1034 | 0.1014 | +0.0457 |
| Variant II (replication) | 0.1713 | 0.1436 | 0.1392 | +0.0321 |

- FedBin was ahead of the benchmark in 10 of 10 seeds on all three files. The Holm-adjusted p is
  0.0117 on Base and 0.0039 on each variant.
- The protocols were written before the test labels were opened, and each study opened them once.
  For the two variants every setting was frozen in advance.
- When 2% of transactions are flagged, FedBin catches 834.6 of the 2,878 frauds on Base, against
  701.7 for the benchmark (means over seeds).

Sources: [FedBin on Base](results/final/protocol_baf_binned/RESULTS.md),
[the benchmark study](results/final/protocol_baf/RESULTS.md) and
[the replication](results/final/protocol_baf_replication/RESULTS.md).

### On real card data the gain did not carry over

The same frozen settings were then tested once on the real European Credit Card dataset (275,663
transactions, 473 frauds, 5-fold cross-validation, 10 seeds, ε ≤ 3 per run). **Binning made the private
model worse there:**

| Model | AP | FedBin minus this model | 97.5% interval |
|---|---|---|---|
| FedBin | 0.4831 | | |
| Same model, unbinned inputs | 0.6712 | −0.1881 | −0.2248 to −0.1464 |
| Benchmark (neural network, DP-FedAvg) | 0.6426 | −0.1595 | −0.2017 to −0.1161 |

FedBin was behind in 10 of 10 seeds. Without privacy, at the same schedule, it was not behind (0.7640
against 0.7454, two seeds), so the loss appears only under private training. One possible reason is that
bins turn 29 weights into 928, each with its own noise, while each bank has about 76 training frauds and
the inputs already suit a linear model. That explanation has not been tested. Sources:
[results](results/final/protocol_real_data/ecc/RESULTS.md) and
[the plan, published before the first run](results/final/protocol_real_data/PROTOCOL.md). In the results
file, the pooled-tree row is not a true ceiling, because its settings came from BAF; the
"share of the gap" line there has no meaning for that reason.

### On IEEE-CIS, simple flags gave the same gain

An exploratory check on IEEE-CIS used only its training and validation rows (53,149 scored transactions,
1,845 frauds, 5 seeds, ε ≤ 3 per run). It gives estimates, not a verdict:

| Model | AP | FedBin minus this model | 97.5% interval |
|---|---|---|---|
| FedBin | 0.4346 | | |
| Same model, unbinned inputs | 0.4007 | +0.0339 | +0.0208 to +0.0470 |
| Same model, unbinned, plus a flag for each input's most common value | 0.4352 | −0.0006 | −0.0127 to +0.0100 |
| Neural network, BAF benchmark setting | 0.4371 | −0.0025 | −0.0221 to +0.0157 |
| Neural network, this project's IEEE-CIS setting | 0.4357 | −0.0011 | −0.0172 to +0.0128 |

Many of these inputs have one very common value, often a filled-in blank. The flags matched the whole gain,
so it cannot be put down to binning. [Results](results/final/protocol_real_data/ieee/RESULTS.md).

### When is binning worth it?

These results point in different directions, so a study of when bins help and when they hurt was planned and
published before its first run: [the plan](results/final/protocol_when_bins/PROTOCOL.md). It has no results yet.

### What this does not show

- **That binning helps in general.** The gain was measured on synthetic data from one generator. On real
  data it was a loss once, and once a gain that simpler flags matched.
- **Anything about the IEEE-CIS test rows.** They had already been used by the earlier studies below, so
  FedBin was never run on them.
- **Non-private trees trained on all banks' pooled data still score higher:** 0.1790 on Base,
  0.1622 on Variant I and 0.1909 on Variant II.
- **The parts are not new.** Uniform bins in private federated models
  ([Maddock et al. 2022](https://arxiv.org/abs/2210.02910)), private federated logistic regression
  on card fraud ([Byrd and Polychroniadou 2020](https://arxiv.org/abs/2010.05867)) and bin-based
  encodings for neural networks ([Gorishniy et al. 2022](https://arxiv.org/abs/2203.05556)) are all
  published. The contribution is the combination, its verified implementation and its measured
  effect.
- **The benchmark network was not given the same bins in these tests.** An exploratory check on
  validation data is set out in [`baf_mlp_bins/PLAN.md`](results/final/baf_mlp_bins/PLAN.md).
- **Some information is outside the privacy budget:** the shared preprocessing, the banks' sizes and
  the tuning. See "Privacy scope".

## All studies

| Study | Data | Outcome | Folder in `results/final/` |
|---|---|---|---|
| FedBin against the benchmark | BAF Base | positive, +0.0462 AP | `protocol_baf_binned` |
| Replication with frozen settings | BAF Variants I and II | held on both | `protocol_baf_replication` |
| Test on real data with frozen settings | European Credit Card | negative, −0.1881 AP against the unbinned model | `protocol_real_data` |
| The same settings, exploratory | IEEE-CIS validation rows | +0.0339 AP against the unbinned model, matched by simple flags | `protocol_real_data` |
| When is binning worth it? | BAF Base and made-up data | planned, no results yet | `protocol_when_bins` |
| Combining a bank's own model with the shared one | BAF Base | no gain | `protocol_baf` |
| Uncertainty-aware clipping and weighting | IEEE-CIS | no reliable gain over DP-FedAvg | `protocol_delta1e-7` |
| Tuned adaptive clipping, 10 new seeds | IEEE-CIS | no significant effect, with an explanation | `protocol_pivot` |
| Does a small bank gain from joining? | IEEE-CIS | beats training privately alone, but not the bank's own non-private trees | `protocol_federation_benefit` |
| Combining a bank's own model with the shared one | IEEE-CIS | inconclusive | `protocol_personalisation` |
| Secure aggregation | IEEE-CIS | exact aggregate, ε unchanged, 65/65 checks | `protocol_secure_aggregation` |
| Post-quantum key exchange | BAF Base | exact aggregate, ε unchanged, 80/80 checks | `protocol_pq_secure_aggregation` |

The project began with the uncertainty-aware ideas on IEEE-CIS. FedBin came later, from pilot runs
on the BAF data.

## What is in the repository

```
src/
  preprocessing/   IEEE-CIS pipeline: chronological split, imputation with missing flags,
                   frequency encoding, Yeo-Johnson + scaling, PCA (optional), bank partitioning
  federated/       flower_engine.py   Flower ServerApp, ClientApp and strategy (the framework)
                   secure_aggregation.py   pairwise masks; X25519 or hybrid post-quantum key exchange
                   client.py          one bank: local DP-SGD, accountant, uncertainty release
                   server.py          aggregation rules (size, uncertainty, clipped, trimmed mean, median)
                   common.py          configuration, research evaluator, EMA denoising, privacy ledger
                   simulation.py      in-process reference engine (tests and the Flower equivalence check)
  dp/              Opacus RDP accounting, budget-first noise calibration, adaptive-clipping optimiser
  conformal/       LAC/RAPS scores, class-conditional (Mondrian) calibration, review tier, cost model
  attacks/         membership inference (loss attack, offline LiRA), gradient inversion
  models/          FraudMLP, logistic regression, TabularResNet
flower_app/        the packaged Flower App (flwr run flower_app)
experiments/       every experiment; the baf_*.py scripts are the Bank Account Fraud studies
app/               Streamlit dashboard and the live presentation demo
results/final/     one folder per study, with its protocol, results, checks and run records
docs/              SUPERVISOR_FEEDBACK.md, the midpoint comments
tests/             unit tests (python -m unittest discover -s tests)
```

`results/revised/` and the older folders in `results/` are kept unchanged as the record of the
midpoint and revision stages.

## Architecture

```mermaid
flowchart LR
    subgraph Bank["each bank = one Flower SuperNode (ClientApp)"]
        D[local training rows] --> B[32 fixed equal-width bins per continuous input]
        B --> T[DP-SGD: clip each row's gradient, add noise]
        T --> A[RDP accountant kept in Flower node state]
        T --> M[secure aggregation: mask the update]
    end
    M -- masked, noised update --> S[Flower ServerApp: FraudStrategy]
    S -- global model --> T
    S --> R[research evaluator: validation each round]
```

The IEEE-CIS studies use the same framework without the binning step. Some of their arms add
uncertainty-adaptive clipping and a noised uncertainty statistic.

The **pipeline** is the offline data path (`src/preprocessing/pipeline.py`). The **framework** is the
federated system built on Flower 1.30's Message API: `FraudStrategy` subclasses
`flwr.serverapp.strategy.FedAvg`, sends each arm's settings in a `ConfigRecord`, aggregates the
banks' `ArrayRecord` updates with the project's rules and records per-round metrics; the
`ClientApp` trains one bank and keeps that bank's privacy accountant in `context.state`, so ε
composes over rounds although Flower re-creates client objects each round.

## Setup

1. Python 3.12 and `pip install -r requirements.txt` (CPU is enough; a run takes minutes).
2. Bank Account Fraud: download the suite from its Kaggle page and check the licence there. Put
   `Base.csv` in `data/baf/`, and `Variant_I.csv` and `Variant_II.csv` in `data/baf/variants/`. The
   data is not included here. Paper: [Jesus et al. 2022](https://arxiv.org/abs/2211.13358).
3. IEEE-CIS, for the earlier studies: put the two labelled competition files,
   `train_transaction.csv` and `train_identity.csv`, in `data/raw/`.

## Reproduce the FedBin studies

Each bank is one value of `device_os`. Months 0 to 4 are training data, month 5 is validation, and
months 6 and 7 are the sealed test window.

```powershell
python experiments/baf_prepare.py                            # five banks; the test window is stored separately
python experiments/baf_binned.py prepare                     # binned training and validation folds
python experiments/baf_binned.py fed --config 4 --seeds 0-2  # one of the 12 settings (0 to 11)
python experiments/baf_replication.py prepare                # variant folds, without rows that duplicate Base
python experiments/baf_replication.py queue                  # the replication's runs, one at a time, resumable
```

The full command order is at the top of `baf_study.py`, `baf_binned.py` and `baf_replication.py`.
Before repeating a study:

- Use a copy of the repository. Finished runs are skipped, and `verify` and `analyse` overwrite the
  recorded files.
- Expect small differences, because the privacy noise is drawn fresh in every run.
- Do not test a new idea on these test windows. All three have been read.

## Earlier studies on IEEE-CIS

These tested two uncertainty-driven additions to private federated averaging:

* **Component 1 - uncertainty-adaptive clipping.** In DP-SGD every per-sample gradient is clipped
  to a bound C and Gaussian noise σC is added to the sum. Here a sample's bound is
  C·((1−λ) + λ·u), where u is its conformal (LAC) non-conformity score, one minus the probability
  of its true class. The bound never exceeds C, so the privacy accounting is unchanged.
* **Component 2 - uncertainty-weighted aggregation.** Each bank releases a Laplace-noised mean
  uncertainty of its validation rows; the server weights bank updates by size divided by that
  uncertainty plus a floor.

Neither helped reliably. `results/final/protocol_pivot/REPORT.md` tested tuned adaptive clipping on
borderline fraud with 10 fresh seeds, found no significant effect, and explains why:

- per-sample gradient norms already scale with the uncertainty score, so the new bound adds little;
- the weighting statistic measures how common fraud is at a bank;
- SMOTE voids the privacy guarantee for real frauds.

The answers to the midpoint viva points (three models, preprocessing alternatives, splits, float
precision) are in `results/revised/VERIFIED_RESULTS.md`, on the earlier 72-component pipeline. The
conformal review tier and the privacy attacks were run on that pipeline only.

The hold-out of this dataset is now frozen: no further model is tuned on it or tested against it.
The IEEE-CIS commands below are kept as the record of how the runs were made.

### Final comparison

The conclusions are in
[`FINAL_REPORT.md`](results/final/protocol_delta1e-7/FINAL_REPORT.md). To re-verify these runs,
restore `results/final/protocol_delta1e-7/training_code_488628dd.zip` first.

Four arms: A DP-FedAvg, B adaptive clipping, C uncertainty weighting and D both components. All
use the 480-feature data, the same banks and folds, seeds 0-2, 20 rounds through Flower, C = 1,
training ε ≤ 3 per bank at δ = 10⁻⁷, and federated monitoring off. The design was fixed in
`results/final/protocol_delta1e-7/PROTOCOL.md` before training. 12/12 runs pass 185/185
verification checks.

Hold-out results, mean over 3 seeds:

| Arm | Hold-out AP | Validation-tuned F1 | Frauds in 1,181 alerts |
|---|---|---|---|
| A | 0.4233 | 0.4313 | 728.7 |
| B | 0.4229 | 0.4314 | 735.0 |
| C | 0.4160 | 0.4208 | 715.3 |
| D | 0.4269 | 0.4353 | 731.7 |

No arm reliably beats A; the Holm-adjusted p is 1.00, and 3 seeds cannot reach p < 0.25. C trails
A in every seed. See `FINAL_REPORT.md` for the reasons and the limits.

```powershell
python experiments/run_queue.py --plan engine_check --actors 1   # 3-round Flower vs in-process check
python experiments/verify_final_protocol.py engine-check
python experiments/run_queue.py --plan final4 --actors 1         # the 12 runs (about 6.5 min each)
python experiments/verify_final_protocol.py runs
$env:FYP_RESULTS_ROOT = "results/final/protocol_delta1e-7"
python experiments/evaluate_federated.py --seeds 0 1 2 --bootstrap 1000
Remove-Item Env:FYP_RESULTS_ROOT
python experiments/final_protocol_tables.py
```

### The IEEE-CIS plan

`run_all.py` is the full final-phase plan for IEEE-CIS. It was not completed. Of its stages, only these have
results:
- preprocessing and exploratory analysis;
- representation and clipping selection;
- 8 single-seed centralised runs;
- the final comparison above.

`FINAL_REPORT.md` lists the stages that are missing.

```powershell
python experiments/run_all.py            # the complete final phase, resumable (about a day of CPU)
python experiments/run_all.py --dry-run  # list the stages
```

`run_all.py` runs two streams. Every stage skips work that already exists, so re-running it after an
interruption (for example the laptop sleeping or running out of battery) continues where it stopped.
Keep the computer on mains power. The individual steps, in order:

| Step | Command |
|---|---|
| Preprocessing (stage 1 once, then three representations on identical banks) | `python src/preprocessing/pipeline.py --stage prepca` then `--stage represent --components 72 \| 128 \| none` |
| Validate the data invariants | `python experiments/validate_pipeline.py` |
| Exploratory analysis | `python experiments/eda.py` |
| Choose the representation, then the clipping bound | `python experiments/run_queue.py --plan dataset`, `python experiments/select_config.py dataset`, same for `clip` |
| Main federated arms (6 seeds) and references | `python experiments/run_queue.py --plan main` |
| Component 1 dose-response, then the corrected full system | `--plan lambda`, `select_config.py lambda`, `--plan d2`, `select_config.py system` |
| Flower vs in-process equivalence | `python experiments/run_queue.py --plan equivalence` |
| Hold-out evaluation and conformal review tier | `python experiments/evaluate_federated.py` (and `--ema`), `python experiments/run_conformal.py` |
| Sweeps, malicious banks, second model | `--plan sweeps`, `--plan robustness`, `--plan models` |
| Centralised studies (models, imbalance, outliers, noise) | `python experiments/central_study.py run` then `report` |
| Centralised and local-only baselines | `python experiments/run_baselines.py --seeds 0 1 2` |
| Privacy attacks | `python experiments/run_attacks.py` |
| Compiled report | `python experiments/final_report.py` -> `results/final/RESULTS.md` |

## Run the framework directly

```powershell
# one arm and seed through Flower's simulation engine (what the experiment queue uses)
python experiments/run_flower.py --config experiments/configs/full_system.yaml --seed 0 --rounds 20

# the packaged Flower App with the Flower CLI (starts a local SuperLink automatically)
$env:PYTHONUTF8 = "1"
flwr run flower_app --stream
flwr run flower_app --stream --run-config "config='experiments/configs/baseline_dp_fedavg.yaml' num-server-rounds=5"
```

Set `project-root` in `flower_app/pyproject.toml` to this folder's absolute path if it moves.

## Dashboard

```powershell
streamlit run app/dashboard.py
```

Pages follow the research pipeline: data and its problems, preprocessing, detection models, class
imbalance, noise added and removed, federated results (with bank weights, the adaptive-clipping
mechanism, sweeps and the engine check), privacy and attacks, uncertainty and review, malicious
banks, a live demo (triage a hold-out transaction; start a short federation and watch it train)
and the experiment status.

The "Run a federation" tab starts its run through `experiments/live_demo.py`, which takes the
engine's hold-out-free path: the frozen chronological hold-out is never loaded and no bank's test
or calibration fold is scored. Its chart shows the shared model on the banks' validation folds.
Arms that average by bank size can be run with secure aggregation switched on.

### Live presentation demo

```powershell
python app/live/server.py
```

Opens a local page (http://127.0.0.1:8765, no internet needed) with an animated diagram of the
five banks and the server, driven by a real Flower run on this machine:

- **Start live run**: standard private federated averaging for 3 or 5 rounds, with or without
  secure aggregation. Five rounds take about two and a half minutes. Each round is animated when
  it finishes, with the score on the validation folds, each bank's privacy spent, its noise and
  its weight read from the run's own `history.json`.
- **Replay recorded run**: plays back the 20-round run of 23 December from
  `results/final/protocol_secure_aggregation` (seed 0), labelled as recorded. Use it if a live
  run fails. `http://127.0.0.1:8765/?replay` opens straight into it.

The demo uses the same hold-out-free launcher as the dashboard tab. A demo run writes to
`results/final/live_demo` (ignored by git) and is never used as a result. The server listens on
127.0.0.1 only and uses the standard library only. Tests: `tests/test_live_demo.py`.

## Evaluation protocol of the IEEE-CIS comparison

* Chronological split: the earliest 90% of transactions form the five banks (70% train, 10%
  validation, 5% conformal calibration, 15% local test, roles assigned before any fitting); the
  latest 10% (59,054 transactions) is the hold-out.
* Every choice (representation, clipping bound) used validation data only. Hold-out metrics are
  computed for every run, but no selection step reads them.
* Final comparison (`results/final/protocol_delta1e-7/PROTOCOL.md`): arms A, B, C and D with 3
  matched seeds.
* Pre-declared outcomes:
  - hold-out AP (primary);
  - F1 at the threshold that maximises F1 on pooled validation;
  - frauds caught at exactly 1,181 alerts.
* Confirmatory tests: D versus A (the proposal's hypothesis) and B versus A (RQ3) on hold-out AP.
  Each uses an exact paired sign-flip test, Holm-adjusted. C versus A is exploratory.
* Also reported, as exploratory: ROC-AUC, recall at 1% FPR, false alerts, share of fraud dollars
  caught, and borderline-fraud recall (defined around arm A seed 0's threshold, so not neutral
  between arms). A transaction-level bootstrap interval reflects test-set sampling only.
* Designed but not run: the corrected weighting C2/D2, the λ dose-response, sweeps and 6-seed
  replication. EMA checkpoints are saved in every final run but have not been scored on the
  hold-out.

## Privacy scope

Guarantees are stated per data role, because the two mechanisms cover different transactions under
different neighbouring relations. They are not combined into one number. Each run's `privacy.json`
(ledger version 2) records the same structure.

| Data role | What a bank sends to the server | Guarantee |
|---|---|---|
| Training transactions | model weights after local DP-SGD; shard size, σ, sampling rate, steps, ε, round, wall time | (ε, δ)-DP per bank: Opacus RDP accounting over all local steps and rounds, add/remove adjacency, Poisson sampling, fresh noise. IEEE-CIS final comparison and the Bank Account Fraud studies: ε ≤ 3 at δ = 10⁻⁷ (≤ 1/(10·n) for every bank) |
| Validation transactions, uncertainty-weighted arms (C, D) | one Laplace-noised mean LAC score per round | pure ε-DP, ε_u per round with basic composition (20 × 0.05 = 1.0); replacement adjacency with the fold size m treated as public (the C2/D2 variants, implemented but not run, use the legitimate-row count as m) |
| Validation transactions, other arms | nothing | not released |
| Validation transactions, if Flower federated evaluation is on | un-noised AP and ROC-AUC every round | **none**; disabled in the final comparison |
| Calibration and test transactions | nothing | not released |

### Secure aggregation (optional)

With `run_flower(..., secure_agg=True)` each bank sends its update only in masked form. The masks
come from X25519 key agreement, HKDF-SHA256 round keys and the ChaCha20 cipher, and they cancel when
the server adds all five uploads. The server therefore learns the size-weighted average and not
any single bank's update. Training-time ε is unchanged, because each bank still adds its own DP
noise before masking.

The verification run passed 65 of 65 checks (`results/final/protocol_secure_aggregation/`):

- the decoded aggregate was within 2 × 10⁻⁶ of the exact average in every round;
- σ, sampling rate, steps and ε were identical with and without it;
- uploads stayed the same size;
- key setup took about 13 seconds per run.

Its assumptions:

- an honest-but-curious server, with keys relayed without authentication;
- every bank answers every round;
- one bank's update stays hidden against the server colluding with up to three of the other four
  banks;
- accounting metadata, and the count of clipped values, are still sent in clear;
- size-weighted averaging only.

`secure_agg='hybrid'` adds ML-KEM-768 to the X25519 key exchange, so recorded traffic stays
protected if X25519 is later broken by a quantum computer. It adds about 17 KB of key-setup traffic
per run (`results/final/protocol_pq_secure_aggregation/`, 80 of 80 checks). The library is a
pure-Python research implementation and is not suitable for production.

Outside every guarantee:
- **Preprocessing:** imputer medians, frequency maps, Yeo-Johnson λs and scaler moments were
  fitted centrally on all banks' pooled training rows before the federation.
- **Bank sizes and tuning:** each bank's training-row count is sent in clear, and settings were
  chosen by comparing validation scores without spending any budget.
- **The offline research evaluator:** in the simulation, the server process reads every bank's
  validation and test folds and the hold-out, to compute monitoring curves, thresholds,
  `local_eval.json` and `holdout.json`.
- **Bank-side diagnostic logs:** training loss and clipping statistics, written to the run
  folder for analysis and never sent in a Flower message.

Every guarantee is per transaction, not per customer: one customer may have many transactions,
possibly at several of the simulated banks. Interpolative over-sampling (SMOTE and variants) is
excluded from private training, because one real transaction shapes many synthetic rows, which
voids the per-transaction bound.

Runs made before 6 Dec 2026 used ledger version 1, which reported a single `per_transaction_epsilon`
at δ = 10⁻⁵. The representation-selection runs also sent validation fraud counts, and seed 0 of the
two PCA runs sent training diagnostics. See `results/final/federated/dataset_selection/ERRATUM.md`.

## Limitations

* The banks are simulated by partitioning public datasets; the shared preprocessing fit is
  centralised and outside the privacy accountant.
* The Bank Account Fraud results cover one synthetic generator, one way of forming the banks and 51
  inputs.
* The IEEE-CIS hold-out period was inspected during the midpoint study; the final protocol fixes every
  choice on validation data, but a fresh later window would strengthen claims about future data.
* Conformal coverage is guaranteed only for exchangeable data; the hold-out is later in time and
  its coverage is reported empirically.
* Benchmark runs use ordinary pseudo-random generators, not a cryptographically secure source,
  and do not establish deployment-grade privacy.

## Note on the record

On 1 January 2027 the Windows account name in file paths was replaced by `<user>` in 12 log files.
Nothing else in those logs changed.

## Literature benchmark

Saran and Görür report tuned F1 of 0.395 ± 0.047 for DP-FedAvg on IEEE-CIS at reported
ε = 8.10 ± 5.30 with a stratified split and SMOTE; this project's chronological protocol and
per-transaction budget are stricter. [Primary paper](https://dergipark.org.tr/en/download/article-file/6007008)
