# Uncertainty-aware differential privacy for federated banking fraud detection

Final-year project (BSc (Hons) Software Engineering). Five simulated banks train one fraud
detector together with the **Flower** federated-learning framework. In the federated protocol a
bank sends only its model update, accounting metadata and, in two of the arms, one noised
statistic. Each bank's training transactions are protected by differential privacy (ε ≤ 3 per
transaction at δ = 10⁻⁷ in the final comparison). The shared preprocessing was fitted centrally on
the pooled training rows and lies outside that guarantee (see "Privacy scope"). The project tests
two uncertainty-driven additions to private federated averaging:

* **Component 1 - uncertainty-adaptive clipping.** In DP-SGD every per-sample gradient is clipped
  to a bound C and Gaussian noise σC is added to the sum. Here a sample's bound is
  C·((1−λ) + λ·u), where u is its conformal (LAC) non-conformity score, one minus the probability
  of its true class. Confident rows (mostly legitimate) are clipped tighter, so rows the model finds
  hard (often fraud) carry a larger share of every noisy update. The bound never exceeds C, so the
  privacy accounting is unchanged.
* **Component 2 - uncertainty-weighted aggregation.** Each bank releases a Laplace-noised mean
  uncertainty of its validation rows; the server weights bank updates by size divided by that
  uncertainty plus a floor.

The final four-arm comparison and its conclusions are in
[`results/final/protocol_delta1e-7/FINAL_REPORT.md`](results/final/protocol_delta1e-7/FINAL_REPORT.md)
and in a dashboard. The answers to the midpoint viva points (three models, preprocessing
alternatives, splits, float precision) are in `results/revised/VERIFIED_RESULTS.md`, on the
earlier 72-component pipeline. The conformal review tier and the privacy attacks were also run on
that pipeline only. The final report lists what each stage covers.

## What is in the repository

```
src/
  preprocessing/   explore-transform-load pipeline: chronological split, imputation with missing flags,
                   frequency encoding, Yeo-Johnson + scaling, PCA (optional), bank partitioning
  federated/       flower_engine.py   Flower ServerApp, ClientApp and strategy (the framework)
                   client.py          one bank: local DP-SGD, accountant, uncertainty release
                   server.py          aggregation rules (size, uncertainty, clipped, trimmed mean, median)
                   common.py          configuration, research evaluator, EMA denoising, privacy ledger
                   simulation.py      in-process reference engine (tests and the Flower equivalence check)
  dp/              Opacus RDP accounting, budget-first noise calibration, adaptive-clipping optimiser
  conformal/       LAC/RAPS scores, class-conditional (Mondrian) calibration, review tier, cost model
  attacks/         membership inference (loss attack, offline LiRA), gradient inversion
  models/          FraudMLP, logistic regression, TabularResNet
flower_app/        the packaged Flower App (flwr run flower_app)
experiments/       every experiment; run_all.py runs the whole final phase
app/               Streamlit dashboard
results/final/     final-phase results; protocol_delta1e-7/ holds the final comparison (PROTOCOL.md,
                   FINAL_REPORT.md, RESULTS_TABLES.md, VERIFICATION.json)
docs/              reviews of the 480-feature experiment, the work order, and the midpoint comments
                   (SUPERVISOR_FEEDBACK.md; FINAL_REPORT.md records which of its evidence exists)
tests/             unit tests (python -m unittest discover -s tests)
```

`results/revised/` and the older folders in `results/` are kept unchanged as the record of the
midpoint and revision stages.

## Architecture

```mermaid
flowchart LR
    subgraph Bank["each bank = one Flower SuperNode (ClientApp)"]
        D[local folds: train / validation / calibration / test] --> T[DP-SGD with uncertainty-adaptive clipping]
        T --> A[RDP accountant kept in Flower node state]
        T --> U[Laplace-noised uncertainty statistic]
    end
    T -- clipped, noised update --> S[Flower ServerApp: FraudStrategy]
    U -- noised statistic --> S
    S -- global model --> T
    S --> E[EMA of global models: noise removal by post-processing]
    S --> R[research evaluator: validation each round, hold-out at the end]
    R --> C[conformal review tier: approve / block / analyst]
```

The **pipeline** is the offline data path (`src/preprocessing/pipeline.py`). The **framework** is the
federated system built on Flower 1.30's Message API: `FraudStrategy` subclasses
`flwr.serverapp.strategy.FedAvg`, sends each arm's settings in a `ConfigRecord`, aggregates the
banks' `ArrayRecord` updates with the project's rules and records per-round metrics; the
`ClientApp` trains one bank and keeps that bank's privacy accountant in `context.state`, so ε
composes over rounds although Flower re-creates client objects each round.

## Setup

1. Python 3.12 and `pip install -r requirements.txt` (CPU is enough; a run takes minutes).
2. Put the two labelled IEEE-CIS competition files in `data/raw/`:
   `train_transaction.csv` and `train_identity.csv`.

## Final comparison

A follow-up pivot study, `results/final/protocol_pivot/REPORT.md`, tested adaptive clipping on
borderline fraud after tuning on validation, with 10 fresh seeds. It found no significant effect.
It also explains why: per-sample gradient norms already scale with the uncertainty score; the
weighting statistic measures fraud prevalence; and SMOTE's privacy guarantee is void for real
frauds. To re-verify the four-arm runs below, restore
`results/final/protocol_delta1e-7/training_code_488628dd.zip` first.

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

## Reproduce everything

`run_all.py` is the full final-phase plan. It was not completed. Of its stages, only these have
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

## Evaluation protocol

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
| Training transactions | model weights after local DP-SGD; shard size, σ, sampling rate, steps, ε, round, wall time | (ε, δ)-DP per bank: Opacus RDP accounting over all local steps and rounds, add/remove adjacency, Poisson sampling, fresh noise. Final comparison: ε ≤ 3 at δ = 10⁻⁷ (≤ 1/(10·n) for every bank) |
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

Outside every guarantee:
- **Preprocessing:** imputer medians, frequency maps, Yeo-Johnson λs and scaler moments were
  fitted centrally on all banks' pooled training rows before the federation.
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
two PCA runs sent training diagnostics. See `results/final/federated/dataset_selection/ERRATUM.md`
and `docs/CLAUDE_REVIEW.md`.

## Limitations

* The banks are simulated by partitioning one public dataset; the shared preprocessing fit is
  centralised and outside the privacy accountant.
* The hold-out period was inspected during the midpoint study; the final protocol fixes every
  choice on validation data, but a fresh later window would strengthen claims about future data.
* Conformal coverage is guaranteed only for exchangeable data; the hold-out is later in time and
  its coverage is reported empirically.
* Benchmark runs use ordinary pseudo-random generators, not a cryptographically secure source,
  and do not establish deployment-grade privacy.

## Literature benchmark

Saran and Görür report tuned F1 of 0.395 ± 0.047 for DP-FedAvg on IEEE-CIS at reported
ε = 8.10 ± 5.30 with a stratified split and SMOTE; this project's chronological protocol and
per-transaction budget are stricter. [Primary paper](https://dergipark.org.tr/en/download/article-file/6007008)
