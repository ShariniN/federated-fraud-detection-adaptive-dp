# Binned private federation: deviations from the protocol

Recorded as they happen. None involves the test window.

1. **26 Dec 2026, grid stage.** The run `fedbin16_b1024_lr0.003_r20`, seed 2, never started:
   Ray's node timed out during start-up ("The current node timed out during startup ... the GCS
   has become overloaded", `logs/grid.log`) while this study and the benchmark study were both
   running on the laptop. No model or summary was written. It was run again with the same
   command, setting and seed (`logs/grid_rerun.log`, up to three attempts) before the selection
   rule was applied once to all 36 runs.
2. **26 Dec 2026, after the analysis: the no-privacy ceiling is not a ceiling.** On the test
   window FedBin's schedule without clipping or noise scored below FedBin with privacy (pooled AP
   0.1536 against 0.1674; lower at every bank but bank 3). Both use the same optimiser (Adam,
   learning rate 0.003); the no-privacy run drops clipping, noise and Poisson sampling together.
   On the validation month (not the test window) the same pattern appears: pooled validation AP of
   the no-privacy run peaks near round 5 (0.174, seed 3) and declines to 0.163 by round 20, while
   the private run rises to about 0.17 and stays there; mean over seeds 3-12 at bank 1, 0.180
   without privacy against 0.234 with it. The schedule was selected for the private run and is not
   tuned for the non-private one, which over-trains. The "cost of privacy" contrast in
   RESULTS.md therefore does not measure the cost of privacy, and nothing here supports a claim
   that privacy is free or that FedBin beats a non-private binned model. Hypothesis (untested):
   per-sample clipping caps the influence of high-error rows and acts as regularisation. Nothing
   was re-run or re-scored on the test window.
3. **26 Dec 2026, after the analysis: later code changes.** The results were produced at project
   commit `96bbef3`. On 26 Dec, after the analysis, `src/federated/secure_aggregation.py` and
   `src/federated/flower_engine.py` gained an optional post-quantum key agreement
   (`../protocol_pq_secure_aggregation`). The default path is unchanged and tested, but the
   training-code hash changes, so re-running `verify` now fails its "training code unchanged"
   check by design. The `VERIFICATION.json` written before the analysis is the record.
