# Bank Account Fraud study: deviations from the protocol

Recorded as they happen. None involves the test window.

1. **26 Dec 2026, selection stage.** The federated run `fed_lr_b1024_lr0.003_r20`, seed 1,
   stopped when a Ray worker process died (`ActorDiedError` in `logs/fed_grid_a.log`); the
   process exited, so seed 2 of that setting was never started. No summary or model was written
   for either. Both were run again with the same command, setting and seeds
   (`logs/fed_grid_rerun.log`) before the selection rule was applied. The selection rule was
   applied once, after all 72 runs were complete.
2. **26 Dec 2026.** A second protocol for the same test window was recorded before any label was
   read; see the amendment at the end of `PROTOCOL.md`.
3. **26 Dec 2026, confirmation stage.** The federated run of the selected configuration
   (`fed_fraud_mlp_b1024_lr0.003_r40`), seed 12, failed at start-up: the secure-aggregation key
   exchange received no replies because the simulated banks had not started ("secure key setup: 0
   replies, 0 errors", `logs/fed_confirm.log`), while three federations were running on the laptop
   at once. No model was written. The first verification therefore failed (152/154 checks: seed 12
   missing). The run was repeated with the same setting and seed (`logs/fed_confirm_rerun.log`),
   the scoring jobs of seed 12 were completed, and verification was run again. No label had been
   read at any point.
4. **26 Dec 2026, after the analysis: later code changes.** The results were produced at project
   commit `96bbef3`. On 26 Dec, after the analysis, `src/federated/secure_aggregation.py` and
   `src/federated/flower_engine.py` gained an optional post-quantum key agreement
   (`../protocol_pq_secure_aggregation`). The default path is unchanged and tested, but the
   training-code hash changes, so re-running `verify` now fails its "training code unchanged"
   check by design. The `VERIFICATION.json` written before the analysis is the record.
