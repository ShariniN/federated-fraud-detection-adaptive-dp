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
