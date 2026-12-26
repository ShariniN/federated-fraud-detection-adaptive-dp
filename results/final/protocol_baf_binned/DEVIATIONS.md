# Binned private federation: deviations from the protocol

Recorded as they happen. None involves the test window.

1. **26 Dec 2026, grid stage.** The run `fedbin16_b1024_lr0.003_r20`, seed 2, never started:
   Ray's node timed out during start-up ("The current node timed out during startup ... the GCS
   has become overloaded", `logs/grid.log`) while this study and the benchmark study were both
   running on the laptop. No model or summary was written. It was run again with the same
   command, setting and seed (`logs/grid_rerun.log`, up to three attempts) before the selection
   rule was applied once to all 36 runs.
