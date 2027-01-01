# Deviations from the protocol

Recorded as they happen. Entries 1 to 3 were written before any sealed label was read. The addendum
at the end was written after the single read (27 Dec 2026, 12:04:11) and says so.

1. **Ray start-up timeout, re-run (26 Dec 2026, 20:40).** The first attempt of variant I,
   `fedlr_raw_eps3`, seed 11, exited with code 1 after the Ray node timed out during start-up
   ("The current node timed out during startup ... the GCS has become overloaded"). No round ran
   and no summary was written. The queue's built-in retry repeated the same run with the same
   settings and seed, and the repeat finished with exit 0 at 20:42:59. Both attempts are in
   `variant_I/federated/fedlr_raw_eps3/seed_11/stdout.log`. This is the same infrastructure failure
   as deviation 1 in `protocol_baf` and `protocol_baf_binned`. DP noise is drawn fresh in every
   run, so the repeat is a new draw. Nothing about the run's outcome was known when it was
   repeated, because the failure happened before training started.

2. **Overnight stall in round 1, re-run (26–27 Dec 2026).** The first attempt of variant II,
   `fedbin_eps3`, seed 10, started at 22:03:43 and stalled in round 1: only 3 of the 5 bank
   nodes replied, and the server raised "round 1: 3/5 banks replied" at 00:32:45. The process
   then idled ("Queue timeout. No context received" at 03:55:56) and exited with code 1 at
   09:11:11. The long gaps suggest the laptop slept while the run was waiting. No round finished
   and no summary was written. The queue's retry repeated the same run with the same settings and
   seed, and the repeat finished with exit 0 at 09:13:41. Both attempts are in
   `variant_II/federated/fedbin_eps3/seed_10/stdout.log`. As with deviation 1, the failure
   happened before any model existed, so nothing about the outcome was known when the run was
   repeated.

3. **Scoring paused for a laptop restart (27 Dec 2026, 11:32).** All 90 runs had finished (exit 0).
   Scoring had stored variant I (every seed plus the own binned models) and variant II's own binned
   models when the operator stopped it so the laptop could be restarted. Every stored score file was
   then checked to load completely. After the restart, the same `score` command was run again. It
   skips any score file that already exists, so it continued with variant II seed 3. The resume is
   marked in `logs/score.log`. No sealed label had been read, and no setting changed.

## Addendum written after the sealed read

Written 27 Dec 2026, after the analysis had read the sealed labels at 12:04:11. It completes entry 3
with an event that happened before the read and was logged then in `logs/score.log`, but was left
out of entry 3.

- **The first resume after the restart did not start.** At about 11:41 the `score` command was run
  with the `python` on PATH. After the restart that was the tools virtual environment
  (`e:/FYP/.tools-venv`, MLflow and DVC only), and it stopped at `import torch`
  (`ModuleNotFoundError`) before scoring anything. The `verify` step chained after it failed the
  same way. At 11:42:15 the command was run again, with the experiment interpreter named explicitly
  (`C:/Users/<user>/AppData/Local/Programs/Python/Python312/python.exe`; torch 2.12.0+cpu,
  flwr 1.30.0, opacus 1.6.0, numpy 2.4.1, scikit-learn 1.8.0). It is the only interpreter on the
  machine with this stack, and it is the one the queue's runs used. Scoring finished at 12:02:53
  (exit 0). Verification passed 109/109 checks at 12:03. `analyse` ran once, at 12:04:03, with the
  same interpreter. The run summaries record only the Flower version (1.30.0), so the interpreter
  match rests on the stack being installed in this one Python only.

## Note on the log files, 1 January 2027

The Windows account name in file paths was replaced by `<user>` in the two `stdout.log` files cited in
entries 1 and 2. Nothing else in them changed, and no result or check reads them.
