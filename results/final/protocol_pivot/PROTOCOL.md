# Pivot study: protocol

Recorded 21 Dec 2026, **before any run of this protocol started**. The machine-readable copy is
`protocol.json`. Code hash `53aecfbb2527bda672a2888a34e0bd0828694d437f0fb023f555c4b12119f567`
(55 files). Fold hash `cfc93209…`, the same banks and folds as the final comparison.

## Why this study exists

The final four-arm comparison (`../protocol_delta1e-7/FINAL_REPORT.md`) found no reliable gain on
hold-out AP. The supervisor allows a change of direction if it is backed by evidence (21 Dec
2026). Two pieces of evidence, both measured **before** this protocol and without the hold-out,
shape it.

1. **Corrected uncertainty weighting is a no-op on these data.**
   - I recomputed the benign-row mean LAC score from the six A and C checkpoints of the final
     comparison. It is 0.0011–0.0026 at every bank, far below the weighting floor of 0.05.
   - The resulting weights equal the size weights to three decimals (bank 1: 0.116).
   - The Laplace noise on the release (scale 1/(m·0.05), about 0.013 for bank 3) is larger than
     that signal.
   - C2 and D2 are therefore not run. Uncertainty-weighted aggregation is reported as a negative
     finding:
     - the marginal statistic measures fraud prevalence;
     - the benign statistic carries no usable signal.
2. **Adaptive clipping barely acts at C = 1, and a smaller C should let it act.**
   - On 20,000 training rows (4,000 per bank) under the A seed-0 checkpoint, the log per-sample
     gradient norm correlates 0.986 with the log LAC score.
   - Confident rows already have tiny gradients, so shrinking their bound rarely binds.
   - Simulated on those gradients, raising λ from 0 to 1 moves the fraud share of the clipped
     signal from 0.67 to 0.72 at C = 1, from 0.43 to 0.54 at C = 0.3, and from 0.24 to 0.40 at
     C = 0.1.

## The question

Does uncertainty-adaptive clipping catch more borderline fraud than standard private federated
averaging (RQ3 of the proposal) when both are tuned on validation data? Both run at the same
privacy budget.

## Fixed settings

These match the final comparison:
- **Data:** `data/final/full` (480 features), 5 banks and the same folds.
- **Training:** 20 rounds through Flower, δ = 10⁻⁷ per bank, monitoring disabled, FraudMLP and
  Adam 10⁻³.
- **Seeds:** within each seed, every configuration shares its initial weights.

A configuration is (C, λ, ε). λ = 0 is standard DP-FedAvg (arm A).

## The borderline set

The set is reference-based, and the reference model is never one of the compared runs.

- **Reference R:** A with C = 1 and ε = 3, at seed 99 (`reference/`).
- **Band:**
  - τ_R is R's F1-optimal threshold on the pooled validation folds.
  - r is the 10th percentile of |p_R − τ_R| over the validation rows.
  - A row is borderline if |p_R − τ_R| ≤ r, with the same τ_R and r on validation and on the
    hold-out.
- **Outcome: borderline frauds caught at budget.** Among each scored model's top ⌊0.02 × n⌋
  rows (ties keep row order), the number of frauds that are in the borderline set. This needs no
  threshold, so arms cannot gain by simply alerting more.

## Stage 1: screening (validation only; the hold-out is not read)

Seeds 0, 1 and 2. New runs, in (C, λ, ε) form:
- at ε = 3: (1, 1, 3), (0.3, 0, 3), (0.3, 0.5, 3), (0.3, 1, 3), (0.1, 0, 3) and (0.1, 1, 3);
- at ε = 1: (1, 0, 1), (1, 1, 1), (0.3, 0, 1) and (0.3, 1, 1).

Reused, identical settings: (1, 0, 3) = arm A and (1, 0.5, 3) = arm B of the final comparison.

**Selection rule.** For each ε, on pooled validation, as means over seeds 0–2:

1. **Baseline A*_ε:** the λ = 0 configuration with the highest validation AP. Ties within 0.002
   go to the larger C.
2. **Method M*_ε:** the λ > 0 configuration with the most borderline frauds caught at budget,
   among those whose validation AP is at least AP(A*_ε) − 0.005. If none qualifies, take the
   λ > 0 configuration with the highest validation AP.
3. **Gain_ε:** the seed-paired mean of M*_ε − A*_ε in borderline frauds at budget.
4. **Confirmation budget:** confirm at the ε with the larger Gain_ε. Ties go to ε = 3.

The confirmation runs **whatever the screening shows**, including a gain of zero or less, and its
result is reported either way. The selection is written to `selection.json` before any
confirmation run.

## Stage 2: confirmation (the only test that reads the hold-out)

- **Runs:** fresh seeds 3–12 (10 seeds); M* and A* at the chosen ε; 20 runs.
- **Primary outcome:** borderline frauds caught at 1,181 alerts on the hold-out, M* − A*.
  - Test: exact two-sided paired sign-flip test over the 10 seeds, α = 0.05.
  - This is the only confirmatory test, so no correction for multiple tests is applied.
- **Secondary outcomes** (descriptive):
  - hold-out AP;
  - all frauds caught at 1,181 alerts;
  - F1 at the validation-tuned threshold;
  - borderline frauds caught at budget on validation.
- **No further tuning after stage 2.**

## Disclosed limitations

- The borderline hypothesis came from inspecting this hold-out in the final comparison (seeds
  0–2). The confirmation reuses the same hold-out rows, with fresh training seeds.
- The reference model has arm A's configuration. It is not one of the compared runs, but it may
  share A's view of which rows are hard.
- SMOTE is not compared at an "equal true budget": no valid per-record accounting for SMOTE
  exists, because one real fraud shapes many synthetic rows (Saran and Görür 2026 call this an
  open problem). SMOTE is discussed at its nominal budget, with that caveat.
