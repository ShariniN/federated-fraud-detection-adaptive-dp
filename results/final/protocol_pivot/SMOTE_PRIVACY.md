# Why SMOTE cannot be compared at an equal privacy budget

**SMOTE's reported ε does not protect the real fraud transactions.** The centralised DP-SGD run
with SMOTE (`../central/runs/full__fraud_mlp__smote__dp__gaussian__s0.json`, 480 features, seed
0) reports ε = 0.93 at δ = 10⁻⁵, which looks like a strong guarantee. The accountant counts every
training row as one person, but SMOTE builds each synthetic fraud from two real ones.

**How much each real fraud is reused.**
- The run's training set has 11,806 real frauds and 85,103 synthetic ones (sampling strategy 0.3,
  k = 5).
- Each synthetic row is made from one base fraud and one of its nearest fraud neighbours.
- So, on average, each real fraud shapes 2 × 85,103 / 11,806 ≈ 14.4 synthetic rows. Hub frauds
  shape more.

**The effect on the guarantee.**
- Removing one real fraud changes about 15 training rows.
- Under group privacy, an (ε, δ) guarantee for one row gives at best (gε, g·e^{(g−1)ε}·δ) for g
  rows:

| Rows changed (g) | ε | δ |
|---|---|---|
| 2 | 1.86 | 5.1 × 10⁻⁵ |
| 5 | 4.65 | 2.1 × 10⁻³ |
| 10 | 9.29 | 0.43 |
| 15 (the average real fraud) | 13.9 | 67, so no guarantee |

**Conclusion.** For a typical real fraud the guarantee is vacuous. "SMOTE at the same ε" is
therefore not a like-for-like comparison. Saran and Görür (2026) state the same problem: their ε
is "exact for post-SMOTE training records but constitute[s] lower bounds for the original
minority records". They call a per-client accounting that includes SMOTE's amplification an open
problem.

**What this means for the thesis.** Adaptive clipping changes only how each real row's gradient
is clipped, never how many rows there are. Its ε is the true per-transaction guarantee, because
the bound never exceeds C. That is the sense in which it is a *privacy-valid* way to handle
imbalance. SMOTE is reported only at its nominal budget, with this caveat.
