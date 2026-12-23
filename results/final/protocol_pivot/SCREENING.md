# Pivot study: screening (validation only)

Pooled validation: 53,149 rows, 1,845 frauds; alert budget 1,062. Borderline set from the reference model (seed 99): 5,315 rows, 566 frauds (threshold 0.00607, radius 0.00485).

| ε | C | λ | validation AP | frauds at budget | borderline frauds at budget | borderline per seed (0, 1, 2) | training ε (max) |
|---|---|---|---|---|---|---|---|
| 3 | 1 | 0 | 0.4417 | 642.3 | 91.0 | 90, 92, 91 | 2.995 |
| 3 | 1 | 0.5 | 0.4378 | 636.3 | 82.7 | 76, 92, 80 | 2.995 |
| 3 | 1 | 1 | 0.4392 | 639.7 | 83.7 | 83, 88, 80 | 2.995 |
| 3 | 0.3 | 0 | 0.4365 | 633.0 | 83.0 | 79, 87, 83 | 2.995 |
| 3 | 0.3 | 0.5 | 0.4342 | 637.3 | 78.7 | 84, 79, 73 | 2.995 |
| 3 | 0.3 | 1 | 0.4347 | 632.7 | 80.0 | 75, 87, 78 | 2.995 |
| 3 | 0.1 | 0 | 0.4325 | 631.7 | 86.0 | 84, 84, 90 | 2.995 |
| 3 | 0.1 | 1 | 0.4328 | 625.0 | 74.0 | 66, 89, 67 | 2.995 |
| 1 | 1 | 0 | 0.4000 | 591.3 | 72.7 | 67, 85, 66 | 0.998 |
| 1 | 1 | 1 | 0.3902 | 580.3 | 61.3 | 61, 61, 62 | 0.998 |
| 1 | 0.3 | 0 | 0.4005 | 598.0 | 67.0 | 54, 75, 72 | 0.998 |
| 1 | 0.3 | 1 | 0.3972 | 583.0 | 61.3 | 59, 65, 60 | 0.998 |

## Selection (rule in PROTOCOL.md)

- ε = 3: baseline A* = C 1; method M* = C 1, λ 1 (AP guard passed); paired gain in borderline frauds -7.33
- ε = 1: baseline A* = C 1; method M* = C 0.3, λ 1 (AP guard passed); paired gain in borderline frauds -11.33

Confirmation at ε = 3: M* (C 1, λ 1) against A* (C 1), seeds 3-12.
