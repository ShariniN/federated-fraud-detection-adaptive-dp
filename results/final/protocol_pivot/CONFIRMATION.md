# Pivot study: confirmation (hold-out)

72/72 verification checks passed. ε = 3; A* = C 1 (λ 0); M* = C 1, λ 1. Seeds 3-12. Hold-out borderline set: 5,672 rows, 611 frauds.

| outcome | A* | M* | M* − A* | wins/losses | sign-flip p |
|---|---|---|---|---|---|
| borderline frauds at 1,181 alerts (PRIMARY) | 58.3 | 62.9 | +4.6 | 7/2 | 0.1719 |
| hold-out AP | 0.4266 | 0.4205 | -0.0061 | 3/7 | 0.1250 |
| all frauds at 1,181 alerts | 732.5 | 723.2 | -9.3 | 3/6 | 0.1484 |
| F1 at validation-tuned threshold | 0.4355 | 0.4307 | -0.0048 | 3/7 | 0.1738 |
| borderline frauds at budget, validation | 83.7 | 75.8 | -7.9 | 1/9 | 0.0215 |

## Per seed

| seed | A* borderline | M* borderline | difference | A* AP | M* AP | A* frauds | M* frauds |
|---|---|---|---|---|---|---|---|
| 3 | 60 | 64 | 4 | 0.4219 | 0.4103 | 722 | 733 |
| 4 | 61 | 64 | 3 | 0.4132 | 0.4262 | 715 | 729 |
| 5 | 66 | 54 | -12 | 0.4152 | 0.4206 | 723 | 718 |
| 6 | 56 | 57 | 1 | 0.4316 | 0.4300 | 738 | 731 |
| 7 | 66 | 66 | 0 | 0.4420 | 0.4238 | 752 | 729 |
| 8 | 64 | 59 | -5 | 0.4310 | 0.4079 | 751 | 708 |
| 9 | 60 | 70 | 10 | 0.4492 | 0.4319 | 744 | 744 |
| 10 | 50 | 63 | 13 | 0.4191 | 0.4140 | 726 | 707 |
| 11 | 49 | 69 | 20 | 0.4341 | 0.4272 | 738 | 711 |
| 12 | 51 | 63 | 12 | 0.4085 | 0.4126 | 716 | 722 |
