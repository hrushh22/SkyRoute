
### n = 50, layout = uniform, 10 instances

| solver | feasible | mean flight min | gap vs PyVRP % | raw feasible | mean runtime s |
|---|---|---|---|---|---|
| pyvrp | 10/10 (100%) | 292.4 | - | 0/10 | 17.96 |
| ortools | 0/10 (0%) | nan | - | 0/10 | 27.68 |
| ortools_relaxed | 2/10 (20%) | 252.8 | +2.3 (n=2) | 0/10 | 22.08 |
| ortools_warm | 9/10 (90%) | 291.8 | +0.8 (n=9) | 0/10 | 14.56 |
| greedy | 10/10 (100%) | 328.0 | +12.7 (n=10) | 10/10 | 0.16 |
| legacy | 0/10 (0%) | nan | - | 0/10 | 10.22 |

Instances solved feasibly by at least one solver: 10/10
