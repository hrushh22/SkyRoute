
### n = 50, layout = uniform, 10 instances

| solver | feasible | mean flight min | gap vs PyVRP % | raw feasible | mean runtime s |
|---|---|---|---|---|---|
| pyvrp | 10/10 (100%) | 292.4 | - | 0/10 | 14.70 |
| ortools | 1/10 (10%) | 229.1 | -7.9 (n=1) | 1/10 | 23.28 |
| ortools_relaxed | 1/10 (10%) | 258.2 | +3.8 (n=1) | 0/10 | 15.74 |
| ortools_warm | 9/10 (90%) | 293.3 | +1.3 (n=9) | 0/10 | 13.32 |
| greedy | 10/10 (100%) | 328.0 | +12.7 (n=10) | 10/10 | 0.38 |
| legacy | 0/10 (0%) | nan | - | 0/10 | 10.09 |

Instances solved feasibly by at least one solver: 10/10
