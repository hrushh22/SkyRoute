
### n = 50, layout = clustered, 10 instances

| solver | feasible | mean flight min | gap vs PyVRP % | raw feasible | mean runtime s |
|---|---|---|---|---|---|
| pyvrp | 10/10 (100%) | 267.0 | - | 0/10 | 13.03 |
| ortools | 1/10 (10%) | 176.7 | -13.4 (n=1) | 1/10 | 21.50 |
| ortools_relaxed | 2/10 (20%) | 247.6 | -2.5 (n=2) | 0/10 | 13.13 |
| ortools_warm | 9/10 (90%) | 265.0 | +1.8 (n=9) | 0/10 | 13.86 |
| greedy | 10/10 (100%) | 281.7 | +6.0 (n=10) | 10/10 | 0.25 |
| legacy | 0/10 (0%) | nan | - | 0/10 | 10.19 |

Instances solved feasibly by at least one solver: 10/10
