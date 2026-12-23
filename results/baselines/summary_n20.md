
### n = 20, layout = uniform, 10 instances

| solver | feasible | mean flight min | gap vs PyVRP % | raw feasible | mean runtime s |
|---|---|---|---|---|---|
| pyvrp | 8/10 (80%) | 122.1 | - | 1/10 | 18.03 |
| ortools | 1/10 (10%) | 146.7 | - | 1/10 | 27.46 |
| ortools_relaxed | 2/10 (20%) | 124.1 | +1.1 (n=1) | 0/10 | 22.19 |
| ortools_warm | 8/10 (80%) | 126.2 | -0.3 (n=7) | 3/10 | 14.52 |
| greedy | 8/10 (80%) | 133.2 | +5.8 (n=7) | 8/10 | 0.15 |
| legacy | 0/10 (0%) | nan | - | 0/10 | 10.31 |

Instances solved feasibly by at least one solver: 9/10
