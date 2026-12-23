
### n = 20, layout = uniform, 10 instances

| solver | feasible | mean flight min | gap vs PyVRP % | raw feasible | mean runtime s |
|---|---|---|---|---|---|
| pyvrp | 10/10 (100%) | 130.7 | - | 1/10 | 13.61 |
| ortools | 4/10 (40%) | 123.0 | -4.8 (n=4) | 4/10 | 18.67 |
| ortools_relaxed | 6/10 (60%) | 126.2 | +0.8 (n=6) | 0/10 | 14.62 |
| ortools_warm | 9/10 (90%) | 128.7 | -1.5 (n=9) | 0/10 | 13.62 |
| greedy | 10/10 (100%) | 134.8 | +3.3 (n=10) | 10/10 | 0.08 |
| legacy | 1/10 (10%) | 122.9 | +9.4 (n=1) | 1/10 | 10.13 |

Instances solved feasibly by at least one solver: 10/10
