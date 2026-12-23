# Classical baselines

Test instances: seeds 10000-10009 (never used for training), default fleet `max(3, ceil(n/10))`,
10 s time limit per solver, every plan scored by `skyroute.evaluate`. Reproduce with
`python scripts/benchmark.py --n 20 --seeds 0-9 --solvers greedy pyvrp ortools ortools_relaxed ortools_warm legacy --time-limit 10`.

Solvers:
- **pyvrp**: PyVRP 0.14 (hybrid genetic search) with multi-trip reloads, time windows and payload.
  It cannot model payload-dependent energy, so its plan is split where a sortie runs out of
  battery (`repair_energy`). "raw feasible" counts plans that needed no repair.
- **ortools**: OR-Tools routing with a conservative energy cap (worst-case power), so its
  plans never need repair, but it often finds none in the time limit.
- **ortools_relaxed**: no energy cap, then repair. **ortools_warm**: relaxed, started from greedy.
- **greedy**: earliest-deadline seeding plus earliest-arrival extension, exact checks.
- **legacy**: the original GA/PSO/ACO hybrid from `legacy/`, searching a giant tour.

Gaps are computed only on instances where both the solver and PyVRP are feasible (n in brackets).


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

## Takeaways
- PyVRP's own plans almost always break the battery limit (raw feasible 0-1 of 10): payload-
  dependent energy is outside what a classical VRP solver can express.
- The original GA/PSO/ACO approach finds a feasible plan on 1 of 30 instances once battery,
  payload and deadlines are enforced.
- Greedy is always feasible and fast (< 0.4 s) but 3-13% longer than PyVRP.
