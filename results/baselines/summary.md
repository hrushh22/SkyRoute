# Classical baselines, uniform layout

Test seeds 10000-10009, default fleet (max(2, ceil(n/10)) drones), time limit 10 s per solver.
Two benchmark processes (n=20 and n=50) ran in parallel on a loaded machine, so runtimes are
inflated; a solver call is killed after 2 x limit + 30 s and counted infeasible (4 OR-Tools calls
per size hit this cap; the runtime column includes those 50 s).

Solvers: `greedy` nearest-feasible-neighbour; `pyvrp` PyVRP then `repair_energy`; `ortools`
OR-Tools with a conservative energy cap (cold PATH_CHEAPEST_ARC start); `ortools_relaxed` the same
without the energy cap, then `repair_energy`; `ortools_warm` relaxed OR-Tools started from the
greedy solution; `legacy` the original GA/PSO/ACO ideas on a giant tour. "raw feasible" is
feasibility before repair. Gap is the mean over instances where both solvers are feasible.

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

## Fleet size check

With the default fleet, n=20 instances use 2 drones. Seed 10001 is infeasible for every solver;
seeds 10006 (PyVRP) and 10007 (greedy) fail for one solver each. With 3 drones, greedy and PyVRP
are feasible on 10/10 n=20 instances (PyVRP 130.4 min, greedy 134.8 min, gap +3.6%), see
`summary_fleet3_n20.md`. At n=50 (5 drones) greedy and PyVRP are feasible on 10/10.
Infeasible here means "no solver found a feasible plan", not a proof of infeasibility.
