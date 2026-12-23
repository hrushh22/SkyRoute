# SkyRoute: learned routing for constrained drone delivery

[![ci](https://github.com/hrushh22/Drone-Delivery-Routing/actions/workflows/ci.yml/badge.svg?branch=upgrade/v2)](https://github.com/hrushh22/Drone-Delivery-Routing/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![demo](https://img.shields.io/badge/demo-runs%20in%20the%20browser-brightgreen)

A fleet of delivery drones has to serve every drop-off before its deadline, without flying through
airports, hospitals or stadiums, and without running a battery flat. Battery drain depends on how
much the drone is still carrying, and wind makes every leg take a different time in each direction.

SkyRoute trains a transformer policy with reinforcement learning to plan these routes, and
measures it against strong classical solvers (PyVRP, OR-Tools) on the same exact checker. The
trained policy runs in the browser, and any plan exports as a QGroundControl mission.

![Sandbox demo](docs/img/demo-sandbox.png)

## What is modelled

| Constraint | How |
|---|---|
| No-fly zones | Convex polygons (circles are circumscribed polygons). Legs follow the fastest path around them: visibility graph + Dijkstra. |
| Wind | Steady wind; ground speed along a leg is `w·u + sqrt(v_a² − (u×w)²)`, so A→B and B→A differ. |
| Battery | Hover-power model `P = c·(m_empty + m_payload)^1.5` (Dorling et al., 2017). Energy depends on the parcels still on board, so the visiting order matters. 20 % reserve. |
| Payload | Capacity per sortie. |
| Deadlines | Hard time windows; early arrival hovers (and burns energy). |
| Fleet | K drones, several sorties each, battery swap between sorties, all back by the horizon. |

One checker, [`skyroute.evaluate`](skyroute/solution.py), scores every method. The RL environment
reproduces it exactly (tested to 1e-4 on every rollout).

Simplified physics, not flight-tested: the point is a hard, honest benchmark, not a certified planner.

## How it works

```mermaid
flowchart LR
  OSM[OpenStreetMap<br/>no-fly features] --> Inst
  Gen[Seeded generator] --> Inst[Instance<br/>points · zones · wind · fleet]
  Inst --> Geo[Visibility graph + Dijkstra<br/>directed flight-time matrix]
  Geo --> Env[Exact RL environment<br/>payload-dependent energy masks]
  Env --> Policy[Transformer policy<br/>edge-biased attention · POMO]
  Policy --> Plan[Plan]
  Geo --> PyVRP[PyVRP / OR-Tools] --> Repair[Energy repair] --> Plan
  Plan --> Check[skyroute.evaluate]
  Plan --> QGC[QGroundControl .plan<br/>waypoints · gripper · geofence]
  Policy --> ONNX[ONNX] --> Web[Browser demo]
```

- **Policy**: 6-layer encoder with a learned per-head attention bias from the flight-time matrix
  (both directions), a pointer decoder whose context carries payload, time, energy used and fleet
  state, and masks that only allow actions the checker would accept. Trained with POMO-style
  REINFORCE (shared multi-start baseline) on a curriculum of 20 → 50 → 100 drop-offs.
- **Classical baselines**: PyVRP (hybrid genetic search, multi-trip) and OR-Tools cannot express
  payload-dependent energy, so their plans are repaired by splitting sorties that run out of battery.
- **Hybrid**: the policy's plan warm-starts PyVRP; the better checked plan is kept.

## Results

Test instances use seeds 10000+, never seen in training.

### Classical baselines (10 s per solver)

| | PyVRP | OR-Tools (warm) | Greedy | Original GA/PSO/ACO |
|---|---|---|---|---|
| 20 drop-offs: feasible / gap | 10/10 / – | 9/10 / −1.5 % | 10/10 / +3.3 % | 1/10 |
| 50 drop-offs: feasible / gap | 10/10 / – | 9/10 / +1.3 % | 10/10 / +12.7 % | 0/10 |
| 50 clustered: feasible / gap | 10/10 / – | 9/10 / +1.8 % | 10/10 / +6.0 % | 0/10 |

PyVRP's own plans broke the battery limit on 29 of these 30 instances before repair. Full tables: [results/baselines/summary.md](results/baselines/summary.md).

### Learned policy

One policy, trained at n=50 (warm-started from n=20, 14k steps, about 2.6 free T4 hours), is evaluated
on held-out seeds (10 per setting) and on six real-city instances. Numbers are the mean flight-time
gap against PyVRP given 10 s per instance; negative is shorter. Every plan is scored by the same
checker. Greedy and PyVRP rows count only feasible plans.

| Setting | Greedy | Neural (0.1-1 s) | Neural + local search (2-11 s) | Feasible (neural) |
|---|---|---|---|---|
| uniform, n=20 | +3.3% | -6.7% | -7.4% | 10/10 |
| clustered, n=20 | +3.1% | -9.1% | -10.4% | 10/10 |
| uniform, n=50 | +12.4% | -4.9% | -5.7% | 10/10 |
| clustered, n=50 | +7.4% | -9.6% | -10.2% | 10/10 |
| uniform, n=100 (not trained on) | +12.2% | -4.2% | -5.0% | 10/10 |
| clustered, n=100 (not trained on) | +8.8% | -6.7% | -7.7% | 10/10 |
| six real cities, n=50-100 | +13.0% | -4.2% | -4.6% | 6/6 |

Full tables, including sampling and PyVRP warm-start variants: [results/eval_n50w](results/eval_n50w).
Training curves: [results/training/n50w](results/training/n50w).

Read these numbers with care:

- PyVRP does not model payload-dependent battery drain. Its plans are repaired afterwards by splitting
  sorties that run out of battery, so the baseline is not an energy-aware optimum. PyVRP found a
  feasible plan on only 7/10 and 8/10 of the n=100 instances; the gaps there use the instances it solved.
- The energy and wind models are simplified and have not been flight-tested.
- The n=100 rows are zero-shot: the policy never trained at that size.
- Ten seeds per setting is a small sample; treat differences of about one point as noise.

## Demo

- **Sandbox**: click to add drop-offs, drag no-fly zones, set wind and fleet, solve, watch the drones.
- **City**: real OpenStreetMap areas of San Diego, San Francisco, Manhattan, Chicago and Seattle.
- **Export**: download any plan as QGroundControl `.plan` files (PX4 multirotor: takeoff, waypoints
  around zones, hover and gripper release at each stop, return to launch; zones become exclusion
  geofences).

The JS simulator and decoder are checked against Python in [docs/test.html](docs/test.html).

## Quickstart

```bash
pip install -e ".[dev,baselines,rl]"
pytest -q                                            # about 95 tests

python scripts/benchmark.py --n 20 --seeds 0-9 --solvers greedy pyvrp --time-limit 10
python -m skyroute.rl.train --config train/configs/smoke.json --out runs/smoke
python scripts/evaluate.py --ckpt runs/smoke/ckpt_last.pt --quick
```

```python
from skyroute import GeneratorConfig, generate, evaluate
from skyroute.baselines import solve_greedy

inst = generate(GeneratorConfig(n_customers=50, layout="clustered"), seed=1)
ev = evaluate(inst, solve_greedy(inst))
print(ev.feasible, round(ev.flight_min, 1), ev.n_sorties)
```

Training runs on free Kaggle GPUs: `python scripts/kaggle_job.py n20` pushes a private job that
clones this repository at the pushed commit (no credentials leave the machine); later sessions
resume from the previous session's output. See [train/README.md](train/README.md).

## Repository

| Path | |
|---|---|
| `skyroute/` | instance, geometry, energy, generator, checker |
| `skyroute/baselines/` | greedy, PyVRP, OR-Tools, legacy GA/PSO/ACO, energy repair |
| `skyroute/rl/` | environment, policy, data pools, training, inference, ONNX export |
| `skyroute/osm.py`, `data/cities/` | real-city instances |
| `skyroute/export_qgc.py` | QGroundControl mission export |
| `docs/` | static browser demo (GitHub Pages) |
| `scripts/` | benchmark, evaluation, Kaggle launcher, data builders |
| `legacy/` | the original v1 GA/PSO/ACO project, kept as a baseline |

## References

- Berto et al., *RouteFinder: Towards Foundation Models for Vehicle Routing Problems* (arXiv 2406.15007)
- Kwon et al., *POMO: Policy Optimization with Multiple Optima for Reinforcement Learning* (NeurIPS 2020)
- Kool et al., *Attention, Learn to Solve Routing Problems!* (ICLR 2019)
- Wouda, Lan, Kool, *PyVRP: a high-performance VRP solver package* (arXiv 2403.13795)
- Dorling et al., *Vehicle Routing Problems for Drone Delivery* (IEEE T-SMC, 2017)

Map data © OpenStreetMap contributors (ODbL).
