# SkyRoute: learned drone-routing solver (v2 plan)

Work happens on the `upgrade/v2` branch. `main` keeps the original GA/PSO/ACO project untouched and working. When v2 is verified, the two merge into one project: the original code lives on under `legacy/` as the classical baseline.

## Goal

Route a fleet of delivery drones under real constraints (battery, payload and wind, time windows, no-fly zones) with a transformer policy trained by reinforcement learning, and measure it honestly against strong classical solvers.

## Problem

Multi-drone capacitated routing with time windows:
- Energy budget per sortie, depending on payload and wind.
- Polygonal no-fly zones. Distances are shortest paths around the polygons (visibility graph), not straight lines.
- Objective: minimise total flight distance, subject to every constraint. Infeasible routes are rejected, never scored.

## Components

1. **Instances**: seeded synthetic generator (regenerated, never stored) and real-city instances from OpenStreetMap, with airports, hospitals and similar sites as no-fly zones.
2. **Baselines**: nearest-neighbour, OR-Tools, PyVRP (hybrid genetic search), and the original GA/PSO/ACO code re-measured on the same instances. Any claim in the old README that the benchmark does not support is removed.
3. **Model**: attention encoder-decoder with constraint attributes as input features, feasibility masking while decoding, shortest-path distances as edge bias, multi-start training with a shared baseline (POMO-style REINFORCE).
4. **Hybrid**: the neural solution warm-starts PyVRP. Report quality against wall-clock time.
5. **Evaluation**: gap to PyVRP at 20, 50, 100 and 200 stops; feasibility rate; runtime; generalisation to unseen sizes and unseen no-fly layouts; ablations (masking, edge bias, multi-start). Only measured numbers are published.
6. **Demo**: static page on GitHub Pages. The trained model runs in the browser (ONNX Runtime Web). Place drop-offs, draw no-fly zones, compare routes. No backend.
7. **Mission export**: routes to QGroundControl `.plan` files (MAVLink waypoints), validated against the schema in tests.
8. **Engineering**: tests, lint, CI, Docker build in CI, pinned dependencies, architecture diagram, results table, short demo GIF.

## Milestones

| # | Work | Done when |
|---|---|---|
| M0 | Restructure: original code to `legacy/`, new `skyroute/` package, pinned environment, CI skeleton | original script still runs from `legacy/`; CI green |
| M1 | Problem model, instance generator, shortest-path distances around no-fly zones, feasibility checker | unit tests pass, including hand-checked instances |
| M2 | Baselines and benchmark harness | one command reproduces the baseline table |
| M3 | Policy network, masking, training loop | tiny run overfits a toy instance; CPU smoke test in CI |
| M4 | GPU training on free platforms, ablations, learning curves | checkpoints on Hugging Face Hub, curves in the repo |
| M5 | Neural warm start plus PyVRP, full evaluation | results table with gaps and runtimes |
| M6 | ONNX export, in-browser demo, `.plan` export | demo verified in a fresh browser; exported plan validates |
| M7 | README, release notes, PR to `main` | merge-ready, all checks green |

## Constraints

- Free resources only: Kaggle and Colab free GPU time, Hugging Face Hub, GitHub Actions, GitHub Pages. Nothing that needs a credit card.
- Model weights go to the Hub, not into git. Datasets are regenerated from seeds.
- The wind and energy model is a simplified physical model, not flight-tested. The README says so.
- A learned solver is not expected to beat PyVRP on route quality. The claims are about speed, generalisation to larger problems, and deployability, each backed by a measurement.

## References

- RouteFinder: foundation models for vehicle routing problems (arXiv 2406.15007)
- PyVRP: a high-performance VRP solver package (arXiv 2403.13795)
- Kool et al., Attention, Learn to Solve Routing Problems; Kwon et al., POMO
