"""Run the classical baselines on seeded instances and report one comparable table.

    python scripts/benchmark.py --n 20 50 --seeds 0-9 --solvers greedy pyvrp ortools legacy \
        --time-limit 10 --out results/baselines/uniform.csv

Test instances use seeds TEST_OFFSET + i, so they never overlap with training seeds.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from skyroute import GeneratorConfig, evaluate, generate

TEST_OFFSET = 10_000
ORDER = ["pyvrp", "ortools", "ortools_relaxed", "ortools_warm", "greedy", "legacy"]
FIELDS = [
    "n", "seed", "layout", "solver", "feasible", "flight_min", "energy_wh", "makespan",
    "n_sorties", "runtime_s", "raw_feasible", "note",
]  # fmt: skip


def parse_seeds(tokens: list[str]) -> list[int]:
    out: list[int] = []
    for tok in tokens:
        if "-" in tok:
            a, b = tok.split("-")
            out += range(int(a), int(b) + 1)
        else:
            out.append(int(tok))
    return out


def run_solver(name: str, inst, time_limit: float, seed: int):
    """Return (solution, info) for a solver name."""
    if name == "greedy":
        from skyroute.baselines.greedy import solve_greedy

        return solve_greedy(inst), {}
    if name == "pyvrp":
        from skyroute.baselines.pyvrp_solver import solve_pyvrp

        return solve_pyvrp(inst, time_limit, seed=seed)
    if name == "ortools":
        from skyroute.baselines.ortools_solver import solve_ortools

        return solve_ortools(inst, time_limit)
    if name == "ortools_relaxed":
        from skyroute.baselines.ortools_solver import solve_ortools

        return solve_ortools(inst, time_limit, conservative_energy=False)
    if name == "ortools_warm":
        from skyroute.baselines.greedy import solve_greedy
        from skyroute.baselines.ortools_solver import solve_ortools

        start = solve_greedy(inst).routes
        return solve_ortools(inst, time_limit, conservative_energy=False, initial_routes=start)
    if name == "legacy":
        from skyroute.baselines.legacy_ga import solve_legacy_ga

        return solve_legacy_ga(inst, time_limit, seed=seed)
    raise ValueError(f"unknown solver {name!r}")


def _child(q, name, inst, time_limit, seed):
    try:
        sol, info = run_solver(name, inst, time_limit, seed)
        q.put(("ok", sol, info))
    except Exception as e:  # report, do not crash the whole benchmark
        q.put(("error", None, {"error": repr(e)}))


def run_guarded(name: str, inst, time_limit: float, seed: int):
    """Run a solver in a child process with a hard wall-clock cap.

    Solvers honour their own time limit, but a stuck native call cannot be interrupted from
    inside; the child is killed after 2 x limit + 30 s and counted as infeasible.
    """
    import multiprocessing as mp

    from skyroute import Solution

    ctx = mp.get_context("fork")
    q = ctx.Queue()
    proc = ctx.Process(target=_child, args=(q, name, inst, time_limit, seed))
    proc.start()
    try:
        status, sol, info = q.get(timeout=2 * time_limit + 30)
    except Exception:
        proc.kill()
        proc.join()
        return Solution([[] for _ in range(inst.n_drones)]), {"error": "hard timeout"}
    proc.join()
    if status != "ok":
        return Solution([[] for _ in range(inst.n_drones)]), info
    return sol, info


def summarize(rows: list[dict]) -> str:
    by: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by[(r["n"], r["layout"])][(r["seed"], r["solver"])] = r
    lines = []
    for (n, layout) in sorted(by):
        cell = by[(n, layout)]
        solvers = sorted({s for _, s in cell}, key=lambda s: ORDER.index(s) if s in ORDER else 9)
        seeds = sorted({sd for sd, _ in cell})
        lines.append(f"\n### n = {n}, layout = {layout}, {len(seeds)} instances\n")
        lines.append("| solver | feasible | mean flight min | gap vs PyVRP % | raw feasible "
                     "| mean runtime s |")
        lines.append("|---|---|---|---|---|---|")
        for s in solvers:
            rs = [cell[(sd, s)] for sd in seeds if (sd, s) in cell]
            feas = [r for r in rs if r["feasible"]]
            mean_f = np.mean([r["flight_min"] for r in feas]) if feas else float("nan")
            gaps = []
            for sd in seeds:
                a, b = cell.get((sd, s)), cell.get((sd, "pyvrp"))
                if a and b and a["feasible"] and b["feasible"] and b["flight_min"] > 0:
                    gaps.append(100 * (a["flight_min"] - b["flight_min"]) / b["flight_min"])
            gap = f"{np.mean(gaps):+.1f} (n={len(gaps)})" if gaps and s != "pyvrp" else "-"
            raw = sum(r["raw_feasible"] for r in rs)
            lines.append(
                f"| {s} | {len(feas)}/{len(rs)} ({100 * len(feas) / len(rs):.0f}%) | {mean_f:.1f} "
                f"| {gap} | {raw}/{len(rs)} | {np.mean([r['runtime_s'] for r in rs]):.2f} |"
            )
        feas_any = sum(any(cell[(sd, s)]["feasible"] for s in solvers if (sd, s) in cell)
                       for sd in seeds)
        lines.append(f"\nInstances solved feasibly by at least one solver: {feas_any}/{len(seeds)}")
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n", nargs="+", type=int, default=[20])
    p.add_argument("--seeds", nargs="+", default=["0-9"])
    p.add_argument("--solvers", nargs="+", default=["greedy", "pyvrp", "ortools", "legacy"])
    p.add_argument("--time-limit", type=float, default=10.0)
    p.add_argument("--layout", choices=["uniform", "clustered"], default="uniform")
    p.add_argument("--n-drones", type=int, default=None, help="override the default fleet size")
    p.add_argument("--out", type=Path, default=Path("results/baselines/benchmark.csv"))
    p.add_argument("--summary", type=Path, default=None, help="write the markdown table here")
    args = p.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for n in args.n:
        for i in parse_seeds(args.seeds):
            seed = TEST_OFFSET + i
            cfg = GeneratorConfig(n_customers=n, layout=args.layout, n_drones=args.n_drones)
            inst = generate(cfg, seed)
            _ = inst.routing  # build matrices outside the timed region
            for name in args.solvers:
                t0 = time.perf_counter()
                sol, info = run_guarded(name, inst, args.time_limit, seed)
                dt = time.perf_counter() - t0
                ev = evaluate(inst, sol)
                rows.append({
                    "n": n, "seed": seed, "layout": args.layout, "solver": name,
                    "feasible": ev.feasible,
                    "flight_min": round(ev.flight_min, 3) if ev.feasible else "",
                    "energy_wh": round(ev.energy_wh, 3) if ev.feasible else "",
                    "makespan": round(ev.makespan, 3) if ev.feasible else "",
                    "n_sorties": ev.n_sorties, "runtime_s": round(dt, 3),
                    "raw_feasible": info.get("raw_feasible", ev.feasible),
                    "note": info.get("error", ""),
                })  # fmt: skip
                print(f"n={n} seed={seed} {name}: feasible={ev.feasible} "
                      f"flight={ev.flight_min:.1f} t={dt:.1f}s", flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    clean = [dict(r, flight_min=float(r["flight_min"]) if r["flight_min"] != "" else np.nan)
             for r in rows]
    table = summarize(clean)
    print(table)
    if args.summary:
        args.summary.write_text(table + "\n")


if __name__ == "__main__":
    main()
