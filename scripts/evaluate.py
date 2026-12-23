"""Final evaluation: learned policy vs classical solvers, plus the neural warm start for PyVRP.

    python scripts/evaluate.py --ckpt runs/kaggle/.../ckpt_best.pt --out results/eval
    python scripts/evaluate.py --ckpt ... --quick          # 3 seeds per set, for a smoke check

Test sets (never used in training): synthetic seeds 10000+, n in {20, 50, 100}, uniform and
clustered layouts, plus every real-city instance in data/cities/. Each method's plan is scored by
`skyroute.evaluate`, the same checker for all.

Methods
- greedy: constructive heuristic, exact constraint checks.
- pyvrp_1s / pyvrp_10s: PyVRP from scratch, then energy repair.
- neural: the policy, greedy POMO decoding with x8 symmetry augmentation.
- neural_sample: the greedy decode plus 16 rounds of sampled POMO rollouts; best plan kept.
- warm_1s / warm_10s: PyVRP started from the neural plan, then energy repair (ablation: PyVRP
  ignores energy, so this does not help).
- neural_ls_2s / neural_ls_10s: the neural plan polished by an energy-exact local search
  (relocate, swap, 2-opt), each move accepted only if the checker confirms it is feasible and
  shorter. This is the hybrid.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from skyroute import GeneratorConfig, Instance, evaluate, generate
from skyroute.baselines import improve, solve_greedy

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["set", "n", "layout", "instance", "method", "feasible", "flight_min", "energy_wh",
          "makespan", "n_sorties", "seconds"]


def test_sets(seeds: int, sizes: list[int], cities: bool):
    for n in sizes:
        for layout in ("uniform", "clustered"):
            cfg = GeneratorConfig(n_customers=n, layout=layout)
            for s in range(10_000, 10_000 + seeds):
                yield f"synthetic-{layout}-{n}", layout, generate(cfg, s)
    if cities:
        for p in sorted((ROOT / "data" / "cities").glob("*.json")):
            inst = Instance.load(p)
            inst.name = p.stem
            yield "city", "city", inst


def row(set_name, layout, inst, method, sol, seconds):
    ev = evaluate(inst, sol)
    return {"set": set_name, "n": inst.n, "layout": layout, "instance": inst.name,
            "method": method, "feasible": ev.feasible,
            "flight_min": round(ev.flight_min, 3) if ev.feasible else "",
            "energy_wh": round(ev.energy_wh, 2), "makespan": round(ev.makespan, 2),
            "n_sorties": ev.n_sorties, "seconds": round(seconds, 3)}, ev


def run(args) -> list[dict]:
    from skyroute.baselines.pyvrp_solver import solve_pyvrp
    from skyroute.rl.infer import load_policy, solve_neural

    policy = load_policy(args.ckpt, args.device)
    rows: list[dict] = []
    for set_name, layout, inst in test_sets(args.seeds, args.sizes, not args.no_cities):
        def add(method, sol, secs, set_name=set_name, layout=layout, inst=inst):
            r, ev = row(set_name, layout, inst, method, sol, secs)
            rows.append(r)
            return sol, ev

        t = time.perf_counter()
        add("greedy", solve_greedy(inst), time.perf_counter() - t)
        for lim in (1, 10):
            t = time.perf_counter()
            sol, _ = solve_pyvrp(inst, lim, seed=0)
            add(f"pyvrp_{lim}s", sol, time.perf_counter() - t)

        t = time.perf_counter()
        nsol, _ = solve_neural(inst, policy, "greedy", augment=True, device=args.device)
        nsec = time.perf_counter() - t
        _, nev = add("neural", nsol, nsec)
        t = time.perf_counter()
        ssol, _ = solve_neural(inst, policy, "sample", samples=16, augment=True,
                               device=args.device)
        sev = evaluate(inst, ssol)
        if not sev.feasible or (nev.feasible and nev.flight_min < sev.flight_min):
            ssol = nsol  # sampling includes the greedy decode, so it is never worse
        add("neural_sample", ssol, nsec + time.perf_counter() - t)

        warm = {}
        for lim in (1, 10):
            t = time.perf_counter()
            wsol, _ = solve_pyvrp(inst, lim, seed=0, initial_sorties=nsol.sorties)
            warm[lim] = add(f"warm_{lim}s", wsol, nsec + time.perf_counter() - t)
        # Hybrid: energy-exact local search polishes the neural plan (every accepted plan is
        # checked by evaluate, so it can only get shorter). PyVRP warm starts are kept above as an
        # ablation: PyVRP ignores energy, so starting it from the neural plan does not help.
        for lim in (2, 10):
            t = time.perf_counter()
            if nev.feasible:
                lsol, _ = improve(inst, nsol, time_limit_s=lim)
            else:
                lsol = nsol
            add(f"neural_ls_{lim}s", lsol, nsec + time.perf_counter() - t)
        print(f"{set_name:28s} {inst.name:18s} done", flush=True)
    return rows


def summarize(rows: list[dict]) -> str:
    """Per set: feasibility, mean flight over instances where the method AND pyvrp_10s are both
    feasible, the gap to pyvrp_10s on those, and mean runtime."""
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by[r["set"]][r["instance"]][r["method"]] = r
    methods = ["greedy", "pyvrp_1s", "pyvrp_10s", "neural", "neural_sample", "neural_ls_2s",
               "neural_ls_10s", "warm_1s", "warm_10s"]
    out = []
    for set_name, insts in by.items():
        k = len(insts)
        out.append(f"### {set_name} ({k} instances)\n")
        out.append("| method | feasible | mean gap vs PyVRP 10 s | mean runtime s |")
        out.append("|---|---|---|---|")
        for m in methods:
            rs = [d[m] for d in insts.values() if m in d]
            if not rs:
                continue
            feas = sum(1 for r in rs if r["feasible"])
            gaps = [100 * (d[m]["flight_min"] / d["pyvrp_10s"]["flight_min"] - 1)
                    for d in insts.values()
                    if m in d and d[m]["feasible"] and d["pyvrp_10s"]["feasible"]]
            gap = f"{np.mean(gaps):+.1f}% (n={len(gaps)})" if gaps else "-"
            secs = np.mean([r["seconds"] for r in rs])
            out.append(f"| {m} | {feas}/{len(rs)} | {gap} | {secs:.2f} |")
        out.append("")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "eval")
    ap.add_argument("--seeds", type=int, default=20, help="instances per synthetic set")
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--no-cities", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    if args.quick:
        args.seeds = 3
    args.out.mkdir(parents=True, exist_ok=True)
    rows = run(args)
    with open(args.out / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    md = summarize(rows)
    (args.out / "summary.md").write_text(md)
    (args.out / "results.json").write_text(json.dumps({"rows": rows}))
    print(md)


if __name__ == "__main__":
    main()
