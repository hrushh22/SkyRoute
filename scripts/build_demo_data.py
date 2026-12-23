"""Build the data files the static demo needs.

Writes, under docs/data/:
  cities/sample.json   a generated instance placed over San Diego
  cities/index.json    list of every city instance file (also copies data/cities/*.json)
  fixtures.json        Python evaluation results the browser self-test (docs/test.html) checks,
                       including a torch decode of an untrained policy (--onnx-out DIR exports it)

Run from the repository root:  python scripts/build_demo_data.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from skyroute.export_qgc import sortie_plan
from skyroute.generator import GeneratorConfig, generate
from skyroute.solution import Solution, evaluate, simulate_sortie

ROOT = Path(__file__).resolve().parents[1]
DOCS_DATA = ROOT / "docs" / "data"
SAN_DIEGO = (32.7157, -117.1611)

FIXTURE_CONFIGS = [
    ("small", GeneratorConfig(n_customers=8, n_zones=(1, 2)), 1),
    ("clustered", GeneratorConfig(n_customers=15, layout="clustered"), 2),
    ("zones", GeneratorConfig(n_customers=30, n_zones=(4, 5)), 5),
    ("one-drone", GeneratorConfig(n_customers=12, n_drones=1), 11),
]


def _eval_dict(ev) -> dict:
    return {
        "feasible": bool(ev.feasible),
        "flight_min": ev.flight_min,
        "energy_wh": ev.energy_wh,
        "makespan": ev.makespan,
        "n_sorties": ev.n_sorties,
        "n_violations": len(ev.violations),
        "sorties": [
            {"depart": r.depart, "land": r.land, "flight_min": r.flight_min,
             "energy_wh": r.energy_wh, "n_violations": len(r.violations)}
            for r in ev.sorties
        ],
    }


def greedy_routes(inst) -> list[list[list[int]]]:
    """Nearest-feasible greedy; the browser's greedy solver must produce the same routes."""
    t = inst.routing.time
    unserved = list(range(1, inst.n + 1))
    ready = [0.0] * inst.n_drones
    routes: list[list[list[int]]] = [[] for _ in range(inst.n_drones)]
    while unserved:
        k = min(range(inst.n_drones), key=lambda i: ready[i])  # first minimum, like the JS loop
        sortie: list[int] = []
        while True:
            feas = [
                c for c in unserved
                if not simulate_sortie(inst, [*sortie, c], ready[k]).violations
            ]
            if not feas:
                break
            if not sortie:
                pick = feas[0]
                for c in feas[1:]:
                    if inst.tw[c - 1][1] < inst.tw[pick - 1][1]:
                        pick = c
            else:
                pick = feas[0]
                for c in feas[1:]:
                    if t[sortie[-1], c] < t[sortie[-1], pick]:
                        pick = c
            sortie.append(pick)
            unserved.remove(pick)
        if not sortie:
            pick = unserved[0]
            for c in unserved[1:]:
                if inst.tw[c - 1][1] < inst.tw[pick - 1][1]:
                    pick = c
            sortie.append(pick)
            unserved.remove(pick)
        routes[k].append(sortie)
        ready[k] = simulate_sortie(inst, sortie, ready[k]).land + inst.drone.swap_min
    return routes


def _candidate_sorties(n: int, rng: np.random.Generator) -> dict[str, list[list[int]]]:
    ids = list(range(1, n + 1))
    perm = [int(c) for c in rng.permutation(ids)]
    return {
        "singles": [[c] for c in ids],
        "chunks3": [ids[i : i + 3] for i in range(0, n, 3)],
        "reversed_chunks4": [ids[::-1][i : i + 4] for i in range(0, n, 4)],
        "random_pairs": [perm[i : i + 2] for i in range(0, n, 2)],
    }


def build_fixtures() -> dict:
    out = []
    for label, cfg, seed in FIXTURE_CONFIGS:
        inst = generate(cfg, seed)
        inst.name = f"{label}-seed{seed}"
        rng = np.random.default_rng(seed)
        sols = []
        for name, sorties in _candidate_sorties(inst.n, rng).items():
            sol = Solution.from_sorties(inst, sorties)
            ev = _eval_dict(evaluate(inst, sol))
            sols.append({"name": name, "routes": sol.routes, "eval": ev})
        g = Solution(greedy_routes(inst))
        sols.append({"name": "greedy", "routes": g.routes, "eval": _eval_dict(evaluate(inst, g)),
                     "is_greedy": True})
        inst.origin = SAN_DIEGO
        first = sols[0]["routes"]
        sortie = next(s for drone in first for s in drone)
        out.append({
            "instance": inst.to_dict(),
            "time": inst.routing.time.tolist(),
            "dist": inst.routing.dist.tolist(),
            "solutions": sols,
            "plan": {"sortie": sortie, "plan": sortie_plan(inst, sortie)},
        })
    return {"version": 1, "cases": out}


def build_cities() -> None:
    cities = DOCS_DATA / "cities"
    cities.mkdir(parents=True, exist_ok=True)
    inst = generate(GeneratorConfig(n_customers=25, n_zones=(3, 4)), seed=7)
    inst.name = "Sample (San Diego, generated)"
    inst.origin = SAN_DIEGO
    inst.save(cities / "sample.json")
    src = ROOT / "data" / "cities"
    if src.is_dir():
        for f in sorted(src.glob("*.json")):
            shutil.copy(f, cities / f.name)
    files = sorted(p.name for p in cities.glob("*.json") if p.name != "index.json")
    entries = []
    for name in files:
        d = json.loads((cities / name).read_text())
        entries.append({"file": name, "name": d.get("name") or name[:-5]})
    (cities / "index.json").write_text(json.dumps(entries, indent=2))


def build_neural_fixture(onnx_dir: Path | None, n: int = 8, seed: int = 21, steps: int = 6,
                         checkpoint: Path | None = None) -> dict:
    """Torch decode of a policy (seeded untrained, or `checkpoint`) for the browser parity test.

    Records, for rollout 0, the full log-prob vector, context and mask of the first `steps`
    decoding steps, plus the final greedy action sequence of every POMO rollout. When
    `onnx_dir` is given the same weights are exported there (never into docs/).
    """
    import torch

    from skyroute.rl.env import Batch, DroneEnv
    from skyroute.rl.export_onnx import export
    from skyroute.rl.model import ModelConfig, Policy

    torch.manual_seed(0)
    if checkpoint is not None:
        from skyroute.rl.model import load_policy

        policy = load_policy(checkpoint).eval()
    else:
        policy = Policy(ModelConfig()).eval()
    inst = generate(GeneratorConfig(n_customers=n), seed)
    inst.name = f"neural-fixture-seed{seed}"
    if onnx_dir is not None:
        other = generate(GeneratorConfig(n_customers=n), seed + 1)
        export(policy, onnx_dir, Batch.from_instances([inst, other]))
    batch = Batch.from_instances([inst])
    pomo = batch.n_nodes - 1
    env = DroneEnv(batch, pomo)
    cache = policy.encode(batch)
    env.step(env.pomo_start())
    rec = []
    with torch.no_grad():
        while not env.all_done:
            cur, ctx = env.context()
            lp = policy.decoder.step(*cache, cur, ctx, env.mask)
            if len(rec) < steps:
                rec.append({
                    "step": len(env.actions),
                    "logp": lp[0, 0].tolist(),
                    "ctx": ctx[0, 0].tolist(),
                    "mask": env.mask[0, 0].int().tolist(),
                    "cur": int(cur[0, 0]),
                })
            env.step(lp.argmax(-1))
    actions = torch.stack(env.actions, -1)[0].tolist()  # (P, steps), -1 once finished
    reward = env.reward[0].tolist()
    return {
        "instance": inst.to_dict(),
        "pomo": pomo,
        "records": rec,
        "actions": [[a for a in row if a >= 0] for row in actions],
        "reward": reward,
        "sorties": [env.sorties(0, p) for p in range(pomo)],
        "weights": "trained checkpoint" if checkpoint is not None
        else "untrained, torch.manual_seed(0), default ModelConfig",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx-out", type=Path, default=None,
                    help="also export the untrained fixture policy to ONNX in this folder")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="use this trained checkpoint for the neural fixture")
    ap.add_argument("--no-neural", action="store_true", help="skip the torch policy fixture")
    args = ap.parse_args()
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    build_cities()
    fx = build_fixtures()
    if not args.no_neural:
        fx["neural"] = build_neural_fixture(args.onnx_out, checkpoint=args.checkpoint)
    (DOCS_DATA / "fixtures.json").write_text(json.dumps(fx))
    print("wrote", DOCS_DATA)


if __name__ == "__main__":
    main()
