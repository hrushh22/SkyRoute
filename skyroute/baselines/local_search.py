"""Energy-exact local search.

Improves a feasible plan with relocate, swap and 2-opt moves, accepting a move only if the exact
checker (`skyroute.evaluate`) says the new plan is feasible and shorter. Unlike PyVRP, which
cannot see payload-dependent battery drain, every accepted plan is valid by construction, so this
is the polishing step used after the learned policy.
"""

from __future__ import annotations

import random
import time

from ..instance import Instance
from ..solution import Solution, evaluate


def _routes(n_drones: int, sorties: list[list[int]], owner: list[int]) -> Solution:
    """Rebuild a plan keeping every sortie on its drone, in list order."""
    routes: list[list[list[int]]] = [[] for _ in range(n_drones)]
    for s, k in zip(sorties, owner, strict=True):
        routes[k].append(s)
    return Solution(routes)


def _cost(inst: Instance, sorties: list[list[int]], owner: list[int]) -> float:
    ev = evaluate(inst, _routes(inst.n_drones, sorties, owner))
    return ev.flight_min if ev.feasible else float("inf")


def _moves(sorties: list[list[int]], owner: list[int], rng: random.Random):
    """Yield neighbouring (sorties, owner) pairs in random order (relocate, swap, 2-opt)."""
    cand = []
    for a, sa in enumerate(sorties):
        for i in range(len(sa)):
            for b in range(len(sorties)):
                for j in range(len(sorties[b]) + 1):
                    if a != b or j not in (i, i + 1):
                        cand.append(("relocate", a, i, b, j))
            for b in range(a, len(sorties)):
                for j in range(len(sorties[b])):
                    if (a, i) < (b, j):
                        cand.append(("swap", a, i, b, j))
        for i in range(len(sa) - 1):
            for j in range(i + 1, len(sa)):
                cand.append(("2opt", a, i, a, j))
    rng.shuffle(cand)
    for kind, a, i, b, j in cand:
        new = [list(s) for s in sorties]
        if kind == "relocate":
            c = new[a].pop(i)
            new[b].insert(j if (a != b or j <= i) else j - 1, c)
        elif kind == "swap":
            new[a][i], new[b][j] = new[b][j], new[a][i]
        else:
            new[a][i:j + 1] = reversed(new[a][i:j + 1])
        keep = [x for x, s in enumerate(new) if s]
        yield [new[x] for x in keep], [owner[x] for x in keep]


def improve(inst: Instance, sol: Solution, time_limit_s: float = 5.0,
            seed: int = 0) -> tuple[Solution, dict]:
    """First-improvement local search from `sol` (which must be feasible) within the time limit."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    sorties = [list(s) for k, d in enumerate(sol.routes) for s in d]
    owner = [k for k, d in enumerate(sol.routes) for _ in d]
    best = _cost(inst, sorties, owner)
    start = best
    if best == float("inf"):
        info = {"improved": False, "start": None, "end": None, "moves": 0, "note": "infeasible"}
        return sol, info
    accepted = 0
    improved = True
    while improved and time.perf_counter() - t0 < time_limit_s:
        improved = False
        for cand, cand_owner in _moves(sorties, owner, rng):
            if time.perf_counter() - t0 >= time_limit_s:
                break
            c = _cost(inst, cand, cand_owner)
            if c < best - 1e-9:
                sorties, owner, best, improved = cand, cand_owner, c, True
                accepted += 1
                break
    out = _routes(inst.n_drones, sorties, owner)
    return out, {"improved": best < start - 1e-9, "start": start, "end": best,
                 "moves": accepted, "seconds": time.perf_counter() - t0}
