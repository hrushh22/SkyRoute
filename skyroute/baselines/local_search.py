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


def _cost(inst: Instance, sorties: list[list[int]]) -> float:
    ev = evaluate(inst, Solution.from_sorties(inst, sorties))
    return ev.flight_min if ev.feasible else float("inf")


def _moves(sorties: list[list[int]], rng: random.Random):
    """Yield neighbouring sortie lists in random order (relocate, swap, 2-opt)."""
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
        yield [s for s in new if s]


def improve(inst: Instance, sol: Solution, time_limit_s: float = 5.0,
            seed: int = 0) -> tuple[Solution, dict]:
    """First-improvement local search from `sol` (which must be feasible) within the time limit."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    sorties = [list(s) for s in sol.sorties]
    best = _cost(inst, sorties)
    start = best
    if best == float("inf"):
        info = {"improved": False, "start": None, "end": None, "moves": 0, "note": "infeasible"}
        return sol, info
    accepted = 0
    improved = True
    while improved and time.perf_counter() - t0 < time_limit_s:
        improved = False
        for cand in _moves(sorties, rng):
            if time.perf_counter() - t0 >= time_limit_s:
                break
            c = _cost(inst, cand)
            if c < best - 1e-9:
                sorties, best, improved = cand, c, True
                accepted += 1
                break
    out = Solution.from_sorties(inst, sorties)
    return out, {"improved": best < start - 1e-9, "start": start, "end": best,
                 "moves": accepted, "seconds": time.perf_counter() - t0}
