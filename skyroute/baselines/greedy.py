"""Nearest-feasible-neighbour constructive heuristic and shared sortie helpers.

Every check goes through `simulate_sortie`, so the result is feasible under exactly the rules of
`evaluate`. Sorties are given to the drone that becomes ready first.
"""

from __future__ import annotations

import numpy as np

from ..instance import Instance
from ..solution import Solution, evaluate, simulate_sortie


def sortie_ok(inst: Instance, sortie: list[int], ready: float) -> bool:
    return not simulate_sortie(inst, sortie, ready).violations


def repair_energy(inst: Instance, sol: Solution) -> Solution:
    """Split every sortie that breaks a constraint into feasible consecutive pieces.

    Customers keep their order and their drone. Each piece is grown while it stays feasible when
    flown at the drone's current ready time; a customer that fits nowhere gets its own sortie
    (and then shows up as a violation in `evaluate`). Pieces after a split start later, so time
    windows can still fail: the caller checks the result with `evaluate`.
    """
    swap = inst.drone.swap_min
    routes: list[list[list[int]]] = []
    for drone in sol.routes:
        ready = 0.0
        out: list[list[int]] = []
        for sortie in drone:
            if not sortie:
                continue
            cur: list[int] = []
            for c in sortie:
                if cur and not sortie_ok(inst, cur + [c], ready):
                    ready = simulate_sortie(inst, cur, ready).land + swap
                    out.append(cur)
                    cur = []
                cur.append(c)
            ready = simulate_sortie(inst, cur, ready).land + swap
            out.append(cur)
        routes.append(out)
    return Solution(routes)


def _extend_key(inst: Instance, last: int, t: float, c: int) -> float:
    """Service start time at c if flown directly from `last` at time t."""
    return max(t + inst.routing.time[last, c], inst.tw[c - 1, 0])


def _construct(inst: Instance) -> Solution:
    spec = inst.drone
    tm = inst.routing.time
    unserved = set(range(1, inst.n + 1))
    ready = np.zeros(inst.n_drones)
    routes: list[list[list[int]]] = [[] for _ in range(inst.n_drones)]
    while unserved:
        k = int(np.argmin(ready))
        # seed with the most urgent customer that this drone can still serve alone
        seed = None
        for c in sorted(unserved, key=lambda c: (inst.tw[c - 1, 1], c)):
            if sortie_ok(inst, [c], ready[k]):
                seed = c
                break
        if seed is None:
            # nobody can start another sortie: leave the rest as infeasible singles
            for c in sorted(unserved, key=lambda c: inst.tw[c - 1, 1]):
                routes[k].append([c])
            break
        sortie = [seed]
        unserved.discard(seed)
        res = simulate_sortie(inst, sortie, ready[k])
        t = res.depart + tm[0, seed]
        t = max(t, inst.tw[seed - 1, 0]) + spec.service_min
        last = seed
        while unserved:
            cands = sorted(unserved, key=lambda c: (_extend_key(inst, last, t, c), c))
            chosen = None
            for c in cands:
                if sortie_ok(inst, sortie + [c], ready[k]):
                    chosen = c
                    break
            if chosen is None:
                break
            t = _extend_key(inst, last, t, chosen) + spec.service_min
            sortie.append(chosen)
            unserved.discard(chosen)
            last = chosen
        res = simulate_sortie(inst, sortie, ready[k])
        routes[k].append(sortie)
        ready[k] = res.land + spec.swap_min
    return Solution(routes)


def _one_per_customer(inst: Instance) -> Solution:
    order = sorted(range(1, inst.n + 1), key=lambda c: (inst.tw[c - 1, 1], c))
    return Solution.from_sorties(inst, [[c] for c in order])


def solve_greedy(inst: Instance) -> Solution:
    """Nearest-feasible-neighbour sorties; falls back to one sortie per customer if that fails."""
    sol = _construct(inst)
    ev = evaluate(inst, sol)
    if ev.feasible:
        return sol
    alt = _one_per_customer(inst)
    ev_alt = evaluate(inst, alt)
    if ev_alt.feasible:
        return alt
    return sol if len(ev.violations) <= len(ev_alt.violations) else alt
