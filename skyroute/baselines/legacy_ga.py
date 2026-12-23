"""Re-measurement of the original GA / PSO / ACO hybrid on the constrained problem.

The original script (legacy/main2.py) searched one giant-tour permutation of the stops with a
genetic algorithm (ordered crossover, swap mutation), a particle-swarm step (rounded velocity
update with duplicate repair) and an ant-colony step (pheromone-weighted reconstruction). It had
no battery, payload, time-window or fleet model. Here the same three operators evolve a giant
tour, and a greedy split decodes it into sorties: walk the tour, append each customer to the
open sortie while `simulate_sortie` stays feasible, otherwise close the sortie and open the next
one on the drone that is ready first. Fitness is total flight minutes plus a large penalty per
violated sortie. Nothing here is tuned; it exists to measure the original idea honestly.
"""

from __future__ import annotations

import time

import numpy as np

from ..instance import Instance
from ..solution import Solution, evaluate, simulate_sortie

PENALTY = 1000.0


def decode(inst: Instance, tour: list[int]) -> tuple[Solution, float]:
    """Split a giant tour into sorties; returns the solution and its penalised fitness."""
    spec = inst.drone
    ready = np.zeros(inst.n_drones)
    routes: list[list[list[int]]] = [[] for _ in range(inst.n_drones)]
    flight = 0.0
    bad = 0
    cur: list[int] = []

    def close():
        nonlocal flight, bad, cur
        k = int(np.argmin(ready))
        r = simulate_sortie(inst, cur, ready[k])
        bad += bool(r.violations)
        flight += r.flight_min
        routes[k].append(cur)
        ready[k] = r.land + spec.swap_min
        cur = []

    for c in tour:
        k = int(np.argmin(ready))
        if cur and simulate_sortie(inst, cur + [c], ready[k]).violations:
            close()
        cur.append(c)
    if cur:
        close()
    return Solution(routes), flight + PENALTY * bad


def _ox(rng, p1: list[int], p2: list[int]) -> list[int]:
    size = len(p1)
    a, b = sorted(rng.choice(size, 2, replace=False)) if size > 1 else (0, 0)
    mid = set(p1[a:b])
    rest = [g for g in p2 if g not in mid]
    return rest[:a] + p1[a:b] + rest[a:]


def _swap(rng, tour: list[int], rate: float = 0.2) -> list[int]:
    tour = list(tour)
    if len(tour) > 1 and rng.random() < rate:
        i, j = rng.choice(len(tour), 2, replace=False)
        tour[i], tour[j] = tour[j], tour[i]
    return tour


def _pso_step(rng, tour, best_own, best_glob, vel, n):
    """Rank-space PSO move followed by the original dedupe-and-append repair."""
    pos = np.array(tour, float)
    cog = 1.5 * rng.random() * (np.array(best_own, float) - pos)
    soc = 1.5 * rng.random() * (np.array(best_glob, float) - pos)
    vel = 0.7 * vel + cog + soc
    new = np.clip(np.round(pos + vel), 1, n).astype(int).tolist()
    out = list(dict.fromkeys(new))
    seen = set(out)
    out += [c for c in range(1, n + 1) if c not in seen]
    return out, vel


def _aco_rebuild(rng, tour, pher, tm, alpha=1.0):
    """Rebuild a tour node by node, weighted by pheromone over travel time."""
    remaining = set(tour[1:])
    cur = tour[0]
    out = [cur]
    while remaining:
        cand = np.fromiter(remaining, int)
        w = (pher[cur, cand] ** alpha) / (tm[cur, cand] + 1e-9)
        nxt = int(rng.choice(cand, p=w / w.sum()))
        out.append(nxt)
        remaining.remove(nxt)
        cur = nxt
    return out


def solve_legacy_ga(
    inst: Instance, time_limit_s: float = 10.0, seed: int = 0, pop_size: int = 30
) -> tuple[Solution, dict]:
    rng = np.random.default_rng(seed)
    n = inst.n
    t0 = time.perf_counter()
    if n == 0:
        return Solution([[] for _ in range(inst.n_drones)]), {"generations": 0}
    tm = inst.routing.time
    pher = np.ones((n + 1, n + 1))
    pop = [(rng.permutation(n) + 1).tolist() for _ in range(pop_size)]
    fit = [decode(inst, t)[1] for t in pop]
    vel = [np.zeros(n) for _ in pop]
    own = [list(t) for t in pop]
    own_fit = list(fit)
    b = int(np.argmin(fit))
    best, best_fit = list(pop[b]), fit[b]
    gen = 0
    while time.perf_counter() - t0 < time_limit_s:
        gen += 1
        # GA phase: fitness-proportional selection, ordered crossover, swap mutation
        w = 1.0 / (np.array(fit) + 1e-9)
        w /= w.sum()
        nxt = []
        for _ in range(pop_size // 2):
            i, j = rng.choice(pop_size, 2, p=w)
            nxt += [_swap(rng, _ox(rng, pop[i], pop[j])), _swap(rng, _ox(rng, pop[j], pop[i]))]
        pop = nxt[:pop_size]
        while len(pop) < pop_size:
            pop.append(list(best))
        # PSO phase
        for i in range(len(pop)):
            pop[i], vel[i] = _pso_step(rng, pop[i], own[i], best, vel[i], n)
        # ACO phase: rebuild, then deposit pheromone along the evolved tours
        pop = [_aco_rebuild(rng, t, pher, tm) if rng.random() < 0.3 else t for t in pop]
        fit = [decode(inst, t)[1] for t in pop]
        pher *= 0.9
        for t, f in zip(pop, fit, strict=True):
            for a, c in zip(t[:-1], t[1:], strict=True):
                pher[a, c] += 1.0 / (f + 1e-9)
        for i, (t, f) in enumerate(zip(pop, fit, strict=True)):
            if f < own_fit[i]:
                own[i], own_fit[i] = list(t), f
            if f < best_fit:
                best, best_fit = list(t), f
    sol, _ = decode(inst, best)
    ev = evaluate(inst, sol)
    return sol, {"generations": gen, "fitness": best_fit, "feasible": ev.feasible}
