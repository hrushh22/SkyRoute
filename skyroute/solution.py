"""Solutions and the reference feasibility checker.

A solution gives, for each drone, an ordered list of sorties; a sortie is an ordered list of
customer ids (1..n) flown depot -> customers -> depot. Every solver in this repo is scored by
`evaluate`, so all of them are judged by the same rules:

* each customer is served exactly once, by at most `n_drones` drones;
* a sortie carries at most `max_payload` kg;
* service at a customer starts no later than its time window end (early arrival waits, hovering);
* the sortie's energy, with payload-dependent power, stays within the usable battery;
* every drone is back at the depot by the horizon.

Timing rule: a drone is ready `swap_min` after it lands. A sortie departs when the drone is
ready, or later if that avoids waiting at its first customer ("just in time").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .instance import Instance

TOL = 1e-6


@dataclass
class SortieResult:
    depart: float
    land: float
    flight_min: float
    energy_wh: float
    violations: list[str] = field(default_factory=list)


@dataclass
class Evaluation:
    feasible: bool
    violations: list[str]
    flight_min: float  # objective: total flight time of all sorties
    energy_wh: float
    makespan: float  # time the last drone lands
    n_sorties: int
    sorties: list[SortieResult]


@dataclass
class Solution:
    routes: list[list[list[int]]]  # drone -> sorties -> customer ids

    @property
    def sorties(self) -> list[list[int]]:
        return [s for drone in self.routes for s in drone]

    @classmethod
    def from_sorties(cls, inst: Instance, sorties: list[list[int]]) -> Solution:
        """Assign sorties, in the given order, to whichever drone is ready first."""
        ready = np.zeros(inst.n_drones)
        routes: list[list[list[int]]] = [[] for _ in range(inst.n_drones)]
        for s in sorties:
            k = int(np.argmin(ready))
            r = simulate_sortie(inst, s, ready[k])
            routes[k].append(list(s))
            ready[k] = r.land + inst.drone.swap_min
        return cls(routes)

    def to_dict(self) -> dict:
        return {"routes": self.routes}


def simulate_sortie(inst: Instance, sortie: list[int], ready: float) -> SortieResult:
    spec = inst.drone
    t_mat = inst.routing.time
    dem = inst.demand
    v: list[str] = []
    payload = float(sum(dem[c - 1] for c in sortie))
    if payload > spec.max_payload + TOL:
        v.append(f"payload {payload:.2f} kg > {spec.max_payload} kg")

    first = sortie[0]
    depart = max(ready, inst.tw[first - 1, 0] - t_mat[0, first])
    t, pos, m, energy, flight = depart, 0, payload, 0.0, 0.0
    for c in sortie:
        leg = t_mat[pos, c]
        t += leg
        flight += leg
        energy += spec.energy_wh(m, leg)
        early, late = inst.tw[c - 1]
        if t > late + TOL:
            v.append(f"customer {c} reached at {t:.1f} min, window ends {late:.1f}")
        if t < early:
            energy += spec.energy_wh(m, early - t)
            t = early
        energy += spec.energy_wh(m, spec.service_min)
        t += spec.service_min
        m -= dem[c - 1]
        pos = c
    leg = t_mat[pos, 0]
    t += leg
    flight += leg
    energy += spec.energy_wh(max(m, 0.0), leg)
    if energy > spec.usable_wh + TOL:
        v.append(f"sortie energy {energy:.1f} Wh > usable {spec.usable_wh:.1f} Wh")
    if t > inst.horizon + TOL:
        v.append(f"lands at {t:.1f} min, after horizon {inst.horizon:.1f}")
    return SortieResult(depart, t, flight, float(energy), v)


def evaluate(inst: Instance, sol: Solution) -> Evaluation:
    violations: list[str] = []
    if len(sol.routes) > inst.n_drones:
        violations.append(f"{len(sol.routes)} drones used, fleet has {inst.n_drones}")

    seen = [c for s in sol.sorties for c in s]
    bad = [c for c in seen if not (1 <= c <= inst.n)]
    if bad:
        violations.append(f"unknown customer ids {sorted(set(bad))}")
        return Evaluation(False, violations, np.inf, np.inf, np.inf, len(sol.sorties), [])
    counts = np.bincount(seen, minlength=inst.n + 1)[1:]
    if np.any(counts == 0):
        violations.append(f"customers not served: {list(np.flatnonzero(counts == 0) + 1)}")
    if np.any(counts > 1):
        violations.append(f"customers served twice: {list(np.flatnonzero(counts > 1) + 1)}")

    results: list[SortieResult] = []
    makespan = 0.0
    for k, drone in enumerate(sol.routes):
        ready = 0.0
        for s in drone:
            if not s:
                violations.append(f"drone {k} has an empty sortie")
                continue
            r = simulate_sortie(inst, s, ready)
            violations += [f"drone {k} sortie {s}: {msg}" for msg in r.violations]
            results.append(r)
            ready = r.land + inst.drone.swap_min
            makespan = max(makespan, r.land)

    return Evaluation(
        feasible=not violations,
        violations=violations,
        flight_min=float(sum(r.flight_min for r in results)),
        energy_wh=float(sum(r.energy_wh for r in results)),
        makespan=makespan,
        n_sorties=len(results),
        sorties=results,
    )
