"""PyVRP (hybrid genetic search / iterated local search) baseline.

Verified against PyVRP 0.14: multi-trip routes through `reload_depots`, a depot
`service_duration` that is paid at every depot visit except the final return, per-client time
windows with a hard end, directed durations, and `initial_solution` in `pyvrp.solve`.

Mapping to the drone problem
* One vehicle type with `num_available = n_drones`; the single depot is also the reload depot, so
  a PyVRP route is one drone and its trips are that drone's sorties.
* Depot `service_duration = swap_min` is the battery swap between sorties. It is also charged
  before the first sortie, so the whole timeline is shifted by `swap_min` (time windows and the
  horizon are shifted too) which makes the first departure happen at real time 0.
* Scaling: times are integers in units of 1/TIME_SCALE minute (0.01 min). Travel times, service
  and swap are rounded UP, window ends and the horizon are rounded DOWN, so any PyVRP schedule is
  at least as tight as the real one. Payload is integer grams (x1000), demands rounded up and
  capacity rounded down. Cost is `unit_distance_cost = 1` over an edge "distance" equal to the
  scaled travel time, so the objective is total flight time (waiting and swaps are free).
* Energy depends on the payload still on board and cannot be expressed. The raw PyVRP solution
  is evaluated first (`raw_feasible`), then `repair_energy` splits violating sorties.
"""

from __future__ import annotations

import time

import numpy as np

from ..instance import Instance
from ..solution import Solution, evaluate
from .greedy import repair_energy

TIME_SCALE = 100  # integer units per minute
MASS_SCALE = 1000  # integer units per kg


def to_units_up(x, scale: int) -> np.ndarray:
    """Round up to the integer grid; the 1e-9 slack keeps exact multiples from jumping a unit."""
    return np.ceil(np.asarray(x, float) * scale - 1e-9).astype(np.int64)


def to_units_down(x, scale: int) -> np.ndarray:
    return np.floor(np.asarray(x, float) * scale + 1e-9).astype(np.int64)


def build_model(inst: Instance):
    from pyvrp import Model

    spec = inst.drone
    swap = int(to_units_up(spec.swap_min, TIME_SCALE))
    t_up = to_units_up(inst.routing.time, TIME_SCALE)
    m = Model()
    locs = [m.add_location(float(x), float(y)) for x, y in inst.points]
    depot = m.add_depot(locs[0], tw_early=0,
                        tw_late=int(to_units_down(inst.horizon, TIME_SCALE)) + swap,
                        service_duration=swap)  # fmt: skip
    demand = to_units_up(inst.demand, MASS_SCALE)
    service = int(to_units_up(spec.service_min, TIME_SCALE))
    early = to_units_up(inst.tw[:, 0], TIME_SCALE) + swap
    late = to_units_down(inst.tw[:, 1], TIME_SCALE) + swap
    for i in range(inst.n):
        m.add_client(locs[i + 1], delivery=[int(demand[i])], service_duration=service,
                     tw_early=int(early[i]), tw_late=int(max(late[i], early[i])))  # fmt: skip
    m.add_vehicle_type(
        inst.n_drones,
        capacity=[int(to_units_down(spec.max_payload, MASS_SCALE))],
        start_depot=depot, end_depot=depot, reload_depots=[depot],
        unit_distance_cost=1, unit_duration_cost=0,
    )  # fmt: skip
    for i in range(inst.n + 1):
        for j in range(inst.n + 1):
            if i != j:
                d = int(t_up[i, j])
                m.add_edge(locs[i], locs[j], distance=d, duration=d)
    return m


def solution_to_sorties(sol) -> list[list[list[int]]]:
    """PyVRP solution -> drone -> sorties (customer ids = client index + 1)."""
    routes = []
    for r in sol.routes():
        trips: dict[int, list[int]] = {}
        for a in r.schedule():
            if a.type.name == "CLIENT":
                trips.setdefault(a.trip, []).append(int(a.idx) + 1)
        routes.append([trips[t] for t in sorted(trips)])
    return routes


def sorties_to_solution(inst: Instance, data, routes: list[list[list[int]]]):
    """Drone -> sorties to a PyVRP Solution (reload = depot 0 between sorties)."""
    from pyvrp import Activity, ActivityType, Route
    from pyvrp import Solution as PySolution

    out = []
    for drone in routes[: inst.n_drones]:
        acts: list[Activity] = []
        for s in drone:
            if acts:
                acts.append(Activity(ActivityType.DEPOT, 0))
            acts += [Activity(ActivityType.CLIENT, c - 1) for c in s]
        if acts:
            out.append(Route(data, acts, 0))
    return PySolution(data, out)


def solve_pyvrp(
    inst: Instance,
    time_limit_s: float,
    seed: int = 0,
    initial_sorties: list[list[int]] | None = None,
) -> tuple[Solution, dict]:
    """Solve with PyVRP, then repair energy violations.

    `initial_sorties` is a list of sorties (as `Solution.sorties`); they are assigned to drones
    with `Solution.from_sorties` and handed to `pyvrp.solve(initial_solution=...)` as a warm start.
    """
    from pyvrp import solve
    from pyvrp.stop import MaxRuntime

    t0 = time.perf_counter()
    m = build_model(inst)
    data = m.data()
    init = None
    if initial_sorties:
        warm = Solution.from_sorties(inst, [list(s) for s in initial_sorties])
        init = sorties_to_solution(inst, data, warm.routes)
    res = solve(data, MaxRuntime(max(time_limit_s, 0.1)), seed=seed, display=False,
                initial_solution=init)  # fmt: skip
    best = res.best
    raw = Solution(solution_to_sorties(best))
    raw.routes += [[] for _ in range(inst.n_drones - len(raw.routes))]
    raw_ev = evaluate(inst, raw)
    fixed = repair_energy(inst, raw)
    fixed_ev = evaluate(inst, fixed)
    info = {
        "raw_feasible": raw_ev.feasible,
        "raw_violations": raw_ev.violations,
        "feasible": fixed_ev.feasible,
        "pyvrp_feasible": bool(best.is_feasible()),
        "pyvrp_cost": int(best.distance()) / TIME_SCALE,
        "warm_start": init is not None,
        "iterations": getattr(res, "num_iterations", None),
        "runtime_s": time.perf_counter() - t0,
    }
    return fixed, info
