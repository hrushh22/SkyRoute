"""Google OR-Tools routing baseline with virtual vehicles for multi-trip sorties.

Modelling
* Each drone becomes `T` virtual vehicles (its trips). Trip t+1 of a drone may only start
  `swap_min` after trip t ends; this is posted as a constraint on the time-dimension cumuls and
  only counts the swap when trip t is actually used, so empty trips do not delay later ones.
* Time dimension: arc time = flight time + service time at the origin, waiting allowed, customer
  windows [early, late], every route ends by the horizon.
* Capacity dimension: payload in integer grams.
* Energy is modelled conservatively: a trip may last at most usable_wh / P(max_payload) hours of
  flight, service and waiting, i.e. the worst-case power for every minute. Any OR-Tools solution
  is therefore energy-feasible, at the price of shorter, less efficient sorties.
* Times are integers in 0.01 minute units; flight, service and window starts round up, window
  ends, the horizon and the trip span cap round down.
* The objective is total flight time (arc cost excludes service time).
* Search: PATH_CHEAPEST_ARC first solution, then GUIDED_LOCAL_SEARCH until the time limit.
"""

from __future__ import annotations

import math
import time

from ..instance import Instance
from ..solution import Solution, evaluate
from .greedy import repair_energy, solve_greedy
from .pyvrp_solver import MASS_SCALE, TIME_SCALE, to_units_down, to_units_up


def default_trips(inst: Instance) -> int:
    """Trips per drone: enough for the greedy sortie count plus slack, capped for model size."""
    ev = evaluate(inst, solve_greedy(inst))
    most = max((len(r) for r in solve_greedy(inst).routes), default=1)
    need = max(most, math.ceil(ev.n_sorties / inst.n_drones)) + 2
    return int(min(max(need, 3), math.ceil(inst.n / inst.n_drones) + 2, 14))


def solve_ortools(
    inst: Instance,
    time_limit_s: float,
    max_trips_per_drone: int | None = None,
    conservative_energy: bool = True,
    initial_routes: list[list[list[int]]] | None = None,
) -> tuple[Solution, dict]:
    """Solve with OR-Tools routing.

    `initial_routes` (drone -> sorties, e.g. from the greedy solver) is used as the starting
    assignment when it fits the model; otherwise the PATH_CHEAPEST_ARC first solution is used.
    With `conservative_energy=False` the energy cap is dropped and violating sorties are split
    afterwards by `repair_energy` (the same treatment as PyVRP); `raw_feasible` in the returned
    info then says whether the unrepaired solution already passed the checker.
    """
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    t0 = time.perf_counter()
    spec = inst.drone
    n, k_drones = inst.n, inst.n_drones
    trips = max_trips_per_drone or default_trips(inst)
    n_veh = k_drones * trips
    empty = Solution([[] for _ in range(k_drones)])

    travel = to_units_up(inst.routing.time, TIME_SCALE)
    service = int(to_units_up(spec.service_min, TIME_SCALE))
    swap = int(to_units_up(spec.swap_min, TIME_SCALE))
    horizon = int(to_units_down(inst.horizon, TIME_SCALE))
    early = to_units_up(inst.tw[:, 0], TIME_SCALE)
    late = to_units_down(inst.tw[:, 1], TIME_SCALE)
    demand = to_units_up(inst.demand, MASS_SCALE)
    cap = int(to_units_down(spec.max_payload, MASS_SCALE))
    p_worst_w = float(spec.power_w(spec.max_payload))
    span_cap = int(to_units_down(spec.usable_wh * 60.0 / p_worst_w, TIME_SCALE))

    mgr = pywrapcp.RoutingIndexManager(n + 1, n_veh, 0)
    routing = pywrapcp.RoutingModel(mgr)

    def travel_cb(i, j):
        return int(travel[mgr.IndexToNode(i), mgr.IndexToNode(j)])

    def time_cb(i, j):
        a = mgr.IndexToNode(i)
        return int(travel[a, mgr.IndexToNode(j)]) + (service if a != 0 else 0)

    def demand_cb(i):
        a = mgr.IndexToNode(i)
        return int(demand[a - 1]) if a != 0 else 0

    cost_idx = routing.RegisterTransitCallback(travel_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(cost_idx)
    time_idx = routing.RegisterTransitCallback(time_cb)
    routing.AddDimension(time_idx, horizon, horizon, False, "Time")
    tdim = routing.GetDimensionOrDie("Time")
    cap_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(cap_idx, 0, [cap] * n_veh, True, "Load")

    for c in range(1, n + 1):
        lo, hi = int(early[c - 1]), int(max(late[c - 1], early[c - 1]))
        tdim.CumulVar(mgr.NodeToIndex(c)).SetRange(lo, hi)
    for v in range(n_veh):
        tdim.CumulVar(routing.End(v)).SetMax(horizon)
        if conservative_energy:
            tdim.SetSpanUpperBoundForVehicle(span_cap, v)

    solver = routing.solver()
    # earliest start of a trip whose first stop is `index`: window start minus the flight there
    n_idx = routing.Size() + n_veh
    lead = [0] * n_idx
    for i in range(n_idx):
        node = mgr.IndexToNode(i)
        if node != 0:
            lead[i] = int(early[node - 1] - travel[0, node])
    used = [
        solver.IsDifferentCstVar(routing.NextVar(routing.Start(v)), routing.End(v))
        for v in range(n_veh)
    ]
    for d in range(k_drones):
        for t in range(trips):
            v = d * trips + t
            start_v = tdim.CumulVar(routing.Start(v))
            if t > 0:
                prev = v - 1
                ready = tdim.CumulVar(routing.End(prev)) + used[prev] * swap
                solver.Add(start_v >= ready)
            else:
                ready = solver.IntConst(0)
            if conservative_energy:
                # Just-in-time departure as in `simulate_sortie`: leave when the drone is ready,
                # or later only if that avoids hovering at the first stop. Pinning the start
                # keeps the hovering time identical to the checker's, so the energy cap is exact.
                first_lead = solver.Element(lead, routing.NextVar(routing.Start(v)))
                solver.Add(start_v == solver.Max(ready, first_lead))
                # an unused trip passes the ready time on unchanged (its lead entry is 0)
                solver.Add(tdim.CumulVar(routing.End(v)) <= start_v + used[v] * horizon)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.FromMilliseconds(int(max(time_limit_s, 0.1) * 1000))
    assignment = None
    warm = False
    if initial_routes is not None and max(map(len, initial_routes), default=0) <= trips:
        routing.CloseModelWithParameters(params)
        vehicle_routes: list[list[int]] = [[] for _ in range(n_veh)]
        for d, drone in enumerate(initial_routes[:k_drones]):
            for t, sortie in enumerate(drone):
                vehicle_routes[d * trips + t] = [int(c) for c in sortie]
        start = routing.ReadAssignmentFromRoutes(vehicle_routes, True)
        if start is not None:
            warm = True
            assignment = routing.SolveFromAssignmentWithParameters(start, params)
    if assignment is None:
        assignment = routing.SolveWithParameters(params)

    info = {
        "status": int(routing.status()),
        "trips_per_drone": trips,
        "warm_start": warm,
        "span_cap_min": span_cap / TIME_SCALE,
        "runtime_s": time.perf_counter() - t0,
    }
    if assignment is None:
        info.update(feasible=False, raw_feasible=False, found=False)
        return empty, info

    routes: list[list[list[int]]] = [[] for _ in range(k_drones)]
    for v in range(n_veh):
        idx = routing.Start(v)
        sortie: list[int] = []
        while not routing.IsEnd(idx):
            node = mgr.IndexToNode(idx)
            if node != 0:
                sortie.append(node)
            idx = assignment.Value(routing.NextVar(idx))
        if sortie:
            routes[v // trips].append(sortie)
    sol = Solution(routes)
    ev = evaluate(inst, sol)
    raw_ok = ev.feasible
    if not conservative_energy:
        sol = repair_energy(inst, sol)
        ev = evaluate(inst, sol)
    info.update(
        found=True,
        feasible=ev.feasible,
        raw_feasible=raw_ok,
        objective=assignment.ObjectiveValue() / TIME_SCALE,
        violations=ev.violations,
    )
    return sol, info
