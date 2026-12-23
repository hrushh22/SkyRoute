import numpy as np
import pytest

from skyroute import DroneSpec, GeneratorConfig, Instance, Solution, evaluate, generate
from skyroute.baselines import repair_energy, solve_greedy, solve_legacy_ga

SEEDS = [10_000, 10_002, 10_004]


def small(seed, n=10, **kw):
    return generate(GeneratorConfig(n_customers=n, **kw), seed)


@pytest.mark.parametrize("seed", [10_000, 10_002, 10_003, 10_004, 10_005, 10_006])
def test_greedy_feasible(seed):
    inst = small(seed)
    ev = evaluate(inst, solve_greedy(inst))
    assert ev.feasible, ev.violations


def test_greedy_clustered_feasible():
    inst = small(10_001, layout="clustered")
    assert evaluate(inst, solve_greedy(inst)).feasible


def test_scaling_round_trip():
    from skyroute.baselines.pyvrp_solver import (
        MASS_SCALE,
        TIME_SCALE,
        to_units_down,
        to_units_up,
    )

    x = np.array([0.0, 0.1, 2.5, 12.345678, 5.0])
    up, down = to_units_up(x, TIME_SCALE), to_units_down(x, TIME_SCALE)
    assert np.all(up / TIME_SCALE >= x - 1e-9) and np.all(down / TIME_SCALE <= x + 1e-9)
    assert np.all(up - down <= 1)
    assert np.all(up / TIME_SCALE - x < 1 / TIME_SCALE)
    # exact grid values do not jump a unit (demands are multiples of 0.1 kg)
    assert list(to_units_up(np.array([0.1, 0.3, 2.5]), MASS_SCALE)) == [100, 300, 2500]
    assert list(to_units_down(np.array([0.1, 0.3, 2.5]), MASS_SCALE)) == [100, 300, 2500]


def tiny_battery_instance():
    spec = DroneSpec(battery_wh=30.0, reserve=0.0, swap_min=2.0)
    cust = np.array([[5.5, 5.0], [6.0, 5.0], [6.5, 5.0], [7.0, 5.0]])
    return Instance(
        depot=[5.0, 5.0], customers=cust, demand=np.full(4, 0.5),
        tw=np.tile([0.0, 500.0], (4, 1)), n_drones=1, horizon=500.0, drone=spec,
    )  # fmt: skip


def test_repair_energy_splits():
    inst = tiny_battery_instance()
    one = Solution([[[1, 2, 3, 4]]])
    ev = evaluate(inst, one)
    assert not ev.feasible and any("energy" in v for v in ev.violations)
    fixed = repair_energy(inst, one)
    ev2 = evaluate(inst, fixed)
    assert ev2.feasible, ev2.violations
    assert sorted(c for s in fixed.sorties for c in s) == [1, 2, 3, 4]
    assert len(fixed.routes[0]) > 1
    assert [c for s in fixed.routes[0] for c in s] == [1, 2, 3, 4]  # order preserved


def test_repair_energy_keeps_feasible_solution():
    inst = small(10_000)
    sol = solve_greedy(inst)
    assert repair_energy(inst, sol).routes == sol.routes


def test_legacy_ga_runs():
    inst = small(10_000, n=8)
    sol, info = solve_legacy_ga(inst, time_limit_s=1.0, seed=0)
    ev = evaluate(inst, sol)
    assert info["generations"] >= 1
    assert sorted(c for s in sol.sorties for c in s) == list(range(1, 9))
    assert np.isfinite(ev.flight_min)


@pytest.mark.parametrize("seed", SEEDS)
def test_pyvrp_matches_checker(seed):
    pytest.importorskip("pyvrp")
    from skyroute.baselines.pyvrp_solver import solve_pyvrp

    inst = small(seed)
    sol, info = solve_pyvrp(inst, 2.0)
    ev = evaluate(inst, sol)
    assert ev.feasible == info["feasible"]
    assert ev.feasible, ev.violations
    # No assertion against greedy: PyVRP cannot model payload-dependent energy, and the
    # energy repair can make its plan longer than greedy's. The benchmark reports that gap.
    assert isinstance(info["raw_feasible"], bool)


def test_pyvrp_warm_start():
    pytest.importorskip("pyvrp")
    from skyroute.baselines.pyvrp_solver import solve_pyvrp

    inst = small(10_000)
    g = solve_greedy(inst)
    sol, info = solve_pyvrp(inst, 1.0, initial_sorties=g.sorties)
    assert info["warm_start"]
    assert evaluate(inst, sol).feasible


def test_ortools_energy_conservative():
    pytest.importorskip("ortools")
    from skyroute.baselines.ortools_solver import solve_ortools

    inst = small(10_000, n=8, n_drones=4)
    sol, info = solve_ortools(inst, 2.0)
    if not info["found"]:
        pytest.skip("OR-Tools found no solution under the conservative energy cap")
    ev = evaluate(inst, sol)
    assert ev.feasible, ev.violations


def test_ortools_reports_failure_cleanly():
    pytest.importorskip("ortools")
    from skyroute.baselines.ortools_solver import solve_ortools

    inst = small(10_000, n=10, n_drones=1)
    sol, info = solve_ortools(inst, 1.0)
    ev = evaluate(inst, sol)
    assert ev.feasible == info["feasible"]
