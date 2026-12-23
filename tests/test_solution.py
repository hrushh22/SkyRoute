"""Feasibility checker against hand-computed numbers.

Setup: no zones, no wind, airspeed 1 km/min, so flight time = distance. Default drone:
P(m) = 70.7 * (2 + m) ** 1.5 W, usable battery 240 Wh, 1 min service, 5 min swap.
"""

import numpy as np
import pytest

from skyroute import DroneSpec, Instance, Solution, evaluate
from skyroute.solution import simulate_sortie

SPEC = DroneSpec()


def P(m):
    return 70.7 * (2 + m) ** 1.5


def make(customers, demand, tw, n_drones=1, horizon=240.0, zones=(), spec=SPEC):
    return Instance(
        depot=(0, 0), customers=customers, demand=demand, tw=tw, zones=list(zones),
        n_drones=n_drones, horizon=horizon, drone=spec,
    )


def line_instance(**kw):
    # customer 1 at 3 km east, customer 2 at 7 km east
    defaults = dict(customers=[[3, 0], [7, 0]], demand=[1.0, 0.5], tw=[[0, 100], [0, 100]])
    defaults.update(kw)
    return make(**defaults)


def test_single_sortie_by_hand():
    inst = line_instance()
    ev = evaluate(inst, Solution([[[1, 2]]]))
    assert ev.feasible, ev.violations
    # depart 0; fly 3 min with 1.5 kg; serve 1 min; fly 4 min with 0.5 kg; serve 1; fly 7 home empty
    energy = (P(1.5) * (3 + 1) + P(0.5) * (4 + 1) + P(0.0) * 7) / 60
    assert ev.flight_min == pytest.approx(14.0)
    assert ev.energy_wh == pytest.approx(energy)
    assert ev.makespan == pytest.approx(16.0)


def test_order_changes_energy_not_distance():
    inst = line_instance()
    a = evaluate(inst, Solution([[[1, 2]]]))
    b = evaluate(inst, Solution([[[2, 1]]]))
    assert a.flight_min == pytest.approx(b.flight_min)
    assert a.energy_wh != pytest.approx(b.energy_wh)


def test_just_in_time_departure_and_hover_wait():
    inst = line_instance(tw=[[10, 100], [30, 100]])
    r = simulate_sortie(inst, [1, 2], ready=0.0)
    assert r.depart == pytest.approx(7.0)  # arrive at customer 1 exactly at 10
    # at customer 2: arrive 10 + 1 + 4 = 15, hover until 30 carrying 0.5 kg
    energy = (P(1.5) * 4 + P(0.5) * (4 + 15 + 1) + P(0.0) * 7) / 60
    assert r.energy_wh == pytest.approx(energy)
    assert r.land == pytest.approx(30 + 1 + 7)


def test_late_arrival_is_infeasible():
    inst = line_instance(tw=[[0, 100], [0, 6]])
    ev = evaluate(inst, Solution([[[1, 2]]]))
    assert not ev.feasible
    assert any("window ends" in v for v in ev.violations)


def test_payload_limit():
    inst = line_instance(demand=[2.0, 1.0])
    ev = evaluate(inst, Solution([[[1, 2]]]))
    assert any("payload" in v for v in ev.violations)


def test_battery_limit():
    small = DroneSpec(battery_wh=50.0)  # 40 Wh usable; the sortie needs about 78 Wh
    inst = line_instance(spec=small)
    ev = evaluate(inst, Solution([[[1, 2]]]))
    assert any("energy" in v for v in ev.violations)


def test_horizon():
    inst = line_instance(horizon=15.0)
    ev = evaluate(inst, Solution([[[1, 2]]]))
    assert any("horizon" in v for v in ev.violations)


def test_coverage_errors():
    inst = line_instance()
    assert any("not served" in v for v in evaluate(inst, Solution([[[1]]])).violations)
    assert any("twice" in v for v in evaluate(inst, Solution([[[1, 2], [1]]])).violations)
    assert any("unknown" in v for v in evaluate(inst, Solution([[[1, 3]]])).violations)
    two = Solution([[[1]], [[2]]])
    assert any("drones used" in v for v in evaluate(inst, two).violations)


def test_second_sortie_waits_for_battery_swap():
    inst = line_instance()
    ev = evaluate(inst, Solution([[[1], [2]]]))
    assert ev.feasible
    first, second = ev.sorties
    assert first.land == pytest.approx(7.0)  # 3 + 1 + 3
    assert second.depart == pytest.approx(12.0)  # + 5 min swap
    assert ev.makespan == pytest.approx(12 + 7 + 1 + 7)


def test_from_sorties_uses_the_first_ready_drone():
    inst = line_instance(n_drones=2)
    sol = Solution.from_sorties(inst, [[1], [2]])
    assert sol.routes == [[[1]], [[2]]]
    assert evaluate(inst, sol).makespan == pytest.approx(15.0)


def test_zone_detour_counts_in_flight_time():
    from skyroute.geometry import rectangle

    zone = rectangle((2.0, 0.0), 2.0, 2.0)
    inst = make([[4, 0]], [1.0], [[0, 100]], zones=[zone])
    ev = evaluate(inst, Solution([[[1]]]))
    assert ev.flight_min == pytest.approx(2 * (2 * np.sqrt(2) + 2), rel=1e-3)
    path = inst.path(0, 1)
    assert len(path) == 4  # depot, two corners, customer


def test_instance_validation():
    with pytest.raises(ValueError):
        make([[2, 0]], [1.0], [[0, 10]], zones=[np.array([[1, -1], [3, -1], [3, 1], [1, 1.0]])])
    with pytest.raises(ValueError):
        make([[2, 0]], [3.0], [[0, 10]])  # over max payload
    with pytest.raises(ValueError):
        make([[2, 0]], [1.0], [[10, 0]])  # window reversed


def test_json_roundtrip(tmp_path):
    from skyroute.geometry import regular_polygon

    inst = make([[3, 3], [-2, 4]], [1.0, 2.0], [[0, 50], [10, 90]],
                zones=[regular_polygon((0, 2), 0.5)], n_drones=2)
    inst.save(tmp_path / "i.json")
    back = Instance.load(tmp_path / "i.json")
    np.testing.assert_allclose(back.routing.time, inst.routing.time)
    assert back.drone == inst.drone
