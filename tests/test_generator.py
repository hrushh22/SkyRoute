import numpy as np
import pytest

from skyroute import GeneratorConfig, Solution, evaluate, generate
from skyroute.generator import _direct_ok
from skyroute.geometry import points_inside


@pytest.mark.parametrize("layout", ["uniform", "clustered"])
@pytest.mark.parametrize("seed", range(5))
def test_generated_instances_are_valid(layout, seed):
    inst = generate(GeneratorConfig(n_customers=30, layout=layout), seed)
    assert inst.n == 30
    assert 2 <= len(inst.zones) <= 5
    assert np.all((inst.customers >= 0) & (inst.customers <= 10))
    for z in inst.zones:
        assert not points_inside(inst.points, z).any()
    assert _direct_ok(inst).all()
    assert np.all(inst.tw[:, 0] <= inst.tw[:, 1])


def test_same_seed_same_instance():
    cfg = GeneratorConfig(n_customers=20)
    a, b = generate(cfg, 7), generate(cfg, 7)
    np.testing.assert_array_equal(a.customers, b.customers)
    np.testing.assert_array_equal(a.tw, b.tw)
    np.testing.assert_array_equal(a.routing.time, b.routing.time)
    assert not np.array_equal(a.customers, generate(cfg, 8).customers)


def test_one_customer_per_sortie_respects_each_customer():
    # With enough drones, direct sorties in deadline order must be feasible on every customer
    # constraint; only fleet timing can break it.
    inst = generate(GeneratorConfig(n_customers=15, n_drones=15), 3)
    order = np.argsort(inst.tw[:, 1]) + 1
    ev = evaluate(inst, Solution.from_sorties(inst, [[int(c)] for c in order]))
    assert ev.feasible, ev.violations


def test_bad_layout():
    with pytest.raises(ValueError):
        generate(GeneratorConfig(layout="spiral"), 0)
