import numpy as np
import pytest

from skyroute.energy import DroneSpec, ground_speed
from skyroute.geometry import (
    ensure_ccw,
    is_convex,
    points_inside,
    rectangle,
    regular_polygon,
    segments_blocked,
)
from skyroute.instance import compute_routing

SQUARE = rectangle((2.0, 0.0), 2.0, 2.0)  # corners (1,-1) (3,-1) (3,1) (1,1)


def test_shapes_are_convex_ccw():
    assert is_convex(SQUARE)
    assert is_convex(regular_polygon((0, 0), 1.0, k=9))
    assert not is_convex(SQUARE[::-1])
    assert is_convex(ensure_ccw(SQUARE[::-1]))


def test_circumscribed_polygon_contains_circle():
    poly = regular_polygon((0, 0), 1.0, k=8)
    ang = np.linspace(0, 2 * np.pi, 200)
    circle = 0.999 * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    assert points_inside(circle, poly).all()


def test_points_inside_strict_interior():
    pts = np.array([[2, 0], [1, 0], [0.5, 0], [3, 1]])
    assert points_inside(pts, SQUARE).tolist() == [True, False, False, False]
    assert points_inside(np.array([[0.95, 0.0]]), SQUARE, margin=0.1)[0]


@pytest.mark.parametrize(
    "a,b,blocked",
    [
        ((0, 0), (4, 0), True),  # straight through
        ((0, 2), (4, 2), False),  # passes above
        ((1, 1), (3, 1), False),  # slides along the top edge
        ((0, 0), (2, 2), False),  # touches only the corner (1,1)
        ((0, 2), (2, 0), True),  # cuts the corner off
        ((0, 0), (1.5, 0), True),  # ends inside
        ((1.5, 2), (2.5, -2), True),  # crosses vertically
    ],
)
def test_segment_blocking(a, b, blocked):
    got = segments_blocked(np.array([a], float), np.array([b], float), [SQUARE])[0]
    assert got == blocked


def test_detour_around_square_matches_hand_computation():
    pts = np.array([[0.0, 0.0], [4.0, 0.0]])
    r = compute_routing(pts, [SQUARE], wind=np.zeros(2), airspeed=1.0)
    expected = 2 * np.sqrt(2) + 2  # (0,0)->(1,1)->(3,1)->(4,0)
    assert r.dist[0, 1] == pytest.approx(expected, rel=1e-3)
    assert r.time[0, 1] == pytest.approx(expected, rel=1e-3)  # 1 km/min, no wind


def test_no_zones_gives_straight_lines():
    pts = np.random.default_rng(0).uniform(0, 10, size=(6, 2))
    r = compute_routing(pts, [], wind=np.zeros(2), airspeed=1.0)
    straight = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.testing.assert_allclose(r.dist, straight, atol=1e-9)


def test_wind_speeds_up_tailwind_and_slows_headwind():
    east = np.array([[1.0, 0.0]])
    wind = np.array([0.3, 0.0])
    assert ground_speed(east, wind, 1.0)[0] == pytest.approx(1.3)
    assert ground_speed(-east, wind, 1.0)[0] == pytest.approx(0.7)
    # Crosswind: needs to crab, so slower than still air.
    assert ground_speed(np.array([[0.0, 1.0]]), wind, 1.0)[0] == pytest.approx(np.sqrt(0.91))
    with pytest.raises(ValueError):
        ground_speed(east, np.array([1.0, 0.0]), 1.0)


def test_wind_makes_times_asymmetric_and_respects_triangle_inequality():
    pts = np.random.default_rng(1).uniform(0, 10, size=(8, 2))
    zones = [regular_polygon((5, 5), 1.0, k=10), rectangle((2, 7), 1.5, 0.8, 0.4)]
    pts = pts[~(points_inside(pts, zones[0], 0.05) | points_inside(pts, zones[1], 0.05))]
    r = compute_routing(pts, zones, wind=np.array([0.2, 0.1]), airspeed=1.0)
    t = r.time
    assert not np.allclose(t, t.T)
    # Shortest paths: no detour through a third node is ever faster.
    via = (t[:, :, None] + t[None, :, :]).min(axis=1)  # best i->k->j over k
    assert np.all(t <= via + 1e-9)


def test_energy_increases_with_payload():
    spec = DroneSpec()
    assert spec.power_w(0.0) == pytest.approx(200, rel=0.01)
    assert spec.power_w(2.5) > spec.power_w(1.0) > spec.power_w(0.0)
    assert spec.energy_wh(1.0, 60) == pytest.approx(spec.power_w(1.0))
