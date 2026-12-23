"""Offline tests for the OSM helpers and the committed city instances."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from skyroute.generator import _direct_ok
from skyroute.geometry import is_convex, points_inside
from skyroute.instance import Instance
from skyroute.osm import (
    buffered_hull,
    circle_zone,
    convex_hull,
    latlon_to_local,
    local_to_latlon,
    merge_zones,
    zones_from_features,
)

CITY_FILES = sorted((Path(__file__).resolve().parents[1] / "data" / "cities").glob("*.json"))


def test_projection_round_trip_under_one_metre():
    origin = (41.88, -87.63)
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-10, 10, size=(2, 500))  # within 20 km
    lat, lon = local_to_latlon(x, y, origin)
    x2, y2 = latlon_to_local(lat, lon, origin)
    assert np.max(np.hypot(x - x2, y - y2)) < 1e-3  # km


def test_projection_scale():
    x, y = latlon_to_local(0.0 + 1.0, 0.0, (0.0, 0.0))
    assert y == pytest.approx(111.19, abs=0.1) and x == pytest.approx(0.0)


def test_convex_zones_from_fake_polygon():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(40, 2))  # a blob, certainly not convex as a point list
    hull = convex_hull(pts)
    assert is_convex(hull) and np.all(points_inside(pts.mean(axis=0), hull))
    circ = circle_zone(hull, 5.0)
    assert is_convex(circ) and len(circ) == 16
    assert np.min(np.linalg.norm(circ - hull.mean(axis=0), axis=1)) >= 5.0 - 1e-9
    buf = buffered_hull(pts, 0.1)
    assert is_convex(buf)
    assert np.all(points_inside(hull, buf, margin=0.0))  # hull lies inside the buffered hull


def test_merge_overlapping_zones_stays_convex():
    a = convex_hull(np.array([[0, 0], [2, 0], [2, 2], [0, 2.0]]))
    b = convex_hull(np.array([[1, 1], [3, 1], [3, 3], [1, 3.0]]))
    far = convex_hull(np.array([[10, 10], [11, 10], [11, 11], [10, 11.0]]))
    out = merge_zones([a, b, far])
    assert len(out) == 2 and all(is_convex(z) for z in out)


def test_zones_from_features_drops_zone_over_depot():
    sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1.0]])
    tri = np.array([[5, 5], [6, 5], [5.5, 6.0]])
    feats = [("airport", sq), ("small", sq + 20), ("buffered", tri)]
    zones = zones_from_features(feats, depot=np.zeros(2))
    assert len(zones) == 2 and all(is_convex(z) for z in zones)


def test_city_files_present():
    assert len(CITY_FILES) >= 6, "run scripts/build_cities.py"


@pytest.mark.parametrize("path", CITY_FILES, ids=lambda p: p.stem)
def test_committed_city_instance(path):
    assert path.stat().st_size < 200_000
    inst = Instance.from_dict(json.loads(path.read_text()))
    assert inst.origin is not None and inst.n > 0
    for z in inst.zones:
        assert is_convex(z)
        assert not np.any(points_inside(inst.points, z))
    assert np.all(_direct_ok(inst))
