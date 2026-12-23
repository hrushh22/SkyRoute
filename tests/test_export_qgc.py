import json

import numpy as np

from skyroute.export_qgc import (
    CMD_DO_GRIPPER,
    CMD_LOITER_TIME,
    CMD_RETURN_TO_LAUNCH,
    CMD_TAKEOFF,
    CMD_WAYPOINT,
    export_plans,
    latlon_to_local,
    local_to_latlon,
)
from skyroute.generator import GeneratorConfig, generate
from skyroute.geometry import points_inside
from skyroute.solution import Solution


def _inst(origin=(32.7157, -117.1611)):
    inst = generate(GeneratorConfig(n_customers=12, n_zones=(3, 4)), seed=3)
    inst.origin = origin
    return inst


def _solution(inst):
    return Solution.from_sorties(inst, [[c] for c in range(1, inst.n + 1)])


def test_roundtrip_projection_under_one_metre():
    rng = np.random.default_rng(0)
    for origin in [(32.7, -117.2), (60.0, 10.0), (-33.9, 151.2)]:
        xy = rng.uniform(-20, 20, size=(500, 2))
        back = latlon_to_local(local_to_latlon(xy, origin), origin)
        assert np.abs(back - xy).max() * 1000 < 1.0


def test_plan_structure(tmp_path):
    inst = _inst()
    sol = _solution(inst)
    paths = export_plans(inst, sol, tmp_path)
    assert len(paths) == len(sol.sorties)
    for p in paths:
        plan = json.loads(p.read_text())
        assert plan["fileType"] == "Plan" and plan["version"] == 1
        assert plan["groundStation"] == "QGroundControl"
        m = plan["mission"]
        assert m["version"] == 2 and m["firmwareType"] == 12 and m["vehicleType"] == 2
        assert m["hoverSpeed"] == 5
        assert abs(m["cruiseSpeed"] - inst.drone.airspeed * 1000 / 60) < 1e-9
        assert len(m["plannedHomePosition"]) == 3
        assert plan["geoFence"]["version"] == 2
        assert len(plan["geoFence"]["polygons"]) == len(inst.zones)
        assert all(not g["inclusion"] for g in plan["geoFence"]["polygons"])
        assert plan["rallyPoints"] == {"points": [], "version": 2}
        for it in m["items"]:
            assert it["type"] == "SimpleItem" and len(it["params"]) == 7


def test_commands_and_jump_ids(tmp_path):
    inst = _inst()
    sol = Solution.from_sorties(inst, [[1, 2, 3], [4, 5], [6]])
    for p, sortie in zip(export_plans(inst, sol, tmp_path), sol.sorties, strict=True):
        items = json.loads(p.read_text())["mission"]["items"]
        assert [i["doJumpId"] for i in items] == list(range(1, len(items) + 1))
        cmds = [i["command"] for i in items]
        assert cmds[0] == CMD_TAKEOFF and cmds[-1] == CMD_RETURN_TO_LAUNCH
        assert set(cmds) <= {CMD_TAKEOFF, CMD_WAYPOINT, CMD_LOITER_TIME, CMD_DO_GRIPPER,
                             CMD_RETURN_TO_LAUNCH}
        grips = [i for i in items if i["command"] == CMD_DO_GRIPPER]
        assert len(grips) == len(sortie)
        assert all(g["params"][0] == 1 and g["params"][1] == 0 for g in grips)
        for idx, c in enumerate(cmds):  # each release is preceded by a loiter
            if c == CMD_DO_GRIPPER:
                assert cmds[idx - 1] == CMD_LOITER_TIME
                assert items[idx - 1]["params"][0] == inst.drone.service_min * 60


def test_waypoints_never_inside_zones(tmp_path):
    inst = _inst()
    sol = _solution(inst)
    for p in export_plans(inst, sol, tmp_path):
        items = json.loads(p.read_text())["mission"]["items"]
        ll = np.array([[i["params"][4], i["params"][5]] for i in items
                       if i["command"] in (CMD_TAKEOFF, CMD_WAYPOINT, CMD_LOITER_TIME)])
        xy = latlon_to_local(ll, inst.origin)
        for z in inst.zones:
            assert not points_inside(xy, z).any()


def test_default_origin_noted(tmp_path):
    inst = _inst(origin=None)
    paths = export_plans(inst, _solution(inst), tmp_path)
    assert "default origin" in json.loads(paths[0].read_text())["notes"]
