"""Export sorties as QGroundControl mission plans (.plan, JSON).

One plan file per sortie: takeoff, the obstacle-avoiding waypoints of every leg, a hover and a
gripper release at each customer, then return to launch. Zones become exclusion polygons in the
plan's geofence. The local frame (km, x east, y north) maps to latitude and longitude with an
equirectangular projection about `inst.origin`, which is accurate to well under a metre over the
few kilometres a drone sortie covers.

Simplified model; plans are not flight-tested.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .instance import Instance
from .solution import Solution

EARTH_RADIUS_KM = 6371.0088
DEFAULT_ORIGIN = (32.7157, -117.1611)  # San Diego, used when an instance has no origin

CMD_WAYPOINT = 16
CMD_LOITER_TIME = 19
CMD_RETURN_TO_LAUNCH = 20
CMD_TAKEOFF = 22
CMD_DO_GRIPPER = 211
FRAME_RELATIVE_ALT = 3
FIRMWARE_PX4 = 12
VEHICLE_MULTIROTOR = 2


def local_to_latlon(xy, origin) -> np.ndarray:
    """Local km (x east, y north) -> (lat, lon) degrees, shape (..., 2)."""
    xy = np.asarray(xy, float)
    lat0, lon0 = origin
    lat = lat0 + np.degrees(xy[..., 1] / EARTH_RADIUS_KM)
    lon = lon0 + np.degrees(xy[..., 0] / (EARTH_RADIUS_KM * math.cos(math.radians(lat0))))
    return np.stack([lat, lon], axis=-1)


def latlon_to_local(latlon, origin) -> np.ndarray:
    """(lat, lon) degrees -> local km (x east, y north), shape (..., 2)."""
    latlon = np.asarray(latlon, float)
    lat0, lon0 = origin
    y = np.radians(latlon[..., 0] - lat0) * EARTH_RADIUS_KM
    x = np.radians(latlon[..., 1] - lon0) * EARTH_RADIUS_KM * math.cos(math.radians(lat0))
    return np.stack([x, y], axis=-1)


def _item(command: int, params: list, jump_id: int) -> dict:
    return {
        "AMSLAltAboveTerrain": None,
        "Altitude": params[6] if params[6] is not None else 0,
        "AltitudeMode": 1,
        "autoContinue": True,
        "command": command,
        "doJumpId": jump_id,
        "frame": FRAME_RELATIVE_ALT,
        "params": params,
        "type": "SimpleItem",
    }


def sortie_plan(
    inst: Instance,
    sortie: list[int],
    altitude_m: float = 60.0,
    cruise_speed_ms: float | None = None,
) -> dict:
    """QGroundControl plan dict for one sortie (customer ids 1..n)."""
    origin = inst.origin or DEFAULT_ORIGIN
    if cruise_speed_ms is None:
        cruise_speed_ms = inst.drone.airspeed * 1000.0 / 60.0
    hold_s = inst.drone.service_min * 60.0
    alt = float(altitude_m)

    def ll(p) -> tuple[float, float]:
        lat, lon = local_to_latlon(p, origin)
        return float(lat), float(lon)

    items: list[dict] = []

    def add(command: int, params: list) -> None:
        items.append(_item(command, params, len(items) + 1))

    home = ll(inst.depot)
    add(CMD_TAKEOFF, [0, 0, 0, None, home[0], home[1], alt])
    stops = [0, *sortie, 0]
    for a, b in zip(stops[:-1], stops[1:], strict=True):
        path = inst.path(a, b)
        for p in path[1:]:  # first point is where the previous leg ended
            lat, lon = ll(p)
            add(CMD_WAYPOINT, [0, 0, 0, None, lat, lon, alt])
        if b != 0:
            lat, lon = ll(inst.customers[b - 1])
            add(CMD_LOITER_TIME, [hold_s, 0, 0, 1, lat, lon, alt])
            add(CMD_DO_GRIPPER, [1, 0, 0, 0, 0, 0, 0])  # gripper 1, 0 = release
    add(CMD_RETURN_TO_LAUNCH, [0, 0, 0, 0, 0, 0, 0])

    notes = "Simplified energy and wind model; not flight-tested."
    if inst.origin is None:
        notes += (
            f" Instance has no geographic origin: local frame placed at the default origin "
            f"{DEFAULT_ORIGIN[0]}, {DEFAULT_ORIGIN[1]}."
        )
    polygons = [
        {"inclusion": False, "polygon": [list(ll(v)) for v in z], "version": 1}
        for z in inst.zones
    ]
    return {
        "fileType": "Plan",
        "geoFence": {"circles": [], "polygons": polygons, "version": 2},
        "groundStation": "QGroundControl",
        "mission": {
            "cruiseSpeed": float(cruise_speed_ms),
            "firmwareType": FIRMWARE_PX4,
            "hoverSpeed": 5,
            "items": items,
            "plannedHomePosition": [home[0], home[1], 0],
            "vehicleType": VEHICLE_MULTIROTOR,
            "version": 2,
        },
        "rallyPoints": {"points": [], "version": 2},
        "version": 1,
        "notes": notes,
    }


def export_plans(
    inst: Instance,
    solution: Solution,
    out_dir: str | Path,
    altitude_m: float = 60.0,
    cruise_speed_ms: float | None = None,
) -> list[Path]:
    """Write one .plan file per sortie of the solution; returns the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for k, drone in enumerate(solution.routes):
        for s, sortie in enumerate(drone):
            plan = sortie_plan(inst, sortie, altitude_m, cruise_speed_ms)
            p = out / f"drone{k + 1}_sortie{s + 1}.plan"
            p.write_text(json.dumps(plan, indent=2))
            paths.append(p)
    return paths
