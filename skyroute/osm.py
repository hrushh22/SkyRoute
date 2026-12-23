"""Real-city instances from OpenStreetMap (Overpass API).

No-fly zones are a simplified stand-in for real airspace rules, not FAA/EASA data: every
OpenStreetMap feature (airport, hospital, stadium, ...) becomes ONE convex polygon in the local
frame (km, x east, y north, origin at a given lat/lon). See data/cities/README.md.

Data (c) OpenStreetMap contributors, ODbL. Raw Overpass responses are cached outside the repo.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .generator import GeneratorConfig, _direct_ok
from .geometry import ensure_ccw, is_convex, points_inside, regular_polygon, signed_area
from .instance import Instance

EARTH_R_KM = 6371.0088
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "skyroute-research/0.1"
CACHE_DIR = Path(
    os.environ.get("SKYROUTE_OSM_CACHE", "/Volumes/Expansion/devenv-drone/tmp/osm_cache")
)
SLEEP_S = 2.0

AIRPORT_MIN_R = 1.5  # km
SMALL_SITE_R = 0.3  # km, hospitals and heliports
SITE_BUFFER = 0.1  # km, stadiums, prisons, military land

# bbox = (south, west, north, east) in degrees
BBox = tuple[float, float, float, float]

# Typical annual mean wind speed (m/s) and prevailing "blowing toward" direction (degrees
# counter-clockwise from east). Rounded values from NOAA NCEI climate normals for the main
# airport station of each city; indicative only. Speed is capped at 0.3 of the airspeed.
CITY_WIND = {
    "san_diego": (3.5, -10.0),
    "san_francisco": (4.7, 0.0),
    "new_york": (4.7, -20.0),
    "chicago": (4.9, 30.0),
    "seattle": (3.9, 80.0),
}


# ----- projection -----
def latlon_to_local(lat, lon, origin) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular projection to km (x east, y north) around origin=(lat0, lon0)."""
    lat0, lon0 = origin
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    x = np.radians(lon - lon0) * math.cos(math.radians(lat0)) * EARTH_R_KM
    y = np.radians(lat - lat0) * EARTH_R_KM
    return x, y


def local_to_latlon(x, y, origin) -> tuple[np.ndarray, np.ndarray]:
    lat0, lon0 = origin
    x, y = np.asarray(x, float), np.asarray(y, float)
    lat = lat0 + np.degrees(y / EARTH_R_KM)
    lon = lon0 + np.degrees(x / (EARTH_R_KM * math.cos(math.radians(lat0))))
    return lat, lon


def bbox_around(center_latlon, size_km: float, pad_km: float = 0.0) -> BBox:
    half = size_km / 2 + pad_km
    s, w = local_to_latlon(-half, -half, center_latlon)
    n, e = local_to_latlon(half, half, center_latlon)
    return (float(s), float(w), float(n), float(e))


# ----- Overpass access -----
def _overpass(query: str, retries: int = 4) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / (hashlib.sha1(query.encode()).hexdigest()[:20] + ".json")
    if path.exists():
        return json.loads(path.read_text())
    body = urllib.parse.urlencode({"data": query}).encode()
    for attempt in range(retries):
        time.sleep(SLEEP_S * (attempt + 1))
        req = urllib.request.Request(OVERPASS_URL, data=body, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=200) as r:
                data = json.loads(r.read())
            path.write_text(json.dumps(data))
            return data
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == retries - 1:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("unreachable")


def _bb(b: BBox) -> str:
    return ",".join(f"{v:.6f}" for v in b)


def _element_points(el: dict) -> list[tuple[float, float]]:
    """All (lat, lon) vertices of an Overpass element returned with `out geom`."""
    if el["type"] == "node":
        return [(el["lat"], el["lon"])]
    if el["type"] == "way":
        return [(p["lat"], p["lon"]) for p in el.get("geometry", []) if p]
    pts: list[tuple[float, float]] = []
    for m in el.get("members", []):
        pts += [(p["lat"], p["lon"]) for p in m.get("geometry", []) or [] if p]
    return pts


# ----- convex zone construction -----
def convex_hull(points: np.ndarray) -> np.ndarray | None:
    pts = np.unique(np.round(np.asarray(points, float), 7), axis=0)
    if len(pts) < 3:
        return None
    try:
        h = ConvexHull(pts)
    except Exception:  # degenerate (collinear) input
        return None
    poly = pts[h.vertices]  # CCW in 2-D
    return ensure_ccw(poly) if is_convex(ensure_ccw(poly)) else None


def _centre_radius(hull: np.ndarray) -> tuple[np.ndarray, float]:
    c = hull.mean(axis=0)
    return c, float(np.max(np.linalg.norm(hull - c, axis=1)))


def circle_zone(hull: np.ndarray, min_radius: float, k: int = 16) -> np.ndarray:
    """Circumscribed k-gon of radius max(hull radius, min_radius) around the hull centre."""
    c, r = _centre_radius(hull)
    return regular_polygon(c, max(r, min_radius), k=k)


def buffered_hull(points: np.ndarray, buffer_km: float) -> np.ndarray | None:
    """Convex hull of the points grown by buffer_km (Minkowski sum with a circumscribed 12-gon)."""
    hull = convex_hull(points)
    if hull is None:
        return None
    ring = regular_polygon(np.zeros(2), buffer_km, k=12) if buffer_km > 0 else np.zeros((1, 2))
    return convex_hull((hull[:, None, :] + ring[None, :, :]).reshape(-1, 2))


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Interiors of two convex polygons intersect (separating-axis test)."""
    for p, q in ((a, b), (b, a)):
        e = np.roll(p, -1, axis=0) - p
        nrm = np.stack([e[:, 1], -e[:, 0]], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        # q entirely on the outer side of some edge of p -> separated
        dist = np.einsum("ikd,kd->ik", q[:, None, :] - p[None, :, :], nrm)
        if np.any(np.all(dist >= -1e-9, axis=0)):
            return False
    return True


def merge_zones(zones: list[np.ndarray], max_growth: float = 2.5) -> list[np.ndarray]:
    """Replace overlapping zones by the convex hull of their union (so zones stay convex).

    A merge is skipped when the hull would be more than max_growth times the two areas
    together, so chains of small sites do not swallow whole neighbourhoods; zones that still
    overlap afterwards are fine (the router treats them as separate obstacles).
    """
    zones = list(zones)
    changed = True
    while changed:
        changed = False
        for i in range(len(zones)):
            for j in range(i + 1, len(zones)):
                if not _overlap(zones[i], zones[j]):
                    continue
                hull = convex_hull(np.vstack([zones[i], zones[j]]))
                if hull is None:
                    continue
                if signed_area(hull) > max_growth * (signed_area(zones[i]) + signed_area(zones[j])):
                    continue
                zones = [z for k, z in enumerate(zones) if k not in (i, j)] + [hull]
                changed = True
                break
            if changed:
                break
    return zones


def _round_zone(z: np.ndarray) -> np.ndarray:
    r = np.round(z, 5)
    return r if is_convex(r) else z


def zones_from_features(features: list[tuple[str, np.ndarray]], depot=None,
                        depot_clearance: float = 0.1) -> list[np.ndarray]:
    """features: (kind, local points (m,2)) with kind in airport|small|buffered."""
    zones = []
    for kind, pts in features:
        if kind == "buffered":
            z = buffered_hull(pts, SITE_BUFFER)
        else:
            hull = convex_hull(pts) if len(pts) >= 3 else None
            if kind == "airport":
                r_min = AIRPORT_MIN_R
            else:
                r_min = SMALL_SITE_R
            if hull is None:  # single node or degenerate feature: circle at its mean point
                c = np.asarray(pts, float).mean(axis=0)
                z = regular_polygon(c, r_min, k=16)
            else:
                z = circle_zone(hull, r_min)
        if z is not None:
            zones.append(z)
    zones = [_round_zone(z) for z in merge_zones(zones)]
    if depot is not None:
        zones = [z for z in zones if not points_inside(np.asarray(depot), z, depot_clearance)[0]]
    return zones


def _classify(tags: dict) -> str | None:
    aeroway = tags.get("aeroway")
    if aeroway == "aerodrome":
        return "airport"
    if aeroway == "heliport" or tags.get("amenity") == "hospital":
        return "small"
    if tags.get("amenity") == "prison" or tags.get("landuse") == "military":
        return "buffered"
    if tags.get("leisure") == "stadium":
        return "buffered"
    return None


def fetch_no_fly(bbox: BBox, origin=None, depot=None) -> list[np.ndarray]:
    """Convex no-fly zones (local km) from OSM features intersecting bbox.

    origin defaults to the bbox centre. Zones covering `depot` (local km) are dropped.
    """
    s, w, n, e = bbox
    origin = origin or ((s + n) / 2, (w + e) / 2)
    q = (f"[out:json][timeout:120][bbox:{_bb(bbox)}];("
         'nwr["aeroway"~"^(aerodrome|heliport)$"];nwr["amenity"~"^(hospital|prison)$"];'
         'nwr["landuse"="military"];nwr["leisure"="stadium"];);out geom;')
    feats = []
    for el in _overpass(q).get("elements", []):
        kind = _classify(el.get("tags", {}))
        pts = _element_points(el)
        if kind is None or not pts:
            continue
        lat, lon = np.array(pts).T
        x, y = latlon_to_local(lat, lon, origin)
        feats.append((kind, np.stack([x, y], axis=1)))
    return zones_from_features(feats, depot=depot)


# ----- customers -----
def _building_pool(bbox: BBox, origin, grid: int = 4, per_cell: int = 600) -> np.ndarray:
    """Building centroids (local km). The bbox is split into grid x grid cells and each cell
    returns at most per_cell buildings, which keeps every download small and spreads the pool
    over the whole area."""
    s, w, n, e = bbox
    out = []
    for i in range(grid):
        for j in range(grid):
            b = (s + (n - s) * i / grid, w + (e - w) * j / grid,
                 s + (n - s) * (i + 1) / grid, w + (e - w) * (j + 1) / grid)
            q = (f"[out:json][timeout:90][bbox:{_bb(b)}];"
                 f'way["building"~"^(house|residential|apartments|yes)$"];out center {per_cell};')
            for el in _overpass(q).get("elements", []):
                c = el.get("center")
                if c:
                    out.append((c["lat"], c["lon"]))
    if not out:
        raise RuntimeError("no buildings returned")
    lat, lon = np.array(out).T
    x, y = latlon_to_local(lat, lon, origin)
    return np.unique(np.stack([x, y], axis=1), axis=0)


def _sample_pool(pool: np.ndarray, k: int, rng, zones, half: float, taken=None) -> np.ndarray:
    ok = np.all(np.abs(pool) <= half, axis=1)
    for z in zones:
        ok &= ~points_inside(pool, z, margin=0.05)
    cand = pool[ok]
    if taken is not None and len(taken):
        cand = cand[~(cand[:, None, :] == taken[None, :, :]).all(-1).any(1)]
    if len(cand) < k:
        raise RuntimeError(f"only {len(cand)} usable building points for {k} customers")
    return cand[rng.choice(len(cand), size=k, replace=False)]


def fetch_drop_points(bbox: BBox, k: int, seed: int, zones=(), origin=None,
                      pool: np.ndarray | None = None) -> np.ndarray:
    """k seeded customer locations (local km) from building centroids, outside `zones`."""
    s, w, n, e = bbox
    origin = origin or ((s + n) / 2, (w + e) / 2)
    pool = _building_pool(bbox, origin) if pool is None else pool
    x_hi, _ = latlon_to_local(s, e, origin)
    _, y_hi = latlon_to_local(n, w, origin)
    half = max(abs(float(x_hi)), abs(float(y_hi)))
    return _sample_pool(pool, k, np.random.default_rng(seed), list(zones), half)


# ----- instance -----
def city_instance(name: str, center_latlon, size_km: float = 10.0, n_customers: int = 50,
                  seed: int = 0, n_drones: int | None = None, wind=None, depot_latlon=None,
                  zones: list[np.ndarray] | None = None, pool: np.ndarray | None = None,
                  info: dict | None = None) -> Instance:
    """Real-map instance; local origin is center_latlon, depot at the centre (or depot_latlon).

    `zones` / `pool` can be injected (offline use); otherwise they come from Overpass.
    wind is a (vx, vy) km/min vector; the default is the city's CITY_WIND entry (key `name`
    with its trailing _<n> removed) or calm air.
    """
    cfg = GeneratorConfig(n_customers=n_customers, area_km=size_km, n_drones=n_drones)
    rng = np.random.default_rng(seed)
    origin = (float(center_latlon[0]), float(center_latlon[1]))
    dep = np.zeros(2)
    if depot_latlon is not None:
        dx, dy = latlon_to_local(depot_latlon[0], depot_latlon[1], origin)
        dep = np.array([float(dx), float(dy)])
    half = size_km / 2

    if zones is None:
        zones = fetch_no_fly(bbox_around(origin, size_km, pad_km=2.0), origin, dep)
    n_before = len(zones)
    zones = [z for z in zones if not points_inside(dep, z, 0.1)[0]]
    if pool is None:
        pool = _building_pool(bbox_around(origin, size_km), origin)

    if wind is None:
        speed, deg = CITY_WIND.get(name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1].isdigit()
                                   else name, (0.0, 0.0))
        speed = min(speed * 0.06, cfg.max_wind_frac * cfg.drone.airspeed)  # m/s -> km/min
        wind = speed * np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])

    n = n_customers
    n_drones = cfg.n_drones or max(2, int(np.ceil(n / 10)))
    customers = _sample_pool(pool, n, rng, zones, half)
    demand = np.round(rng.uniform(*cfg.demand, size=n), 1).clip(0.1, cfg.drone.max_payload)
    for _ in range(50):
        inst = Instance(dep, customers, demand, np.zeros((n, 2)), zones, wind, n_drones,
                        cfg.horizon, cfg.drone, name=name, origin=origin)
        t = inst.routing.time
        width = rng.uniform(*cfg.tw_width, size=n)
        latest_end = cfg.horizon - cfg.drone.service_min - t[1:, 0]
        end = rng.uniform(t[0, 1:], latest_end)
        start = np.maximum(end - width, 0.0)
        inst.tw = np.stack([start, end], axis=1)
        ok = _direct_ok(inst)
        if ok.all():
            if info is not None:
                info["zones_dropped_at_depot"] = n_before - len(zones)
            return inst
        customers = customers.copy()
        keep = customers[ok]
        customers[~ok] = _sample_pool(pool, int((~ok).sum()), rng, zones, half, taken=keep)
    raise RuntimeError(f"could not build a feasible instance for {name}")
