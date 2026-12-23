"""Seeded random instances.

Instances are regenerated from (config, seed) instead of being stored. Every generated instance
guarantees that each customer can be served on its own by a direct sortie from the depot at
time 0 (payload, battery, time window and horizon), so infeasibility only comes from routing
and fleet decisions, never from an impossible customer.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .energy import DroneSpec
from .geometry import points_inside, rectangle, regular_polygon
from .instance import Instance, compute_routing


@dataclass(frozen=True)
class GeneratorConfig:
    n_customers: int = 50
    area_km: float = 10.0  # square side; depot at the centre
    n_zones: tuple[int, int] = (2, 5)  # inclusive range
    zone_radius: tuple[float, float] = (0.3, 1.2)  # km
    depot_clearance: float = 0.5  # km between the depot and any zone
    layout: str = "uniform"  # "uniform" or "clustered"
    n_clusters: tuple[int, int] = (3, 6)
    max_wind_frac: float = 0.3  # wind speed up to this fraction of the airspeed
    demand: tuple[float, float] = (0.2, 2.5)  # kg
    tw_width: tuple[float, float] = (30.0, 120.0)  # minutes
    horizon: float = 240.0
    n_drones: int | None = None  # default: default_fleet(n) = max(3, ceil(n / 10))
    drone: DroneSpec = field(default_factory=DroneSpec)

    def with_(self, **kw) -> GeneratorConfig:
        return replace(self, **kw)


def default_fleet(n: int) -> int:
    """Fleet size used when none is given. With 2 drones about 1 in 10 instances of 20
    customers had no feasible plan for any solver; 3 drones removed those cases."""
    return max(3, int(np.ceil(n / 10)))


def _zones(rng: np.random.Generator, cfg: GeneratorConfig, depot: np.ndarray) -> list[np.ndarray]:
    zones: list[np.ndarray] = []
    target = int(rng.integers(cfg.n_zones[0], cfg.n_zones[1] + 1))
    tries = 0
    while len(zones) < target and tries < 200:
        tries += 1
        r = float(rng.uniform(*cfg.zone_radius))
        c = rng.uniform(r, cfg.area_km - r, size=2)
        if rng.random() < 0.6:  # airport / hospital style circle
            z = regular_polygon(c, r, k=int(rng.integers(8, 17)), rotation=rng.uniform(0, np.pi))
        else:  # rectangular restricted block
            w, h = rng.uniform(0.6, 1.6, size=2) * r
            z = rectangle(c, 2 * w, 2 * h, rotation=rng.uniform(0, np.pi))
        if points_inside(depot, z, margin=cfg.depot_clearance)[0]:
            continue
        zones.append(z)
    return zones


def _sample_points(rng, cfg, zones, k, centres) -> np.ndarray:
    out = np.zeros((0, 2))
    while len(out) < k:
        m = 4 * (k - len(out)) + 8
        if centres is None:
            p = rng.uniform(0, cfg.area_km, size=(m, 2))
        else:
            idx = rng.integers(len(centres), size=m)
            p = centres[idx] + rng.normal(scale=0.06 * cfg.area_km, size=(m, 2))
            p = p[np.all((p >= 0) & (p <= cfg.area_km), axis=1)]
        ok = np.ones(len(p), dtype=bool)
        for z in zones:
            ok &= ~points_inside(p, z, margin=0.05)
        out = np.vstack([out, p[ok]])
    return out[:k]


def _direct_ok(inst: Instance) -> np.ndarray:
    """Mask of customers servable by a direct sortie that departs the depot at time 0."""
    spec = inst.drone
    t = inst.routing.time
    out_t, back_t = t[0, 1:], t[1:, 0]
    early, late = inst.tw[:, 0], inst.tw[:, 1]
    arrive = np.maximum(out_t, early)
    energy = spec.energy_wh(inst.demand, out_t + spec.service_min) + spec.energy_wh(0.0, back_t)
    land = arrive + spec.service_min + back_t
    return (arrive <= late) & (energy <= spec.usable_wh) & (land <= inst.horizon)


def generate(cfg: GeneratorConfig, seed: int) -> Instance:
    rng = np.random.default_rng(seed)
    depot = np.full(2, cfg.area_km / 2)
    zones = _zones(rng, cfg, depot)
    centres = None
    if cfg.layout == "clustered":
        centres = _sample_points(rng, cfg, zones, int(rng.integers(*cfg.n_clusters)), None)
    elif cfg.layout != "uniform":
        raise ValueError(f"unknown layout {cfg.layout!r}")

    speed = rng.uniform(0, cfg.max_wind_frac) * cfg.drone.airspeed
    ang = rng.uniform(0, 2 * np.pi)
    wind = speed * np.array([np.cos(ang), np.sin(ang)])
    n = cfg.n_customers
    n_drones = cfg.n_drones or default_fleet(n)

    customers = _sample_points(rng, cfg, zones, n, centres)
    demand = np.round(rng.uniform(*cfg.demand, size=n), 1).clip(0.1, cfg.drone.max_payload)
    for _ in range(50):
        inst = Instance(depot, customers, demand, np.zeros((n, 2)), zones, wind,
                        n_drones, cfg.horizon, cfg.drone, name=f"seed{seed}")
        routing = compute_routing(inst.points, zones, wind, cfg.drone.airspeed, strict=False)
        reach = np.isfinite(routing.time[0, 1:]) & np.isfinite(routing.time[1:, 0])
        if not reach.all():
            # Customers walled in by overlapping zones: draw new locations.
            customers = customers.copy()
            customers[~reach] = _sample_points(rng, cfg, zones, int((~reach).sum()), centres)
            continue
        inst.__dict__["routing"] = routing  # cache it (cached_property slot)
        t = routing.time
        width = rng.uniform(*cfg.tw_width, size=n)
        # The window must contain a time a direct sortie can meet: its end is at least the
        # direct arrival time and leaves enough time to fly home before the horizon.
        latest_end = cfg.horizon - cfg.drone.service_min - t[1:, 0]
        end = rng.uniform(t[0, 1:], latest_end)
        start = np.maximum(end - width, 0.0)
        inst.tw = np.stack([start, end], axis=1)
        ok = _direct_ok(inst)
        if ok.all():
            return inst
        # Replace customers that cannot be served alone, then rebuild the matrices.
        bad = ~ok
        customers = customers.copy()
        customers[bad] = _sample_points(rng, cfg, zones, int(bad.sum()), centres)
    raise RuntimeError(f"could not build a feasible instance for seed {seed}")
