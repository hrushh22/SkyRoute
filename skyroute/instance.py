"""Problem instance and its routing matrices.

Node 0 is the depot; nodes 1..n are customers. Drones fly the fastest path between two nodes
that avoids every no-fly zone: a visibility graph over the nodes and the (slightly inflated)
zone corners, with directed edge times from the wind model, solved with Dijkstra.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .energy import DroneSpec, ground_speed
from .geometry import ensure_ccw, inflate, is_convex, points_inside, segments_blocked


@dataclass
class Routing:
    time: np.ndarray  # (n+1, n+1) fastest flight time in minutes, directed
    dist: np.ndarray  # (n+1, n+1) shortest obstacle-avoiding distance in km, no wind
    graph_nodes: np.ndarray  # (V, 2) depot, customers, then zone corners
    pred: np.ndarray  # (n+1, V) Dijkstra predecessors for `time`


@dataclass
class Instance:
    depot: np.ndarray  # (2,)
    customers: np.ndarray  # (n, 2)
    demand: np.ndarray  # (n,) kg
    tw: np.ndarray  # (n, 2) earliest, latest service start in minutes
    zones: list[np.ndarray] = field(default_factory=list)  # convex polygons, km
    wind: np.ndarray = field(default_factory=lambda: np.zeros(2))  # km/min
    n_drones: int = 2
    horizon: float = 240.0  # minutes; every drone is back by then
    drone: DroneSpec = field(default_factory=DroneSpec)
    name: str = ""
    # (lat, lon) of the local frame's (0, 0) for real-map instances; x is east, y is north, km.
    origin: tuple[float, float] | None = None

    def __post_init__(self):
        self.depot = np.asarray(self.depot, float).reshape(2)
        self.customers = np.asarray(self.customers, float).reshape(-1, 2)
        self.demand = np.asarray(self.demand, float).reshape(-1)
        self.tw = np.asarray(self.tw, float).reshape(-1, 2)
        self.wind = np.asarray(self.wind, float).reshape(2)
        self.zones = [ensure_ccw(z) for z in self.zones]
        n = len(self.customers)
        if len(self.demand) != n or len(self.tw) != n:
            raise ValueError("customers, demand and tw must have the same length")
        if np.any(self.demand <= 0) or np.any(self.demand > self.drone.max_payload):
            raise ValueError("each demand must be in (0, max_payload]")
        if np.any(self.tw[:, 0] > self.tw[:, 1]):
            raise ValueError("time window start after its end")
        if np.linalg.norm(self.wind) >= self.drone.airspeed:
            raise ValueError("wind speed must be below the airspeed")
        for z in self.zones:
            if not is_convex(z):
                raise ValueError("no-fly zones must be convex polygons")
            if np.any(points_inside(self.points, z)):
                raise ValueError("depot or a customer lies inside a no-fly zone")

    @property
    def n(self) -> int:
        return len(self.customers)

    @property
    def points(self) -> np.ndarray:
        return np.vstack([self.depot[None], self.customers])

    @cached_property
    def routing(self) -> Routing:
        return compute_routing(self.points, self.zones, self.wind, self.drone.airspeed)

    def path(self, i: int, j: int) -> np.ndarray:
        """Waypoints of the fastest flyable path from node i to node j (both ends included)."""
        r = self.routing
        nodes = [j]
        while nodes[-1] != i:
            p = r.pred[i, nodes[-1]]
            if p < 0:
                raise ValueError(f"no path from {i} to {j}")
            nodes.append(int(p))
        return r.graph_nodes[nodes[::-1]]

    # ----- serialization -----
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "depot": self.depot.tolist(),
            "customers": self.customers.tolist(),
            "demand": self.demand.tolist(),
            "tw": self.tw.tolist(),
            "zones": [z.tolist() for z in self.zones],
            "wind": self.wind.tolist(),
            "n_drones": self.n_drones,
            "horizon": self.horizon,
            "drone": self.drone.to_dict(),
            "origin": list(self.origin) if self.origin else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Instance:
        d = dict(d)
        d["drone"] = DroneSpec(**d.get("drone", {}))
        d["zones"] = [np.asarray(z, float) for z in d.get("zones", [])]
        if d.get("origin") is not None:
            d["origin"] = tuple(d["origin"])
        return cls(**d)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> Instance:
        return cls.from_dict(json.loads(Path(path).read_text()))


def compute_routing(
    points: np.ndarray, zones: list[np.ndarray], wind, airspeed: float, strict: bool = True
) -> Routing:
    """All-pairs fastest paths. With strict=False, unreachable pairs are left as inf."""
    m = len(points)
    corners = [inflate(z) for z in zones]
    extra = np.vstack(corners) if corners else np.zeros((0, 2))
    if len(extra):
        # A corner inside another zone can never be part of a flyable path.
        inside = np.zeros(len(extra), dtype=bool)
        for z in zones:
            inside |= points_inside(extra, z)
        extra = extra[~inside]
    nodes = np.vstack([points, extra])
    v = len(nodes)

    iu, ju = np.triu_indices(v, k=1)
    a, b = nodes[iu], nodes[ju]
    length = np.linalg.norm(b - a, axis=1)
    ok = (length > 1e-9) & ~segments_blocked(a, b, zones)
    iu, ju, length = iu[ok], ju[ok], length[ok]
    direction = (nodes[ju] - nodes[iu]) / length[:, None]
    t_fwd = length / ground_speed(direction, wind, airspeed)
    t_bwd = length / ground_speed(-direction, wind, airspeed)

    rows = np.concatenate([iu, ju])
    cols = np.concatenate([ju, iu])
    g_time = csr_matrix((np.concatenate([t_fwd, t_bwd]), (rows, cols)), shape=(v, v))
    g_len = csr_matrix((np.concatenate([length, length]), (rows, cols)), shape=(v, v))

    time_all, pred = dijkstra(g_time, directed=True, indices=np.arange(m), return_predecessors=True)
    dist_all = dijkstra(g_len, directed=True, indices=np.arange(m))
    time = time_all[:, :m]
    if strict and not np.all(np.isfinite(time)):
        raise ValueError("some nodes cannot reach each other around the no-fly zones")
    return Routing(time=time, dist=dist_all[:, :m], graph_nodes=nodes, pred=pred.astype(np.int32))
