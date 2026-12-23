"""Planar geometry for no-fly zones.

Zones are convex polygons with vertices in counter-clockwise order, in km. Circular zones
(airports, hospitals) are represented by a regular polygon that circumscribes the circle, so the
polygon always contains the real zone.
"""

from __future__ import annotations

import numpy as np

# Two points closer than this (km, 0.1 mm) are the same point.
EPS = 1e-7


def signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ensure_ccw(poly: np.ndarray) -> np.ndarray:
    poly = np.asarray(poly, dtype=float)
    return poly[::-1].copy() if signed_area(poly) < 0 else poly.copy()


def is_convex(poly: np.ndarray) -> bool:
    """True for a strictly convex polygon with CCW vertices and non-zero area."""
    if len(poly) < 3 or signed_area(poly) <= 0:
        return False
    e = np.roll(poly, -1, axis=0) - poly
    cross = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    return bool(np.all(cross > 0))


def regular_polygon(center, radius: float, k: int = 12, rotation: float = 0.0) -> np.ndarray:
    """CCW k-gon that circumscribes the circle of the given radius."""
    r = radius / np.cos(np.pi / k)
    ang = rotation + 2 * np.pi * np.arange(k) / k
    return np.asarray(center, float) + r * np.stack([np.cos(ang), np.sin(ang)], axis=1)


def rectangle(center, width: float, height: float, rotation: float = 0.0) -> np.ndarray:
    hw, hh = width / 2, height / 2
    corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    c, s = np.cos(rotation), np.sin(rotation)
    return np.asarray(center, float) + corners @ np.array([[c, s], [-s, c]])


def inflate(poly: np.ndarray, rel: float = 1e-4) -> np.ndarray:
    """Scale a convex polygon about its vertex centroid.

    Every edge of the result lies strictly outside the original polygon, so a path that
    follows the inflated outline never enters the zone.
    """
    c = poly.mean(axis=0)
    return c + (poly - c) * (1 + rel)


def points_inside(points: np.ndarray, poly: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Boolean mask: point lies in the interior of the polygon grown by `margin` km."""
    points = np.atleast_2d(points)
    e = np.roll(poly, -1, axis=0) - poly  # (K,2)
    length = np.linalg.norm(e, axis=1)
    normal = np.stack([e[:, 1], -e[:, 0]], axis=1) / length[:, None]  # outward for CCW
    dist = np.einsum("mkd,kd->mk", points[:, None, :] - poly[None, :, :], normal)
    return np.all(dist < margin - EPS, axis=1)


def segments_blocked(a: np.ndarray, b: np.ndarray, polys: list[np.ndarray]) -> np.ndarray:
    """For segments a[i] -> b[i], True when the segment passes through a zone interior.

    Cyrus-Beck clipping against each convex polygon: the segment is blocked when the clipped
    part inside the polygon is longer than EPS. Touching a vertex or sliding along an edge is
    allowed (zero interior length).
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    blocked = np.zeros(len(a), dtype=bool)
    d = b - a
    seg_len = np.linalg.norm(d, axis=1)
    for poly in polys:
        e = np.roll(poly, -1, axis=0) - poly
        normal = np.stack([e[:, 1], -e[:, 0]], axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        num = np.einsum("mkd,kd->mk", a[:, None, :] - poly[None, :, :], normal)  # (M,K)
        den = d @ normal.T  # (M,K)
        parallel = np.abs(den) < 1e-15
        outside = np.any(parallel & (num > -EPS), axis=1)  # parallel and on or outside an edge
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -num / den
        t_enter = np.max(np.where(~parallel & (den < 0), t, 0.0), axis=1)
        t_enter = np.maximum(t_enter, 0.0)
        t_leave = np.min(np.where(~parallel & (den > 0), t, 1.0), axis=1)
        t_leave = np.minimum(t_leave, 1.0)
        inside_len = (t_leave - t_enter) * seg_len
        blocked |= ~outside & (inside_len > EPS)
    return blocked
