"""Spherical convex hull of sample points, dilated, as a CCW ring (increment-2 spec §4). Pure numpy."""

from __future__ import annotations

import math
import numpy as np


class HullError(ValueError):
    """Samples cannot be handled on one tangent plane (they span a hemisphere or more)."""


def unit_vectors(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(np.asarray(lat_deg, dtype=np.float64)), np.radians(np.asarray(lon_deg, dtype=np.float64))
    c = np.cos(lat)
    return np.stack((c * np.cos(lon), c * np.sin(lon), np.sin(lat)), axis=-1)


def to_latlon(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Degrees; longitude in [-180, 180]."""
    xyz = np.asarray(xyz, dtype=np.float64)
    lat = np.degrees(np.arcsin(np.clip(xyz[..., 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
    return lat, lon


def _normalise(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _tangent_basis(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(e1, e2) with (e1, e2, c) right-handed, so planar CCW is CCW seen from outside the sphere.

    Accepts one unit vector of shape (3,) or a batch of shape (n, 3); the result has the same leading shape.
    """
    c = np.asarray(c, dtype=np.float64)
    batch = c.reshape(-1, 3)
    helper = np.zeros_like(batch)
    helper[np.arange(batch.shape[0]), np.argmin(np.abs(batch), axis=1)] = 1.0
    e1 = _normalise(np.cross(helper, batch))
    e2 = np.cross(batch, e1)
    return e1.reshape(c.shape), e2.reshape(c.shape)


def project(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gnomonic projection about the normalised centroid; refuses points not strictly in its hemisphere."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    c = xyz.mean(axis=0)
    if np.linalg.norm(c) < 1e-12:
        raise HullError("samples have no defined centroid direction")
    c = c / np.linalg.norm(c)
    d = xyz @ c
    if np.any(d <= 1e-12):
        raise HullError("samples span a hemisphere or more")
    e1, e2 = _tangent_basis(c)
    xy = np.stack((xyz @ e1, xyz @ e2), axis=1) / d[:, None]
    return c, e1, e2, xy


def unproject(c: np.ndarray, e1: np.ndarray, e2: np.ndarray, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return _normalise(c[None, :] + xy[:, :1] * e1[None, :] + xy[:, 1:] * e2[None, :])


def _hull_candidates(pts: np.ndarray, directions: int = 32) -> np.ndarray:
    """Akl-Toussaint pre-filter: drop points strictly inside the polygon of extremes in `directions` directions.

    Every hull vertex is extreme in some direction, so no hull vertex is dropped; the convex hull of the result
    equals the convex hull of the input. Vectorised numpy; cuts a chunk of ~700k valid pixels to a few thousand
    candidates before the sequential monotone chain.
    """
    if pts.shape[0] <= 4 * directions:
        return pts
    theta = np.arange(directions) * (2 * math.pi / directions)
    proj = pts @ np.stack((np.cos(theta), np.sin(theta)))  # (n, directions)
    extremes = pts[np.unique(np.argmax(proj, axis=0))]
    # The polygon of extremes, in angular order about its centroid, is convex: a point is inside when it is on
    # the left of every CCW edge.
    centre = extremes.mean(axis=0)
    order = np.argsort(np.arctan2(extremes[:, 1] - centre[1], extremes[:, 0] - centre[0]))
    poly = extremes[order]
    a, b = poly, np.roll(poly, -1, axis=0)
    edge = b - a
    rel = pts[:, None, :] - a[None, :, :]
    inside = (edge[None, :, 0] * rel[:, :, 1] - edge[None, :, 1] * rel[:, :, 0] > 0).all(axis=1)
    return pts[~inside]


def convex_hull_2d(xy: np.ndarray, rel_eps: float = 1e-9) -> np.ndarray:
    """Andrew's monotone chain on exact turns, CCW; a post-pass then drops vertices whose height above the
    chord of their neighbours is at most `rel_eps` times the point-set extent."""
    pts = np.unique(_hull_candidates(np.asarray(xy, dtype=np.float64).reshape(-1, 2)), axis=0)
    if pts.shape[0] == 1:
        return pts
    scale = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 1e-300)
    eps = rel_eps * scale

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def chain(seq):
        out: list[np.ndarray] = []
        for p in seq:
            while len(out) >= 2 and cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = chain(pts), chain(pts[::-1])
    ring = np.array(lower[:-1] + upper[:-1])
    
    if ring.shape[0] >= 3:
        changed = True
        while changed and ring.shape[0] >= 3:
            changed = False
            i = 0
            while i < ring.shape[0]:
                prev_i = (i - 1) % ring.shape[0]
                next_i = (i + 1) % ring.shape[0]
                chord = float(np.linalg.norm(ring[next_i] - ring[prev_i]))
                if cross(ring[prev_i], ring[i], ring[next_i]) <= eps * chord:
                    ring = np.delete(ring, i, axis=0)
                    changed = True
                    if ring.shape[0] < 3:
                        break
                else:
                    i += 1
    
    if ring.shape[0] <= 2:
        # Lexicographic order is not order along the line (a vertical line sorts by x jitter): take the
        # extremes along the line's direction instead.
        far = pts[np.argmax(np.linalg.norm(pts - pts[0], axis=1))]
        t = (pts - far) @ (far - pts[0])
        a, b = pts[np.argmin(t)], pts[np.argmax(t)]
        return np.array([a, b]) if np.linalg.norm(b - a) > rel_eps * scale else pts[:1]
    return ring


def disc_polygon(v: np.ndarray, radius: float, k: int = 8) -> np.ndarray:
    """Regular CCW k-gon about unit vector `v` with angular circumradius `radius` (0 < radius < pi/2).

    `v` of shape (3,) gives a (k, 3) ring; a batch of shape (n, 3) gives the n rings concatenated, (n * k, 3),
    in input order.
    """
    if not 0.0 < radius < math.pi / 2:
        raise HullError(f"disc polygon radius {radius} out of (0, pi/2)")
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    e1, e2 = _tangent_basis(v)
    theta = np.arange(k) * (2 * math.pi / k)
    rim = np.cos(theta)[None, :, None] * e1[:, None, :] + np.sin(theta)[None, :, None] * e2[:, None, :]
    return (math.cos(radius) * v[:, None, :] + math.sin(radius) * rim).reshape(-1, 3)


def _dedupe_ring(ring: np.ndarray, min_sep: float = 1e-9) -> np.ndarray:
    """Drop vertices closer than `min_sep` radians to the previous kept vertex, then the last if it meets the first.

    Sequential by definition (each test is against the last *kept* vertex), but the ring here has at most a few
    hundred vertices, so the loop is cheap. Angles come from one batched dot product rather than per-pair arccos.
    """
    keep = [0]
    for i in range(1, ring.shape[0]):
        if np.arccos(min(1.0, max(-1.0, float(ring[i] @ ring[keep[-1]])))) >= min_sep:
            keep.append(i)
    if len(keep) > 1 and np.arccos(min(1.0, max(-1.0, float(ring[keep[-1]] @ ring[keep[0]])))) < min_sep:
        keep.pop()
    return ring[keep]


def dilated_hull_ring(xyz: np.ndarray, delta: float, k: int = 8) -> np.ndarray:
    """Convex CCW ring of unit vectors containing every sample >= `delta` - O(1e-9 * extent) radians inside.

    The ring is the hull of a k-gon circumscribing the delta-disc about each planar-hull vertex, so it
    contains the hull dilated by delta for any input (one point, a line, or a polygon). The bound is not
    exactly `delta`: `convex_hull_2d`'s `rel_eps` vertex-drop and `_dedupe_ring`'s collapse each trade a
    bounded amount of containment for numerical robustness, and these losses accumulate across the two
    hull passes (ring construction, then re-hulling the dilated vertices).
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    c, e1, e2, xy = project(xyz)
    radius = delta / math.cos(math.pi / k)
    grown = disc_polygon(unproject(c, e1, e2, convex_hull_2d(xy)), radius, k)
    c2, f1, f2, xy2 = project(grown)
    ring = _dedupe_ring(unproject(c2, f1, f2, convex_hull_2d(xy2)))
    if ring.shape[0] < 3:
        raise HullError("dilated ring degenerated to fewer than three vertices")
    return ring
