"""Spherical convex hull of sample points, dilated, as a CCW ring (increment-2 spec §4). Pure numpy."""

from __future__ import annotations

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
    """(e1, e2) with (e1, e2, c) right-handed, so planar CCW is CCW seen from outside the sphere."""
    helper = np.zeros(3)
    helper[np.argmin(np.abs(c))] = 1.0
    e1 = _normalise(np.cross(helper, c))
    return e1, np.cross(c, e1)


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


def convex_hull_2d(xy: np.ndarray, rel_eps: float = 1e-9) -> np.ndarray:
    """Andrew's monotone chain; CCW; near-collinear vertices (within rel_eps of extent) collapsed by post-pass."""
    pts = np.unique(np.asarray(xy, dtype=np.float64).reshape(-1, 2), axis=0)
    if pts.shape[0] == 1:
        return pts
    scale = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 1e-300)
    eps = rel_eps * scale * scale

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
                if cross(ring[prev_i], ring[i], ring[next_i]) <= eps:
                    ring = np.delete(ring, i, axis=0)
                    changed = True
                    if ring.shape[0] < 3:
                        break
                else:
                    i += 1
    
    if ring.shape[0] <= 2:
        return np.array([pts[0], pts[-1]]) if np.linalg.norm(pts[-1] - pts[0]) > rel_eps * scale else pts[:1]
    return ring
