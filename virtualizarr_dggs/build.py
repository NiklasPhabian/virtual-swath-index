"""`hull` build strategy: per-chunk dilated spherical hull → Scheme.region_cover (increment-2 spec §4)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import hull, spans
from .convention import ChunkCoverMeta, ConventionError
from .covers import ChunkCovers
from .schemes import Scheme


def chunk_samples(lat: np.ndarray, lon: np.ndarray) -> np.ndarray | None:
    """Boundary pixels when all are valid (the hull of a continuous image of a rectangle is the hull of its
    boundary's image); otherwise every valid pixel; None if none is valid."""
    valid = np.isfinite(lat) & np.isfinite(lon)
    if not valid.any():
        return None
    edge = np.zeros(lat.shape, dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    pick = edge if valid[edge].all() else valid
    return hull.unit_vectors(lat[pick], lon[pick])


def build(lat: np.ndarray, lon: np.ndarray, chunk_shape: Sequence[int], *, scheme: Scheme, level: int,
          dilation_level: int, arrays: Sequence[str], geolocation: Sequence[str] = ("lat", "lon")) -> ChunkCovers:
    """Cover each chunk by its sample hull dilated by δ = 2·cell_radius(dilation_level), at `level`.

    δ is twice the cell circumradius bound because the pixel's cell may extend a full diameter from its centre.
    """
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    if lat.ndim != 2 or lat.shape != lon.shape:
        raise ConventionError(f"lat and lon must be 2-D arrays of equal shape, got {lat.shape} and {lon.shape}")
    if not isinstance(scheme, Scheme):
        raise ConventionError("scheme must implement the Scheme protocol")
    if len(geolocation) != 2:
        raise ConventionError("geolocation must name (lat, lon)")
    for what, lv in (("level", level), ("dilation_level", dilation_level)):
        if not isinstance(lv, (int, np.integer)) or isinstance(lv, bool) or not 0 <= lv <= scheme.max_level:
            raise ConventionError(f"{what} must be an integer in [0, {scheme.max_level}], got {lv!r}")
    delta = 2.0 * scheme.cell_radius(dilation_level)
    chunk_shape = tuple(chunk_shape)
    lead = (1,) * max(len(chunk_shape) - 2, 0)  # lat/lon are the trailing two axes; leading axes are singleton
    meta = ChunkCoverMeta(
        scheme=scheme.name, array_shape=(*lead, *lat.shape), chunk_shape=chunk_shape,
        geolocation={"lat": geolocation[0], "lon": geolocation[1]},
        cover={"strategy": "hull", "level": int(level), "dilation_level": int(dilation_level)},
        arrays=tuple(arrays),
    )
    per_chunk = []
    for k in range(meta.n_chunks()):
        sl = meta.chunk_slice(k)  # 2-D: indexes lat/lon directly
        pts = chunk_samples(lat[sl], lon[sl])
        if pts is None:
            per_chunk.append(spans.EMPTY)
            continue
        ring_lat, ring_lon = hull.to_latlon(hull.dilated_hull_ring(pts, delta))
        per_chunk.append(scheme.region_cover(ring_lat, ring_lon, level))
    return ChunkCovers.from_chunk_spans(meta, per_chunk)
