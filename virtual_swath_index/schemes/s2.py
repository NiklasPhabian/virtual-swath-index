"""S2 backend over the s2geometry bindings; never imports ruststare."""

from __future__ import annotations

import numpy as np

from .. import hull, spans

try:
    import s2geometry
except ImportError as e:  # pragma: no cover - environment-dependent
    raise ImportError(
        "S2Scheme needs the s2geometry Python bindings: pip install 's2geometry>=0.14' "
        "(or pip install 'virtual-swath-index[s2]')"
    ) from e

_MAX_LEVEL = int(s2geometry.S2CellId.kMaxLevel)
_MAX_CELLS = 256
_MIN_AREA = 1e-30  # steradians; S2 reports a collinear ring as having area ~1e-308


class S2Scheme:
    name = "s2"
    max_level = _MAX_LEVEL

    def _level(self, level: int) -> int:
        if not isinstance(level, (int, np.integer)) or isinstance(level, bool) or not 0 <= level <= self.max_level:
            raise ValueError(f"level must be an integer in [0, {self.max_level}], got {level!r}")
        return int(level)

    def cells(self, lat: np.ndarray, lon: np.ndarray, level: int) -> np.ndarray:
        level = self._level(level)
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        if lat.shape != lon.shape:
            raise ValueError(f"lat shape {lat.shape} != lon shape {lon.shape}")
        if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
            raise ValueError("latitude and longitude must be finite")
        if ((lat < -90) | (lat > 90)).any():
            raise ValueError("latitude must be in [-90, 90]")
        if ((lon < -180) | (lon > 180)).any():
            raise ValueError("longitude must be in [-180, 180]")
        out = np.fromiter(
            (
                s2geometry.S2CellId(s2geometry.S2LatLng.FromDegrees(a, b)).parent(level).id()
                for a, b in zip(lat.ravel().tolist(), lon.ravel().tolist())
            ),
            dtype=np.uint64,
            count=lat.size,
        )
        return out.reshape(lat.shape)

    def spans(self, cells: np.ndarray) -> np.ndarray:
        cells = np.asarray(cells)
        if cells.dtype.kind not in "ui":
            raise ValueError(f"cell IDs must be integers, got dtype {cells.dtype}")
        if cells.dtype.kind == "i" and (cells < 0).any():
            raise ValueError("cell IDs must be non-negative")
        flat = cells.astype(np.uint64, copy=False).ravel()
        out = np.empty((flat.size, 2), dtype=np.uint64)
        for k, raw in enumerate(flat.tolist()):
            cell = s2geometry.S2CellId(raw)
            if not cell.is_valid():
                raise ValueError(f"invalid S2 cell ID {raw}")
            out[k, 0] = cell.range_min().id()
            out[k, 1] = cell.range_max().id()
        return out

    def _loop(self, lat: np.ndarray, lon: np.ndarray, *, convex: bool):
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        if lat.ndim != 1 or lat.shape != lon.shape:
            raise ValueError(f"ring lat/lon must be 1-D arrays of equal length, got {lat.shape} and {lon.shape}")
        if lat.size < 3:
            raise ValueError("a ring needs at least three vertices")
        if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
            raise ValueError("ring coordinates must be finite")
        if ((lat < -90) | (lat > 90)).any() or ((lon < -180) | (lon > 180)).any():
            raise ValueError("ring coordinates must have latitude in [-90, 90] and longitude in [-180, 180]")
        xyz = hull.unit_vectors(lat, lon)
        # Triple products of consecutive vertices: the turn direction at each vertex.
        turn = np.einsum("ij,ij->i", np.cross(xyz, np.roll(xyz, -1, axis=0)), np.roll(xyz, -2, axis=0))
        loop = s2geometry.S2Loop(
            [s2geometry.S2LatLng.FromDegrees(a, b).ToPoint() for a, b in zip(lat.tolist(), lon.tolist())]
        )
        if not loop.IsValid():
            raise ValueError("ring is not a valid simple spherical polygon (repeated, crossing or degenerate edges)")
        if not (turn > 0).any() and not (turn < 0).any():
            raise ValueError("ring is degenerate (collinear vertices)")
        if convex and ((turn > 0).any() and (turn < 0).any()):
            raise ValueError("region_cover needs a convex ring; use query_cover for concave polygons")
        loop.Normalize()
        area = loop.GetArea()
        if not _MIN_AREA <= area < 2.0 * np.pi:
            raise ValueError("ring must enclose a non-degenerate region smaller than a hemisphere")
        return loop

    def _cover(self, loop, level: int) -> np.ndarray:
        coverer = s2geometry.S2RegionCoverer()
        coverer.set_max_level(level)
        coverer.set_max_cells(_MAX_CELLS)
        cells = coverer.GetCovering(s2geometry.S2Polygon(loop))
        raw = np.array([(c.range_min().id(), c.range_max().id()) for c in cells], dtype=np.uint64)
        return spans.coalesce(raw.reshape(-1, 2))

    def region_cover(self, lat: np.ndarray, lon: np.ndarray, level: int) -> np.ndarray:
        level = self._level(level)
        return self._cover(self._loop(lat, lon, convex=True), level)

    def query_cover(self, lat: np.ndarray, lon: np.ndarray, level: int) -> np.ndarray:
        level = self._level(level)
        return self._cover(self._loop(lat, lon, convex=False), level)

    def cell_radius(self, level: int) -> float:
        # Bound on the center-to-point distance in any level-L cell: S2's maximum diagonal (kMaxDiag in
        # s2/s2metrics.cc) is below 3 * 2**-L radians, and a diameter bounds the circumradius.
        return 3.0 * 2.0 ** -self._level(level)
