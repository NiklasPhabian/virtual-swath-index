"""STARE backend; the only module in the package that imports ruststare."""

from __future__ import annotations

import math

import numpy as np

try:
    import ruststare
except ImportError as e:  # pragma: no cover - environment-dependent
    raise ImportError(
        "StareScheme needs the ruststare extension: "
        "VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release -m ../RustSTARE/crates/stare-py/Cargo.toml"
    ) from e


def _f64(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


class StareScheme:
    name = "stare"
    max_level = int(ruststare.MAX_LEVEL)

    def _level(self, level: int) -> int:
        if not isinstance(level, (int, np.integer)) or isinstance(level, bool) or not 0 <= level <= self.max_level:
            raise ValueError(f"level must be an integer in [0, {self.max_level}], got {level!r}")
        return int(level)

    def cells(self, lat: np.ndarray, lon: np.ndarray, level: int) -> np.ndarray:
        level = self._level(level)
        lat, lon = _f64(lat), _f64(lon)
        if lat.shape != lon.shape:
            raise ValueError(f"lat shape {lat.shape} != lon shape {lon.shape}")
        return ruststare.latlon_to_sid(lat.ravel(), lon.ravel(), level).reshape(lat.shape)

    def spans(self, cells: np.ndarray) -> np.ndarray:
        return ruststare.sid_span(np.ascontiguousarray(cells, dtype=np.uint64).ravel())

    def region_cover(self, lat: np.ndarray, lon: np.ndarray, level: int) -> np.ndarray:
        level = self._level(level)
        return ruststare.convex_cover(_f64(lat).ravel(), _f64(lon).ravel(), level)

    def query_cover(self, lat: np.ndarray, lon: np.ndarray, level: int) -> np.ndarray:
        level = self._level(level)
        return ruststare.polygon_cover(_f64(lat).ravel(), _f64(lon).ravel(), level)

    def cell_radius(self, level: int) -> float:
        # Upper bound on a level-L trixel's circumradius; measured maximum ≈ 0.90× this bound. Trixel edges do
        # NOT halve exactly — the longest edge at level L is ≈ 1.56× this value — so this is a circumradius
        # bound only.
        return (math.pi / 2) / 2 ** self._level(level)
