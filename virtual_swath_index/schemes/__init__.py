"""Scheme protocol: point → cell, cell → position span, and polygon → cover."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Scheme(Protocol):
    name: str
    max_level: int

    def cells(self, lat: np.ndarray, lon: np.ndarray, level: int) -> np.ndarray: ...

    def spans(self, cells: np.ndarray) -> np.ndarray: ...

    def region_cover(self, lat: np.ndarray, lon: np.ndarray, level: int) -> np.ndarray: ...

    def query_cover(self, lat: np.ndarray, lon: np.ndarray, level: int) -> np.ndarray: ...

    def cell_radius(self, level: int) -> float:
        """Upper bound, in radians, on the circumradius of any level-`level` cell."""
        ...


def scheme_name(scheme: Scheme | str) -> str:
    if isinstance(scheme, str):
        return scheme
    name = getattr(scheme, "name", None)
    if not isinstance(name, str):
        raise TypeError("scheme must be a Scheme or a scheme name")
    return name


def get(name: str) -> Scheme:
    """Backends import lazily so the S2 path never loads ruststare."""
    if name == "stare":
        from .stare import StareScheme

        return StareScheme()
    if name == "s2":
        from .s2 import S2Scheme

        return S2Scheme()
    raise ValueError(f"unknown scheme {name!r}")


__all__ = ["Scheme", "get", "scheme_name"]
