"""The `dggs_chunk_cover` attribute object (spec §4)."""

from __future__ import annotations

import math
from dataclasses import dataclass

CONVENTION_NAME = "dggs_chunk_cover"
CONVENTION_VERSION = "0.1"
POSITION_ENCODINGS = {"stare": "sid_span_v1", "s2": "leaf_range_v1"}
ZARR_CONVENTIONS_ENTRY = {
    "name": CONVENTION_NAME,
    "description": "Per-chunk DGGS covers as companion arrays (offsets, ranges, extent)",
    "spec_url": "https://github.com/NiklasPhabian/virtual-swath-index#chunk-cover-convention",
}


class ConventionError(ValueError):
    """Metadata does not conform; readers refuse rather than repair."""


@dataclass(frozen=True)
class ChunkCoverMeta:
    scheme: str
    chunk_grid_shape: tuple[int, ...]
    chunk_shape: tuple[int, ...]
    geolocation: dict[str, str]
    cover: dict
    arrays: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.scheme not in POSITION_ENCODINGS:
            raise ConventionError(f"unknown dggs.name {self.scheme!r}")
        if len(self.chunk_grid_shape) != len(self.chunk_shape):
            raise ConventionError("chunk_grid.shape and chunk_shape have different rank")
        if any(d <= 0 for d in (*self.chunk_grid_shape, *self.chunk_shape)):
            raise ConventionError("dimensions must be positive")
        if set(self.geolocation) != {"lat", "lon"}:
            raise ConventionError("geolocation must name exactly 'lat' and 'lon'")

    def chunks_per_axis(self) -> tuple[int, ...]:
        return tuple(math.ceil(s / c) for s, c in zip(self.chunk_grid_shape, self.chunk_shape))

    def n_chunks(self) -> int:
        return math.prod(self.chunks_per_axis())

    def to_attrs(self) -> dict:
        return {
            "version": CONVENTION_VERSION,
            "dggs": {
                "name": self.scheme,
                "refinement_level": None,
                "position_encoding": POSITION_ENCODINGS[self.scheme],
            },
            "chunk_grid": {"shape": list(self.chunk_grid_shape), "chunk_shape": list(self.chunk_shape)},
            "geolocation": dict(self.geolocation),
            "cover": dict(self.cover),
            "arrays": list(self.arrays),
        }

    @classmethod
    def from_attrs(cls, attrs: dict) -> "ChunkCoverMeta":
        top = _mapping(attrs, "attributes", {"version", "dggs", "chunk_grid", "geolocation", "cover", "arrays"})
        if top["version"] != CONVENTION_VERSION:
            raise ConventionError(f"unsupported version {top['version']!r}")
        dggs = _mapping(top["dggs"], "dggs", {"name", "refinement_level", "position_encoding"})
        name = dggs["name"]
        if name not in POSITION_ENCODINGS:
            raise ConventionError(f"unknown dggs.name {name!r}")
        if dggs["position_encoding"] != POSITION_ENCODINGS[name]:
            raise ConventionError("position_encoding does not match dggs.name")
        if dggs["refinement_level"] is not None:
            raise ConventionError("refinement_level must be null for multi-resolution covers")
        grid = _mapping(top["chunk_grid"], "chunk_grid", {"shape", "chunk_shape"})
        geolocation = _mapping(top["geolocation"], "geolocation", {"lat", "lon"})
        if not all(isinstance(v, str) for v in geolocation.values()):
            raise ConventionError("geolocation values must be strings")
        cover = _mapping(top["cover"], "cover", {"strategy", "level", "dilation_level"})
        if not isinstance(cover["strategy"], str):
            raise ConventionError("cover.strategy must be a string")
        if not (_is_int(cover["level"]) and _is_int(cover["dilation_level"])):
            raise ConventionError("cover.level and cover.dilation_level must be integers")
        arrays = top["arrays"]
        if not isinstance(arrays, list) or not arrays or not all(isinstance(a, str) for a in arrays):
            raise ConventionError("arrays must be a non-empty list of strings")
        return cls(
            scheme=name,
            chunk_grid_shape=_int_tuple(grid["shape"], "chunk_grid.shape"),
            chunk_shape=_int_tuple(grid["chunk_shape"], "chunk_grid.chunk_shape"),
            geolocation=dict(geolocation),
            cover=dict(cover),
            arrays=tuple(arrays),
        )


def _is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _mapping(obj: object, what: str, keys: set[str]) -> dict:
    if not isinstance(obj, dict):
        raise ConventionError(f"{what} must be an object")
    if missing := keys - obj.keys():
        raise ConventionError(f"{what} is missing keys {sorted(missing)}")
    if extra := obj.keys() - keys:
        raise ConventionError(f"{what} has unknown keys {sorted(extra)}")
    return obj


def _int_tuple(obj: object, what: str) -> tuple[int, ...]:
    if not isinstance(obj, (list, tuple)) or not all(_is_int(x) for x in obj):
        raise ConventionError(f"{what} must be a list of integers")
    return tuple(obj)
