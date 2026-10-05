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
        try:
            if attrs["version"] != CONVENTION_VERSION:
                raise ConventionError(f"unsupported version {attrs['version']!r}")
            dggs = attrs["dggs"]
            name = dggs["name"]
            if name not in POSITION_ENCODINGS:
                raise ConventionError(f"unknown dggs.name {name!r}")
            if dggs.get("position_encoding") != POSITION_ENCODINGS[name]:
                raise ConventionError("position_encoding does not match dggs.name")
            if dggs.get("refinement_level") is not None:
                raise ConventionError("refinement_level must be null for multi-resolution covers")
            grid = attrs["chunk_grid"]
            return cls(
                scheme=name,
                chunk_grid_shape=tuple(int(x) for x in grid["shape"]),
                chunk_shape=tuple(int(x) for x in grid["chunk_shape"]),
                geolocation=dict(attrs["geolocation"]),
                cover=dict(attrs["cover"]),
                arrays=tuple(attrs["arrays"]),
            )
        except KeyError as e:
            raise ConventionError(f"missing key {e}") from e
