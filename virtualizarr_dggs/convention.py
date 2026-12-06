"""The `dggs_chunk_cover` attribute object (spec §4)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CONVENTION_NAME = "dggs_chunk_cover"
CONVENTION_VERSION = "0.2"
POSITION_ENCODINGS = {"stare": "sid_span_v1", "s2": "leaf_range_v1"}
TIME_WITHOUT_OBSERVATIONS = (np.iinfo(np.int64).max, np.iinfo(np.int64).min)
ZARR_CONVENTIONS_ENTRY = {
    "name": CONVENTION_NAME,
    "description": "Per-chunk DGGS covers as companion arrays (offsets, ranges, extent, block_offsets, "
                   "block_extent_offsets, block_extents)",
    "spec_url": "https://github.com/NiklasPhabian/virtual-swath-index#chunk-cover-convention",
}


class ConventionError(ValueError):
    """Metadata does not conform; readers refuse rather than repair."""


def validate_chunk_time_bounds(bounds: np.ndarray, n_chunks: int) -> None:
    """Validate the optional inclusive UTC-nanosecond companion."""
    if bounds.dtype != np.int64 or bounds.shape != (n_chunks, 2):
        raise ConventionError("time_bounds_ns must be int64 with shape (n_chunks, 2)")
    empty = (bounds[:, 0] == TIME_WITHOUT_OBSERVATIONS[0]) & (
        bounds[:, 1] == TIME_WITHOUT_OBSERVATIONS[1]
    )
    if np.any((bounds[:, 0] > bounds[:, 1]) & ~empty):
        raise ConventionError("time_bounds_ns contains an invalid inverted interval")


@dataclass(frozen=True)
class ChunkCoverMeta:
    """Validated on construction; `chunk_grid.shape` in the JSON is `array_shape` here."""
    __hash__ = None

    scheme: str
    array_shape: tuple[int, ...]
    chunk_shape: tuple[int, ...]
    geolocation: dict[str, str]
    cover: dict
    arrays: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.scheme, str) or self.scheme not in POSITION_ENCODINGS:
            raise ConventionError(f"unknown dggs.name {self.scheme!r}")
        array_shape = _dims(self.array_shape, "chunk_grid.shape")
        chunk_shape = _dims(self.chunk_shape, "chunk_grid.chunk_shape")
        if len(array_shape) != len(chunk_shape):
            raise ConventionError("chunk_grid.shape and chunk_shape have different rank")
        geo = self.geolocation
        if not isinstance(geo, dict) or set(geo) != {"lat", "lon"}:
            raise ConventionError("geolocation must name exactly 'lat' and 'lon'")
        if not all(isinstance(v, str) for v in geo.values()):
            raise ConventionError("geolocation values must be strings")
        cover = self.cover
        if not isinstance(cover, dict) or not isinstance(cover.get("strategy"), str):
            raise ConventionError("cover must be an object with a string strategy")
        if not all(_is_int(cover[k]) for k in ("level", "dilation_level") if k in cover):
            raise ConventionError("cover.level and cover.dilation_level must be integers")
        arrays = self.arrays
        if not isinstance(arrays, (list, tuple)) or not arrays or not all(isinstance(a, str) for a in arrays):
            raise ConventionError("arrays must be a non-empty list of strings")
        object.__setattr__(self, "array_shape", array_shape)
        object.__setattr__(self, "chunk_shape", chunk_shape)
        object.__setattr__(self, "geolocation", dict(geo))
        object.__setattr__(self, "cover", dict(cover))
        object.__setattr__(self, "arrays", tuple(arrays))

    def chunks_per_axis(self) -> tuple[int, ...]:
        return tuple(math.ceil(s / c) for s, c in zip(self.array_shape, self.chunk_shape))

    def n_chunks(self) -> int:
        return math.prod(self.chunks_per_axis())

    def _check_spatial_axes(self) -> None:
        if len(self.array_shape) < 2:
            raise ConventionError(f"need at least 2 axes (spatial axes are the trailing two), got {self.array_shape}")
        lead = list(zip(self.array_shape[:-2], self.chunk_shape[:-2]))
        if any(n != 1 or c != 1 for n, c in lead):
            raise ConventionError(
                f"leading axes must all have size 1 and chunk size 1, got shape {self.array_shape} "
                f"chunks {self.chunk_shape}")

    def chunk_slice(self, k: int) -> tuple[slice, slice]:
        """Slices of C-order chunk `k` over the trailing two (spatial) axes; the ragged last chunk is clipped."""
        self._check_spatial_axes()
        grid = self.chunks_per_axis()
        if not 0 <= k < self.n_chunks():
            raise IndexError(f"chunk index {k} out of range for {grid}")
        i, j = divmod(int(k), grid[-1])
        c0, c1 = self.chunk_shape[-2:]
        n0, n1 = self.array_shape[-2:]
        return (slice(i * c0, min((i + 1) * c0, n0)), slice(j * c1, min((j + 1) * c1, n1)))

    def full_chunk_slice(self, k: int) -> tuple[slice, ...]:
        """`chunk_slice` padded with `slice(0, 1)` for each leading axis, indexing the full-rank data array."""
        return (slice(0, 1),) * (len(self.array_shape) - 2) + self.chunk_slice(k)

    def to_attrs(self) -> dict:
        return {
            "version": CONVENTION_VERSION,
            "dggs": {
                "name": self.scheme,
                "refinement_level": None,
                "position_encoding": POSITION_ENCODINGS[self.scheme],
            },
            "chunk_grid": {"shape": list(self.array_shape), "chunk_shape": list(self.chunk_shape)},
            "geolocation": dict(self.geolocation),
            "cover": dict(self.cover),
            "arrays": list(self.arrays),
        }

    @classmethod
    def from_attrs(cls, attrs: dict) -> "ChunkCoverMeta":
        """Checks JSON structure here; field semantics are checked by the constructor."""
        try:
            top = _mapping(attrs, "attributes", {"version", "dggs", "chunk_grid", "geolocation", "cover", "arrays"})
            if top["version"] != CONVENTION_VERSION:
                raise ConventionError(f"unsupported convention version {top['version']!r}; "
                                      f"rebuild the covers with this release ({CONVENTION_VERSION})")
            # dggs reuses the zarr-conventions/dggs object, so extra keys are allowed.
            dggs = _mapping(top["dggs"], "dggs", {"name", "refinement_level", "position_encoding"}, exact=False)
            if dggs["refinement_level"] is not None:
                raise ConventionError("refinement_level must be null for multi-resolution covers")
            grid = _mapping(top["chunk_grid"], "chunk_grid", {"shape", "chunk_shape"})
            meta = cls(
                scheme=dggs["name"],
                array_shape=grid["shape"],
                chunk_shape=grid["chunk_shape"],
                geolocation=top["geolocation"],
                cover=top["cover"],
                arrays=top["arrays"],
            )
            if dggs["position_encoding"] != POSITION_ENCODINGS[meta.scheme]:
                raise ConventionError("position_encoding does not match dggs.name")
            return meta
        except ConventionError:
            raise
        except (KeyError, TypeError, ValueError) as e:
            raise ConventionError(f"malformed {CONVENTION_NAME} attributes: {e}") from e


def _is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _mapping(obj: object, what: str, keys: set[str], exact: bool = True) -> dict:
    if not isinstance(obj, dict):
        raise ConventionError(f"{what} must be an object")
    if missing := keys - obj.keys():
        raise ConventionError(f"{what} is missing keys {sorted(missing)}")
    if exact and (extra := obj.keys() - keys):
        raise ConventionError(f"{what} has unknown keys {sorted(extra)}")
    return obj


def _dims(obj: object, what: str) -> tuple[int, ...]:
    """Positive dimensions as Python ints; numpy integers are normalised, bools and floats refused."""
    if not isinstance(obj, (list, tuple)) or not all(
        isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in obj
    ):
        raise ConventionError(f"{what} must be a list of integers")
    dims = tuple(int(x) for x in obj)
    if any(d <= 0 for d in dims):
        raise ConventionError(f"{what} dimensions must be positive")
    return dims
