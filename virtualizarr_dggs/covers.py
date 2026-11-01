"""CSR container for per-chunk covers (spec §4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import zarr

from . import schemes, spans
from .convention import CONVENTION_NAME, ZARR_CONVENTIONS_ENTRY, ChunkCoverMeta, ConventionError


def _group(root: object, mode: str) -> zarr.Group:
    """A zarr.Group as-is; anything else goes through zarr.open_group (never creating a root)."""
    if isinstance(root, zarr.Group):
        return root
    try:
        return zarr.open_group(root, mode=mode)
    except (FileNotFoundError, KeyError, ValueError) as e:
        raise ConventionError(f"cannot open zarr group: {e}") from e


@dataclass(frozen=True, eq=False)
class ChunkCovers:
    """Per-chunk covers in CSR form; the constructor refuses any broken invariant."""

    meta: ChunkCoverMeta
    offsets: np.ndarray
    ranges: np.ndarray
    extent: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.meta, ChunkCoverMeta):
            raise ConventionError("meta must be a ChunkCoverMeta")
        offsets, ranges, extent = self.offsets, self.ranges, self.extent
        for name, a in (("ranges", ranges), ("extent", extent)):
            if not isinstance(a, np.ndarray) or a.dtype != np.uint64 or a.ndim != 2 or a.shape[1] != 2:
                raise ConventionError(f"{name} must be a uint64 (n, 2) array")
        n = self.meta.n_chunks()
        if (
            not isinstance(offsets, np.ndarray)
            or offsets.dtype != np.int64
            or offsets.shape != (n + 1,)
            or offsets[0] != 0
            or offsets[-1] != ranges.shape[0]
            or np.any(np.diff(offsets) < 0)
        ):
            raise ConventionError("offsets are not a valid CSR row pointer for this chunk grid")
        try:
            for k in range(n):
                spans.validate(ranges[offsets[k]:offsets[k + 1]])
            spans.validate(extent)
        except spans.SpansError as e:
            raise ConventionError(str(e)) from e
        if not np.array_equal(extent, spans.coalesce(ranges)):
            raise ConventionError("extent is not the union of the chunk covers")

    @classmethod
    def from_chunk_spans(cls, meta: ChunkCoverMeta, per_chunk: list[np.ndarray]) -> "ChunkCovers":
        n = meta.n_chunks()
        if len(per_chunk) != n:
            raise ConventionError(f"expected {n} chunk covers, got {len(per_chunk)}")
        canonical = [spans.coalesce(c) for c in per_chunk]
        counts = np.array([c.shape[0] for c in canonical], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        ranges = np.concatenate(canonical, axis=0)
        ranges = np.ascontiguousarray(ranges, dtype=np.uint64).reshape(-1, 2)
        return cls(meta, offsets, ranges, spans.coalesce(ranges))

    def chunk(self, k: int) -> np.ndarray:
        return self.ranges[self.offsets[k]:self.offsets[k + 1]]

    def intersecting(self, region: np.ndarray, scheme: "schemes.Scheme | str") -> np.ndarray:
        """Chunk mask for a region in the store's scheme; refuses a region tagged with another scheme."""
        name = schemes.scheme_name(scheme)
        if name != self.meta.scheme:
            raise ConventionError(f"region is in scheme {name!r} but covers are in {self.meta.scheme!r}")
        region = spans.validate(region)
        grid = self.meta.chunks_per_axis()
        mask = np.zeros(self.meta.n_chunks(), dtype=bool)
        # Every operand is canonical here (constructor + validate above), so skip re-validation.
        if not spans.intersects_canonical(self.extent, region):
            return mask.reshape(grid)
        for k in range(mask.size):
            mask[k] = spans.intersects_canonical(self.chunk(k), region)
        return mask.reshape(grid)

    def write(self, root: "zarr.Group | object", group_path: str) -> None:
        """Refuses before writing anything unless every listed array exists with the cover grid."""
        root = _group(root, "r+")
        expected = (self.meta.array_shape, self.meta.chunk_shape)
        for name in self.meta.arrays:
            if name not in root:
                raise ConventionError(f"listed array {name!r} not found")
            arr = root[name]
            if not isinstance(arr, zarr.Array):
                raise ConventionError(f"listed array {name!r} is not an array")
            if (tuple(arr.shape), tuple(arr.chunks)) != expected:
                raise ConventionError(
                    f"{name!r} shape/chunks {arr.shape}/{arr.chunks} do not match cover grid {expected[0]}/{expected[1]}"
                )
        conventions = root.attrs.get("zarr_conventions", [])
        if not isinstance(conventions, list):
            raise ConventionError("root zarr_conventions is not a list")
        g = root.require_group(group_path)
        for name, arr in (("offsets", self.offsets), ("ranges", self.ranges), ("extent", self.extent)):
            chunks = tuple(max(1, min(s, 1 << 16)) for s in arr.shape)
            z = g.create_array(name, shape=arr.shape, chunks=chunks, dtype=arr.dtype, overwrite=True)
            if arr.size:
                z[...] = arr
        g.attrs[CONVENTION_NAME] = self.meta.to_attrs()
        if not any(isinstance(c, dict) and c.get("name") == CONVENTION_NAME for c in conventions):
            root.attrs["zarr_conventions"] = [*conventions, ZARR_CONVENTIONS_ENTRY]
        for name in self.meta.arrays:
            root[name].attrs[CONVENTION_NAME] = group_path

    @classmethod
    def open(cls, root: "zarr.Group | object", array_name: str) -> "ChunkCovers":
        root = _group(root, "r")
        try:
            arr = root[array_name]
        except KeyError as e:
            raise ConventionError(f"{array_name!r} not found") from e
        if not isinstance(arr, zarr.Array):
            raise ConventionError(f"{array_name!r} is not an array")
        path = arr.attrs.get(CONVENTION_NAME)
        if not isinstance(path, str):
            raise ConventionError(f"{array_name!r} has no {CONVENTION_NAME} pointer")
        try:
            g = root[path]
        except KeyError as e:
            raise ConventionError(f"{array_name!r} points at missing group {path!r}") from e
        if not isinstance(g, zarr.Group) or CONVENTION_NAME not in g.attrs:
            raise ConventionError(f"{path!r} carries no {CONVENTION_NAME} attributes")
        meta = ChunkCoverMeta.from_attrs(g.attrs[CONVENTION_NAME])
        if array_name not in meta.arrays:
            raise ConventionError(f"{array_name!r} is not listed in {path!r} arrays {list(meta.arrays)}")
        if tuple(arr.shape) != meta.array_shape or tuple(arr.chunks) != meta.chunk_shape:
            raise ConventionError(
                f"{array_name!r} shape/chunks {arr.shape}/{arr.chunks} do not match "
                f"cover grid {meta.array_shape}/{meta.chunk_shape}"
            )
        offsets = _read(g, path, "offsets", np.int64, 1)
        ranges = _read(g, path, "ranges", np.uint64, 2)
        extent = _read(g, path, "extent", np.uint64, 2)
        return cls(meta, offsets, ranges, extent)


def _read(g: zarr.Group, path: str, name: str, dtype: type, ndim: int) -> np.ndarray:
    try:
        z = g[name]
    except KeyError as e:
        raise ConventionError(f"{path!r} is missing companion array {name!r}") from e
    if not isinstance(z, zarr.Array):
        raise ConventionError(f"{path}/{name} is not an array")
    if z.dtype != np.dtype(dtype):
        raise ConventionError(f"{path}/{name} has dtype {z.dtype}, expected {np.dtype(dtype)}")
    if z.ndim != ndim or (ndim == 2 and z.shape[1] != 2):
        raise ConventionError(f"{path}/{name} has shape {z.shape}, expected {'(n, 2)' if ndim == 2 else '(n,)'}")
    return np.asarray(z[...])
