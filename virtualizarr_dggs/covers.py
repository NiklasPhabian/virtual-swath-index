"""CSR container for per-chunk covers (spec §4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import zarr

from . import spans
from .convention import CONVENTION_NAME, ZARR_CONVENTIONS_ENTRY, ChunkCoverMeta, ConventionError


@dataclass(frozen=True)
class ChunkCovers:
    meta: ChunkCoverMeta
    offsets: np.ndarray
    ranges: np.ndarray
    extent: np.ndarray

    @classmethod
    def from_chunk_spans(cls, meta: ChunkCoverMeta, per_chunk: list[np.ndarray]) -> "ChunkCovers":
        n = meta.n_chunks()
        if len(per_chunk) != n:
            raise ConventionError(f"expected {n} chunk covers, got {len(per_chunk)}")
        canonical = [spans.coalesce(c) for c in per_chunk]
        counts = np.array([c.shape[0] for c in canonical], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        ranges = np.concatenate(canonical, axis=0) if canonical else spans.EMPTY
        ranges = np.ascontiguousarray(ranges, dtype=np.uint64).reshape(-1, 2)
        return cls(meta, offsets, ranges, spans.coalesce(ranges))

    def chunk(self, k: int) -> np.ndarray:
        return self.ranges[self.offsets[k]:self.offsets[k + 1]]

    def intersecting(self, region: np.ndarray) -> np.ndarray:
        region = spans.validate(region)
        grid = self.meta.chunks_per_axis()
        mask = np.zeros(self.meta.n_chunks(), dtype=bool)
        if not spans.intersects(self.extent, region):
            return mask.reshape(grid)
        for k in range(mask.size):
            c = self.chunk(k)
            mask[k] = c.shape[0] > 0 and spans.intersects(c, region)
        return mask.reshape(grid)

    def write(self, root: zarr.Group, group_path: str) -> None:
        g = root.require_group(group_path)
        for name, arr in (("offsets", self.offsets), ("ranges", self.ranges), ("extent", self.extent)):
            chunks = tuple(max(1, min(s, 1 << 16)) for s in arr.shape)
            z = g.create_array(name, shape=arr.shape, chunks=chunks, dtype=arr.dtype, overwrite=True)
            if arr.size:
                z[...] = arr
        g.attrs.update({"zarr_conventions": [ZARR_CONVENTIONS_ENTRY], CONVENTION_NAME: self.meta.to_attrs()})
        for name in self.meta.arrays:
            if name in root:
                root[name].attrs[CONVENTION_NAME] = group_path

    @classmethod
    def open(cls, root: zarr.Group, array_name: str) -> "ChunkCovers":
        try:
            arr = root[array_name]
        except KeyError as e:
            raise ConventionError(f"{array_name!r} not found") from e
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
        if tuple(arr.shape) != meta.chunk_grid_shape or tuple(arr.chunks) != meta.chunk_shape:
            raise ConventionError(
                f"{array_name!r} shape/chunks {arr.shape}/{arr.chunks} do not match "
                f"cover grid {meta.chunk_grid_shape}/{meta.chunk_shape}"
            )
        offsets = _read(g, path, "offsets", np.int64, 1)
        ranges = _read(g, path, "ranges", np.uint64, 2)
        extent = _read(g, path, "extent", np.uint64, 2)
        n = meta.n_chunks()
        if (
            offsets.shape != (n + 1,)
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
