"""CSR container for per-chunk covers (spec §4)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import zarr

from . import schemes, spans
from .convention import (
    CONVENTION_NAME, ZARR_CONVENTIONS_ENTRY, ChunkCoverMeta, ConventionError, validate_chunk_time_bounds,
)


def _group(root: object, mode: str) -> zarr.Group:
    """A zarr.Group as-is; anything else goes through zarr.open_group (never creating a root)."""
    if isinstance(root, zarr.Group):
        return root
    try:
        return zarr.open_group(root, mode=mode)
    except (FileNotFoundError, KeyError, ValueError) as e:
        raise ConventionError(f"cannot open zarr group: {e}") from e


def _check_pairs(name: str, a: object) -> None:
    if not isinstance(a, np.ndarray) or a.dtype != np.uint64 or a.ndim != 2 or a.shape[1] != 2:
        raise ConventionError(f"{name} must be a uint64 (n, 2) array")


def _check_row_pointer(name: str, a: object, size: int, end: int) -> None:
    if (not isinstance(a, np.ndarray) or a.dtype != np.int64 or a.shape != (size,)
            or a[0] != 0 or a[-1] != end or np.any(np.diff(a) < 0)):
        raise ConventionError(f"{name} is not a valid CSR row pointer")


@dataclass(frozen=True, eq=False)
class ChunkCovers:
    """Per-chunk covers in CSR form with a block level above them; refuses any broken invariant."""

    meta: ChunkCoverMeta
    offsets: np.ndarray
    ranges: np.ndarray
    extent: np.ndarray
    block_offsets: np.ndarray | None = None
    block_extent_offsets: np.ndarray | None = None
    block_extents: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.meta, ChunkCoverMeta):
            raise ConventionError("meta must be a ChunkCoverMeta")
        offsets, ranges, extent = self.offsets, self.ranges, self.extent
        for name, a in (("ranges", ranges), ("extent", extent)):
            _check_pairs(name, a)
        n = self.meta.n_chunks()
        _check_row_pointer("offsets", offsets, n + 1, ranges.shape[0])
        try:
            for k in range(n):
                spans.validate(ranges[offsets[k]:offsets[k + 1]])
            spans.validate(extent)
        except spans.SpansError as e:
            raise ConventionError(str(e)) from e
        blocks = (self.block_offsets, self.block_extent_offsets, self.block_extents)
        if all(b is None for b in blocks):
            object.__setattr__(self, "block_offsets", np.array([0, n], dtype=np.int64))
            object.__setattr__(self, "block_extent_offsets", np.array([0, extent.shape[0]], dtype=np.int64))
            object.__setattr__(self, "block_extents", extent)
        elif any(b is None for b in blocks):
            raise ConventionError("block_offsets, block_extent_offsets and block_extents must be given together")
        bo, beo, bex = self.block_offsets, self.block_extent_offsets, self.block_extents
        _check_pairs("block_extents", bex)
        if (not isinstance(bo, np.ndarray) or bo.dtype != np.int64 or bo.ndim != 1 or bo.size < 2
                or bo[0] != 0 or bo[-1] != n or np.any(np.diff(bo) <= 0)):
            raise ConventionError("block_offsets must be strictly increasing int64 from 0 to n_chunks")
        _check_row_pointer("block_extent_offsets", beo, bo.size, bex.shape[0])
        for b in range(bo.size - 1):
            expected = spans.coalesce(ranges[offsets[bo[b]]:offsets[bo[b + 1]]])
            if not np.array_equal(bex[beo[b]:beo[b + 1]], expected):
                raise ConventionError(f"block_extents[{b}] is not the union of its chunk covers")
        if not np.array_equal(extent, spans.coalesce(bex)):
            raise ConventionError("extent is not the union of the block extents")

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

    @classmethod
    def build(cls, lat, lon, chunk_shape, *, scheme, level, dilation_level, arrays, geolocation=("lat", "lon")):
        """`hull` strategy; see `virtual_swath_index.build`."""
        from .build import build  # build imports ChunkCovers

        return build(lat, lon, chunk_shape, scheme=scheme, level=level, dilation_level=dilation_level,
                     arrays=arrays, geolocation=geolocation)

    @classmethod
    def concat(cls, parts: Sequence["ChunkCovers"]) -> "ChunkCovers":
        """Covers of arrays concatenated along axis 0; each part keeps its blocks."""
        parts = list(parts)
        if not parts:
            raise ConventionError("concat needs at least one part")
        m0 = parts[0].meta

        def key(m: ChunkCoverMeta):
            return (m.scheme, m.chunk_shape, m.array_shape[1:], m.geolocation, m.cover, m.arrays)

        if any(key(p.meta) != key(m0) for p in parts):
            raise ConventionError("parts differ in scheme, chunk grid, geolocation, cover or arrays")
        if any(p.meta.array_shape[0] % p.meta.chunk_shape[0] for p in parts[:-1]):
            raise ConventionError("only the last part may have a ragged leading chunk")
        meta = ChunkCoverMeta(
            scheme=m0.scheme,
            array_shape=(sum(p.meta.array_shape[0] for p in parts), *m0.array_shape[1:]),
            chunk_shape=m0.chunk_shape, geolocation=m0.geolocation, cover=m0.cover, arrays=m0.arrays,
        )
        offsets, bo, beo = [np.zeros(1, np.int64)], [np.zeros(1, np.int64)], [np.zeros(1, np.int64)]
        ranges, bex = [], []
        n_chunks = n_ranges = n_bex = 0
        for p in parts:
            offsets.append(p.offsets[1:] + n_ranges)
            bo.append(p.block_offsets[1:] + n_chunks)
            beo.append(p.block_extent_offsets[1:] + n_bex)
            ranges.append(p.ranges)
            bex.append(p.block_extents)
            n_chunks += p.meta.n_chunks()
            n_ranges += p.ranges.shape[0]
            n_bex += p.block_extents.shape[0]
        ranges = np.ascontiguousarray(np.concatenate(ranges, axis=0), dtype=np.uint64).reshape(-1, 2)
        bex = np.ascontiguousarray(np.concatenate(bex, axis=0), dtype=np.uint64).reshape(-1, 2)
        return cls(meta, np.concatenate(offsets).astype(np.int64), ranges, spans.coalesce(bex),
                   np.concatenate(bo).astype(np.int64), np.concatenate(beo).astype(np.int64), bex)

    def chunk(self, k: int) -> np.ndarray:
        return self.ranges[self.offsets[k]:self.offsets[k + 1]]

    def n_blocks(self) -> int:
        return self.block_offsets.size - 1

    def block_extent(self, b: int) -> np.ndarray:
        return self.block_extents[self.block_extent_offsets[b]:self.block_extent_offsets[b + 1]]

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
        bo, beo = self.block_offsets, self.block_extent_offsets
        for b in range(bo.size - 1):
            if not spans.intersects_canonical(self.block_extents[beo[b]:beo[b + 1]], region):
                continue
            for k in range(bo[b], bo[b + 1]):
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
        try:
            existing = root[group_path]
        except KeyError:
            existing = None
        if isinstance(existing, zarr.Array):
            raise ConventionError(f"group_path {group_path!r} collides with an existing array")
        g = root.require_group(group_path)
        for name, arr in (("offsets", self.offsets), ("ranges", self.ranges), ("extent", self.extent),
                          ("block_offsets", self.block_offsets),
                          ("block_extent_offsets", self.block_extent_offsets),
                          ("block_extents", self.block_extents)):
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
        block_offsets = _read(g, path, "block_offsets", np.int64, 1)
        block_extent_offsets = _read(g, path, "block_extent_offsets", np.int64, 1)
        block_extents = _read(g, path, "block_extents", np.uint64, 2)
        if "time_bounds_ns" in g:
            time_bounds = _read(g, path, "time_bounds_ns", np.int64, 2)
            validate_chunk_time_bounds(time_bounds, meta.n_chunks())
        return cls(meta, offsets, ranges, extent, block_offsets, block_extent_offsets, block_extents)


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
