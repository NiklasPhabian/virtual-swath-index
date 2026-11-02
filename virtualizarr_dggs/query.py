"""Region query over a covered store: chunk-aligned reads, byte accounting, pixel post-filter (spec §4)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import zarr
from zarr.core.sync import sync

from . import spans
from .convention import ChunkCoverMeta, ConventionError
from .schemes import Scheme


def _selected(mask: np.ndarray, meta_grid: tuple[int, ...] | None = None) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if meta_grid is not None and tuple(m.shape) != tuple(meta_grid):
        raise ConventionError(f"mask shape {m.shape} does not match chunk grid {meta_grid}")
    return np.flatnonzero(m.ravel(order="C"))


def chunk_keys(array: zarr.Array, mask: np.ndarray) -> list[str]:
    """Store keys of the chunks selected by `mask` (shape = chunk grid), in C order."""
    grid = tuple(array.cdata_shape)
    enc = array.metadata.chunk_key_encoding
    prefix = f"{array.path}/" if array.path else ""
    return [prefix + enc.encode_chunk_key(np.unravel_index(k, grid)) for k in _selected(mask, grid)]


def fetched_bytes(array: zarr.Array, mask: np.ndarray) -> int:
    """Stored byte size of the selected chunks (virtual refs report their manifest length); reads no data."""
    return int(sum(sync(array.store.getsize(key)) for key in chunk_keys(array, mask)))


def read_chunks(group: zarr.Group, meta: ChunkCoverMeta, mask: np.ndarray,
                names: Sequence[str]) -> dict[str, np.ndarray]:
    """Full-shape float64 arrays, NaN outside the selected chunks, read one chunk at a time."""
    ks = _selected(mask, meta.chunks_per_axis())
    out = {}
    for name in names:
        arr = group[name]
        if tuple(arr.shape) != meta.array_shape or tuple(arr.chunks) != meta.chunk_shape:
            raise ConventionError(f"{name!r} shape/chunks {arr.shape}/{arr.chunks} do not match cover grid")
        full = np.full(meta.array_shape, np.nan, dtype=np.float64)
        for k in ks:
            sl = meta.chunk_slice(int(k))
            full[sl] = arr[sl]
        out[name] = full
    return out
