"""CSR container for per-chunk covers (spec §4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import spans
from .convention import ChunkCoverMeta, ConventionError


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
