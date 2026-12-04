"""Demo step 3: region query with over-fetch measurement and a brute-force zero-false-negative check."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import zarr

from ..covers import ChunkCovers
from ..query import fetched_bytes, pixels_in_region, read_chunks
from ..schemes import Scheme


@dataclass(frozen=True)
class QueryReport:
    n_chunks_total: int
    n_chunks_selected: int
    bytes_fetched: int
    bytes_kept: int
    bytes_decoded: int
    pixels_fetched: int
    pixels_kept: int
    false_negatives: int
    query_seconds: float

    @property
    def overfetch(self) -> float:
        """Decoded bytes of the selected data chunks over decoded bytes kept; stored bytes never enter the ratio."""
        return self.bytes_decoded / self.bytes_kept if self.bytes_kept else math.inf


def run_query(group: zarr.Group, array: str, region_lat, region_lon, *, scheme: Scheme, region_level: int,
              pixel_level: int) -> QueryReport:
    """Select chunks by cover, fetch only those, post-filter pixels; then check every in-region pixel was selected.

    The false-negative check reads the full geolocation (that is the brute force) and compares against the mask.
    """
    t0 = time.perf_counter()
    covers = ChunkCovers.open(group, array)
    meta = covers.meta
    region = scheme.region_cover(np.asarray(region_lat, dtype=np.float64), np.asarray(region_lon, dtype=np.float64),
                                 region_level)
    mask = covers.intersecting(region, scheme)
    lat_name, lon_name = meta.geolocation["lat"], meta.geolocation["lon"]
    data = read_chunks(group, meta, mask, (array, lat_name, lon_name))
    level = max(pixel_level, region_level)
    keep = pixels_in_region(data[lat_name], data[lon_name], region, scheme=scheme, level=level)
    fetched_px = sum(math.prod(sl.stop - sl.start for sl in meta.chunk_slice(int(k))) for k in np.flatnonzero(mask))
    itemsize = group[array].dtype.itemsize
    seconds = time.perf_counter() - t0

    lat_all = np.asarray(group[lat_name][:], dtype=np.float64)
    lon_all = np.asarray(group[lon_name][:], dtype=np.float64)
    in_region = pixels_in_region(lat_all, lon_all, region, scheme=scheme, level=level)
    chunk_selected = np.zeros(meta.array_shape[-2:], dtype=bool)  # lat/lon grid: the trailing two axes
    for k in np.flatnonzero(mask.ravel()):
        chunk_selected[meta.chunk_slice(int(k))] = True
    false_negatives = int(np.count_nonzero(in_region & ~chunk_selected))

    return QueryReport(
        n_chunks_total=meta.n_chunks(), n_chunks_selected=int(mask.sum()),
        bytes_fetched=sum(fetched_bytes(group[n], mask.reshape(group[n].cdata_shape))
                          for n in (array, lat_name, lon_name)),
        bytes_kept=int(keep.sum()) * itemsize, bytes_decoded=fetched_px * itemsize,
        pixels_fetched=fetched_px, pixels_kept=int(keep.sum()),
        false_negatives=false_negatives, query_seconds=seconds,
    )


def format_query_report(rep: QueryReport) -> list[str]:
    over = "inf" if math.isinf(rep.overfetch) else f"{rep.overfetch:.2f}"
    return [
        f"chunks selected: {rep.n_chunks_selected}/{rep.n_chunks_total}",
        f"bytes fetched (stored, data+lat+lon): {rep.bytes_fetched}",
        f"bytes decoded: {rep.bytes_decoded}  bytes kept: {rep.bytes_kept}  over-fetch: {over} (decoded/kept)",
        f"pixels fetched: {rep.pixels_fetched}  pixels kept: {rep.pixels_kept}",
        f"false negatives: {rep.false_negatives}",
        f"query seconds: {rep.query_seconds:.3f}",
    ]
