"""Reproduce collection build and selected-source-read measurements."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import zarr
from zarr.core.array import Array
from zarr.storage import WrapperStore

from ..query import fetched_bytes, run_collection_query
from . import cli, inputs
from .store import build_collection_store, open_repo


class _SourceChunkCache(WrapperStore):
    """Time source chunk fetches and replay those bytes without source I/O."""

    def __init__(self, store):
        super().__init__(store)
        self.chunks = {}
        self.replay = False
        self.fetch_seconds = 0.0
        self._active_fetches = 0
        self._fetch_started = 0.0

    async def get(self, key, prototype, byte_range=None):
        parts = key.split("/")
        is_source_chunk = (
            len(parts) >= 4
            and parts[0] == "granules"
            and parts[2] in {cli.ARRAY, "sst_dtime", "lat", "lon", "quality_level"}
            and parts[3] != "zarr.json"
        )
        if not is_source_chunk:
            return await self._store.get(key, prototype, byte_range)
        cache_key = (key, byte_range)
        if self.replay:
            if cache_key not in self.chunks:
                raise RuntimeError(f"source chunk was not cached during first query: {key}")
            value = self.chunks[cache_key]
            return None if value is None else prototype.buffer.from_bytes(value)
        if self._active_fetches == 0:
            self._fetch_started = time.perf_counter()
        self._active_fetches += 1
        try:
            result = await self._store.get(key, prototype, byte_range)
            self.chunks[cache_key] = None if result is None else result.to_bytes()
            return result
        finally:
            self._active_fetches -= 1
            if self._active_fetches == 0:
                self.fetch_seconds += time.perf_counter() - self._fetch_started

    async def get_partial_values(self, prototype, key_ranges):
        return await asyncio.gather(*(self.get(key, prototype, byte_range) for key, byte_range in key_ranges))

    async def getsize(self, key):
        return await self._store.getsize(key)


def _peak_rss_kib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss // 1024 if sys.platform == "darwin" else rss


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--existing", action="store_true", help="query an existing collection instead of building")
    parser.add_argument("--checkpoint", type=Path, help="persist build checkpoints here and resume them on retry")
    parser.add_argument("--checkpoint-every", type=int, default=10, help="checkpoint after this many granules")
    parser.add_argument("--workers", type=int, default=1,
                        help="granules read and indexed concurrently (writes stay serial and ordered)")
    parser.add_argument("--build-start")
    parser.add_argument("--build-end")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--region", type=cli._parse_region, default=cli._parse_region(
        "-38,12.5,-38,13.5,-34,13.5,-34,12.5"
    ))
    parser.add_argument("--start", default="2024-06-15T00:04:00Z")
    parser.add_argument("--end", default="2024-06-15T00:06:00Z")
    parser.add_argument("--level", type=int, default=10)
    parser.add_argument("--dilation-level", type=int, default=13)
    parser.add_argument("--region-level", type=int, default=12)
    parser.add_argument("--pixel-level", type=int, default=13)
    args = parser.parse_args(argv)
    if args.existing and args.checkpoint is not None:
        parser.error("--checkpoint cannot be used with --existing")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    repo_path = Path(args.repo)
    token = cli.edl_token()
    discovery_seconds = build_seconds = build_peak_rss_kib = None
    if not args.existing:
        before = time.perf_counter()
        if args.build_start is None and args.build_end is None and args.limit is None:
            refs = inputs.find_demo_collection()
        elif args.build_start and args.build_end and args.limit and args.limit > 0:
            refs = inputs.find_granules(inputs.DEFAULT_SHORT_NAME, (args.build_start, args.build_end), limit=args.limit)
            if not refs:
                raise ValueError("no granules found for the requested interval")
        else:
            parser.error("--build-start, --build-end and a positive --limit are required together")
        discovery_seconds = time.perf_counter() - before
        before = time.perf_counter()
        def report_progress(done, total, saved, granule):
            elapsed = time.perf_counter() - before
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            label = granule if granule is not None else "starting/resuming"
            print(
                f"{stamp} processed {done}/{total} ({100 * done / total:.1f}%), "
                f"checkpointed {saved}/{total}, elapsed this attempt {elapsed:.1f}s, {label}",
                file=sys.stderr, flush=True,
            )

        build_collection_store(repo_path, refs, token=token, scheme=cli._scheme(),
                               level=args.level, dilation_level=args.dilation_level,
                               checkpoint_path=args.checkpoint, checkpoint_every=args.checkpoint_every,
                               progress=report_progress, workers=args.workers)
        build_seconds = time.perf_counter() - before
        build_peak_rss_kib = _peak_rss_kib()

    before = time.perf_counter()
    store = _SourceChunkCache(open_repo(repo_path, token=token).readonly_session("main").store)
    root = zarr.open_group(store, mode="r")
    open_seconds = time.perf_counter() - before
    source_read_seconds = 0.0
    original_getitem = Array.__getitem__
    names = {cli.ARRAY, "sst_dtime", "lat", "lon", "quality_level"}

    def timed_getitem(array, selection):
        nonlocal source_read_seconds
        if not str(array.path).startswith("granules/") or str(array.path).split("/")[-1] not in names:
            return original_getitem(array, selection)
        before_read = time.perf_counter()
        try:
            return original_getitem(array, selection)
        finally:
            source_read_seconds += time.perf_counter() - before_read

    before = time.perf_counter()
    with patch.object(Array, "__getitem__", timed_getitem):
        result = run_collection_query(
            root, *args.region, start=args.start, end=args.end, scheme=cli._scheme(),
            region_level=args.region_level, pixel_level=args.pixel_level,
        )
    query_seconds = time.perf_counter() - before
    store.replay = True
    before = time.perf_counter()
    cached_result = run_collection_query(
        root, *args.region, start=args.start, end=args.end, scheme=cli._scheme(),
        region_level=args.region_level, pixel_level=args.pixel_level,
    )
    cached_query_seconds = time.perf_counter() - before
    np.testing.assert_equal(cached_result.observations, result.observations)
    np.testing.assert_equal(cached_result.chunk_masks, result.chunk_masks)
    index = root["collection/index"]
    index_stored_bytes = sum(
        fetched_bytes(array, np.ones(array.cdata_shape, dtype=bool))
        for _, array in index.arrays()
    )
    stats = [path.stat() for path in repo_path.rglob("*") if path.is_file()]
    report = {
        "discovery_seconds": discovery_seconds,
        "build_seconds": build_seconds,
        "open_seconds": open_seconds,
        "query_seconds": query_seconds,
        "source_read_seconds": source_read_seconds,
        "other_query_seconds": query_seconds - source_read_seconds,
        "source_read_note": "source array reads include network, decompression and local read overhead",
        "source_fetch_seconds": store.fetch_seconds,
        "cached_query_seconds": cached_query_seconds,
        "cached_source_chunks": len(store.chunks),
        "cached_query_observations": cached_result.n_observations,
        "timing_note": (
            "source fetch wall time includes storage backend overhead; cached query replays source bytes "
            "locally and includes decompression, filtering and local metadata I/O"
        ),
        "snapshot_logical_bytes": sum(stat.st_size for stat in stats),
        "snapshot_allocated_bytes": sum(stat.st_blocks * 512 for stat in stats),
        "index_stored_bytes": index_stored_bytes,
        "index_size_note": "stored index array chunks only; excludes index metadata and storage container overhead",
        "collection_granules": index["granule_id"].shape[0],
        "build_peak_rss_kib": build_peak_rss_kib,
        "peak_rss_kib": _peak_rss_kib(),
        "granules_considered": result.n_granules_considered,
        "granules_selected": result.n_granules_selected,
        "chunks_total": result.n_chunks_total,
        "chunks_selected": result.n_chunks_selected,
        "observations": result.n_observations,
        "stored_bytes_by_array": result.stored_bytes_by_array,
        "decoded_overfetch": result.decoded_overfetch,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
