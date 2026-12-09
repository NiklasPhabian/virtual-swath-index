"""Wall-clock the stages of indexing one granule, to see where the per-granule build time goes.

Usage: python -m virtual_swath_index.demo.profile_granule [--name GRANULE] [--repeat N]

Stages, in build order: CMR lookup + DMR++ open (``open_virtual``), virtual manifest write
(``write_virtual``), latitude/longitude read through the virtual store, hull + cover build in
memory, cover write, ``sst_dtime`` read for time bounds. The repo is a throwaway on local disk.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import zarr

from .. import schemes
from ..covers import ChunkCovers
from ..query import read_geolocation
from .cli import edl_token
from .inputs import GranuleRef, find_granules, open_virtual
from .store import (
    _chunk_time_bounds_ns,
    _validate_collection_dataset,
    create_repo,
    open_repo,
    write_virtual,
)

DEFAULT_NAME = "20240615001500-JPL-L2P_GHRSST-SSTskin-MODIS_A-N-v02.0-fv01.0"
SHORT_NAME = "MODIS_A-JPL-L2P-v2019.0"


def _stage(timings: dict[str, float], name: str):
    class _T:
        def __enter__(self):
            self.t0 = time.perf_counter()

        def __exit__(self, *exc):
            timings[name] = timings.get(name, 0.0) + time.perf_counter() - self.t0

    return _T()


def profile_once(ref: GranuleRef, token: str | None, *, level: int, dilation_level: int) -> dict[str, float]:
    timings: dict[str, float] = {}
    scheme = schemes.get("stare")
    tmp = Path(tempfile.mkdtemp(prefix="vsi-profile-", dir=Path.cwd()))
    try:
        with _stage(timings, "open_virtual"):
            dataset = open_virtual(ref)
        try:
            reference_time_ns = _validate_collection_dataset(ref, dataset)
            with _stage(timings, "create_repo"):
                create_repo(tmp)
                repo = open_repo(tmp, token=token)
                session = repo.writable_session("main")
            with _stage(timings, "write_virtual"):
                write_virtual(dataset, session, group="g")
            root = zarr.open_group(session.store, mode="r+")
            group = root["g"]
            with _stage(timings, "read_lat_lon"):
                lat = read_geolocation(group["lat"])
                lon = read_geolocation(group["lon"])
            with _stage(timings, "build_covers"):
                covers = ChunkCovers.build(
                    lat, lon, tuple(group["sea_surface_temperature"].chunks), scheme=scheme, level=level,
                    dilation_level=dilation_level, arrays=("sea_surface_temperature", "sst_dtime"),
                )
            with _stage(timings, "write_covers"):
                covers.write(group, "dggs_chunk_cover")
            with _stage(timings, "read_sst_dtime"):
                _chunk_time_bounds_ns(group, covers, reference_time_ns)
            with _stage(timings, "commit"):
                session.commit("profile")
        finally:
            close = getattr(dataset, "close", None)
            if close is not None:
                close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    timings["total"] = sum(v for k, v in timings.items() if k != "total")
    return timings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default=DEFAULT_NAME)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--level", type=int, default=12)
    ap.add_argument("--dilation-level", type=int, default=13)
    args = ap.parse_args(argv)
    refs = [r for r in find_granules(SHORT_NAME, ("2024-06-15T00:00:00Z", "2024-06-15T23:59:59Z"), limit=400)
            if r.name == args.name]
    if not refs:
        raise SystemExit(f"no granule named {args.name}")
    token = edl_token()
    runs = [profile_once(refs[0], token, level=args.level, dilation_level=args.dilation_level)
            for _ in range(args.repeat)]
    keys = list(runs[0])
    summary = {k: {"median_s": float(np.median([r[k] for r in runs])),
                   "min_s": float(min(r[k] for r in runs)),
                   "max_s": float(max(r[k] for r in runs))} for k in keys}
    print(json.dumps({"granule": args.name, "repeat": args.repeat, "stages": summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
