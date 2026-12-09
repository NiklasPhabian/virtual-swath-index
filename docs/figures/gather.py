"""Run the full-day, space-only showcase query and record everything the figures and evidence need.

Usage: python docs/figures/gather.py --repo PATH_TO_331_GRANULE_COLLECTION --cache CACHE_DIR
Needs Earthdata Login (the query and the oracle read source chunks from PO.DAAC).
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import zarr

from virtual_swath_index import schemes
from virtual_swath_index.collection import ARR, _plan_collection_query, run_collection_query
from virtual_swath_index.covers import ChunkCovers
from virtual_swath_index.demo.cli import edl_token
from virtual_swath_index.demo.store import open_repo
from virtual_swath_index.query import fetched_bytes, fill_values, read_geolocation

# Counter-clockwise convex ring off Santa Barbara, California (latitude, longitude).
REGION_LAT = [32.0, 32.0, 36.0, 36.0]
REGION_LON = [-124.0, -119.0, -119.0, -124.0]
BIGHT_LAT = [34.5, 34.4, 34.35, 34.2, 34.05, 33.9, 33.7, 33.6, 33.15, 32.65, 31.9, 31.9, 33.2, 34.5]
BIGHT_LON = [-120.55, -120.0, -119.7, -119.3, -118.85, -118.6, -118.4, -118.1, -117.6, -117.2, -117.4, -121.5, -120.7, -121.5]
# Counter-clockwise non-convex ring along the North American west coast from Baja California to
# Vancouver Island, about 300 km wide, with a notch cut into its offshore edge off Oregon so the
# polygon is not convex. Spans several MODIS-Aqua swaths; queried with a daytime window only.
COAST_LAT = [27.0, 30.0, 32.5, 34.4, 36.5, 38.5, 40.5, 42.5, 44.5, 46.5, 48.5, 50.0,
             50.0, 48.0, 46.0, 44.5, 43.0, 42.0, 40.0, 37.5, 35.0, 32.5, 30.0, 27.0]
COAST_LON = [-112.5, -115.5, -117.0, -119.0, -121.5, -122.5, -124.0, -124.3, -124.0, -124.0, -124.7, -126.0,
             -130.0, -129.0, -128.0, -125.5, -125.0, -127.5, -127.5, -126.5, -124.5, -121.5, -119.0, -116.0]
# 2024-06-15 daytime passes over the west coast of North America, UTC.
COAST_WINDOW = ("2024-06-15T19:00:00Z", "2024-06-15T23:30:00Z")
REGION_LEVEL, PIXEL_LEVEL = 12, 13
SHORT_NAME = "MODIS_A-JPL-L2P-v2019.0"
DAY = ("2024-06-15T00:00:00Z", "2024-06-15T23:59:59Z")
NAMES = (ARR, "sst_dtime", "lat", "lon", "quality_level")


def unit(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def in_spherical_polygon(lat, lon, ring_lat=REGION_LAT, ring_lon=REGION_LON):
    """Membership in a spherical polygon with great-circle edges, without DGGS."""
    ring = unit(np.asarray(ring_lat), np.asarray(ring_lon))
    center = ring.sum(axis=0)
    center /= np.linalg.norm(center)
    axis = np.eye(3)[np.argmin(np.abs(center))]
    east = np.cross(axis, center)
    east /= np.linalg.norm(east)
    north = np.cross(center, east)
    ring_scale = ring @ center
    if np.any(ring_scale <= 0):
        raise ValueError("polygon vertices must be in the projection hemisphere")
    rx, ry = (ring @ east) / ring_scale, (ring @ north) / ring_scale
    points = unit(lat, lon)
    scale = points @ center
    valid = scale > 0
    x = np.divide(points @ east, scale, out=np.zeros_like(scale), where=valid)
    y = np.divide(points @ north, scale, out=np.zeros_like(scale), where=valid)
    inside = np.zeros(scale.shape, dtype=bool)
    boundary = np.zeros(scale.shape, dtype=bool)
    for x1, y1, x2, y2 in zip(rx, ry, np.roll(rx, -1), np.roll(ry, -1), strict=True):
        dx, dy = x2 - x1, y2 - y1
        boundary |= (np.abs(dx * (y - y1) - dy * (x - x1)) <= 1e-14) & (
            (x >= min(x1, x2) - 1e-14) & (x <= max(x1, x2) + 1e-14)
            & (y >= min(y1, y2) - 1e-14) & (y <= max(y1, y2) + 1e-14)
        )
        if dy != 0:
            inside ^= ((y1 > y) != (y2 > y)) & (x < dx * (y - y1) / dy + x1)
    return (inside | boundary) & valid


def oracle(group, ring_lat=REGION_LAT, ring_lon=REGION_LON):
    """Read a whole granule and count valid observations inside the exact polygon."""
    lat, lon = read_geolocation(group["lat"]), read_geolocation(group["lon"])
    sst, dtime = np.asarray(group[ARR][0]), np.asarray(group["sst_dtime"][0])
    ok = np.isfinite(lat) & np.isfinite(lon)
    for arr, values in ((group[ARR], sst), (group["sst_dtime"], dtime)):
        for fill in fill_values(arr):
            ok &= values != fill
    inside = np.zeros(lat.shape, dtype=bool)
    inside[ok] = in_spherical_polygon(lat[ok], lon[ok], ring_lat, ring_lon)
    return lat, lon, inside


def cmr_granules():
    """NASA CMR's own polygon search for the same ring and day: an independent granule-level reference."""
    ring = list(zip(REGION_LON, REGION_LAT)) + [(REGION_LON[0], REGION_LAT[0])]
    query = urllib.parse.urlencode({
        "short_name": SHORT_NAME, "temporal": ",".join(DAY), "page_size": 500,
        "polygon": ",".join(f"{lon},{lat}" for lon, lat in ring),
    })
    with urllib.request.urlopen(f"https://cmr.earthdata.nasa.gov/search/granules.json?{query}", timeout=60) as r:
        entries = json.load(r)["feed"]["entry"]
    return sorted(e.get("producer_granule_id", e["title"]) for e in entries)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--region", choices=("rectangle", "bight", "coast"), default="rectangle")
    args = ap.parse_args()
    region_lat, region_lon = {"rectangle": (REGION_LAT, REGION_LON), "bight": (BIGHT_LAT, BIGHT_LON),
                              "coast": (COAST_LAT, COAST_LON)}[args.region]
    start, end = COAST_WINDOW if args.region == "coast" else (None, None)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    stare = schemes.get("stare")
    root = zarr.open_group(open_repo(args.repo, token=edl_token()).readonly_session("main").store, mode="r")

    t0 = time.perf_counter()
    plan = _plan_collection_query(root, region_lat, region_lon, scheme=stare, region_level=REGION_LEVEL,
                                  start=start, end=end)
    plan_seconds = time.perf_counter() - t0
    result = run_collection_query(root, region_lat, region_lon, scheme=stare, region_level=REGION_LEVEL,
                                  pixel_level=PIXEL_LEVEL, decode=True, start=start, end=end)

    index = root["collection/index"]
    ids = np.asarray(index["granule_id"][:]).astype(str)
    paths = np.asarray(index["group_path"][:]).astype(str)
    candidates = sorted(plan.chunk_masks)

    # Stored bytes of the whole day (every chunk of every array), from manifest lengths only.
    total_bytes = dict.fromkeys(NAMES, 0)
    n_chunks_total = 0
    for path in paths:
        group = root[str(path)]
        n_chunks_total += int(np.prod(group[ARR].cdata_shape))
        for name in NAMES:
            if name in group:
                total_bytes[name] += fetched_bytes(group[name], np.ones(group[name].cdata_shape, dtype=bool))

    returned = set(zip(result.producer_granule_id.tolist(), result.source_i.tolist(), result.source_j.tolist()))
    expected, missed, per_granule, outlines = 0, 0, {}, {}
    for gid in candidates:
        group = root[str(paths[ids == gid][0])]
        lat, lon, inside = oracle(group, region_lat, region_lon)
        ii, jj = np.nonzero(inside)
        n_missed = sum((gid, int(i), int(j)) not in returned for i, j in zip(ii, jj))
        per_granule[gid] = {"exact_polygon": int(inside.sum()), "missed": int(n_missed),
                            "returned": int((result.producer_granule_id == gid).sum())}
        expected += int(inside.sum())
        missed += n_missed
        covers = ChunkCovers.open(group, ARR)
        for k in range(covers.meta.n_chunks()):
            sl = covers.meta.chunk_slice(k)
            la, lo = lat[sl], lon[sl]
            edge = lambda a: np.concatenate((a[0, :], a[1:, -1], a[-1, -2::-1], a[-2:0:-1, 0]))
            outlines[f"{gid}|{k}"] = np.stack((edge(la), edge(lo)))

    if missed:
        raise RuntimeError(f"exact polygon oracle found {missed} missing observations")
    cmr = cmr_granules() if args.region == "rectangle" else None
    # Chunks of the granules whose covers were actually intersected: the denominator that shows
    # what the per-chunk covers prune beyond the granule-level summary.
    n_chunks_in_candidates = int(sum(mask.size for mask in plan.chunk_masks.values()))
    summary = {
        "region_lat": region_lat, "region_lon": region_lon, "region_level": REGION_LEVEL,
        "pixel_level": PIXEL_LEVEL, "day": DAY, "time_window": [start, end],
        "n_granules": int(ids.size), "n_chunks_total": n_chunks_total,
        "n_granules_considered": plan.n_granules_considered,
        "n_granules_covers_intersected": len(plan.chunk_masks),
        "n_chunks_in_intersected_granules": n_chunks_in_candidates,
        "n_granules_candidate": len(candidates), "n_chunks_selected": result.n_chunks_selected,
        "selected_chunks": sorted({f"{c.granule_id}|{c.chunk_index}" for c in plan.chunks}),
        "plan_seconds": plan_seconds, "query_seconds": result.query_seconds,
        "observations_returned": result.n_observations, "exact_polygon_expected": expected,
        "exact_polygon_missed": missed, "per_granule": per_granule,
        "selected_stored_bytes": {k: int(v) for k, v in result.stored_bytes_by_array.items()},
        "total_stored_bytes": total_bytes, "decoded_overfetch": result.decoded_overfetch,
        "cmr_granules": cmr, "cmr_not_candidate": sorted(set(cmr) - set(candidates)) if cmr is not None else None,
        "candidate_not_cmr": sorted(set(candidates) - set(cmr)) if cmr is not None else None,
    }
    suffix = {"rectangle": "", "bight": "-bight", "coast": "-coast"}[args.region]
    (cache / f"summary{suffix}.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(
        cache / f"observations{suffix}.npz", lat=result.lat, lon=result.lon, sst=result.sea_surface_temperature,
        granule=result.producer_granule_id, quality=result.quality_level, time_ns=result.observation_time_ns,
        **{f"outline|{k}": v for k, v in outlines.items()},
    )
    print(json.dumps({k: v for k, v in summary.items() if k not in ("cmr_granules",)}, indent=1))


if __name__ == "__main__":
    main()
