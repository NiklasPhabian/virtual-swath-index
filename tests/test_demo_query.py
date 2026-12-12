import datetime as dt
import json
import os
import subprocess
import sys

import icechunk
import numpy as np
import pytest
import zarr

from virtual_swath_index import query as q
from virtual_swath_index.convention import ConventionError
from virtual_swath_index.covers import ChunkCovers
from virtual_swath_index.demo import cli
from virtual_swath_index.demo import query as demo_query
from virtual_swath_index.demo import store as demo_store

ARR = "sea_surface_temperature"
# A corner ring, not the swath's centre: native_store's domain (~0.24 x 0.31 deg) is small enough that a
# centred ring falls inside a single region-level-10/11 cell and matches every chunk; a corner ring leaves
# the far chunks out of the region cells, giving the partial selection the assertions below require.
RING_LAT = np.array([30.00, 30.00, 30.02, 30.02])
RING_LON = np.array([-120.0, -119.98, -119.98, -120.0])


def _unit_sphere_points(lat, lon):
    lat_rad = np.deg2rad(np.asarray(lat, dtype=np.float64))
    lon_rad = np.deg2rad(np.asarray(lon, dtype=np.float64))
    return np.stack(
        (
            np.cos(lat_rad) * np.cos(lon_rad),
            np.cos(lat_rad) * np.sin(lon_rad),
            np.sin(lat_rad),
        ),
        axis=-1,
    )


def _inside_spherical_convex_polygon(lat, lon, ring_lat, ring_lon):
    vertices = _unit_sphere_points(ring_lat, ring_lon)
    edge_normals = np.cross(vertices, np.roll(vertices, -1, axis=0))
    orientation = np.sign(edge_normals @ vertices.sum(axis=0))
    points = _unit_sphere_points(lat, lon)
    return np.all((points @ edge_normals.T) * orientation >= 0.0, axis=-1)


def _inside_spherical_polygon(lat, lon, ring_lat, ring_lon):
    vertices = _unit_sphere_points(ring_lat, ring_lon)
    center = vertices.sum(axis=0)
    center /= np.linalg.norm(center)
    east = np.cross([0.0, 0.0, 1.0], center)
    east /= np.linalg.norm(east)
    north = np.cross(center, east)

    def project(points):
        scale = points @ center
        valid = scale > 0
        return (np.divide(points @ east, scale, out=np.zeros_like(scale), where=valid),
                np.divide(points @ north, scale, out=np.zeros_like(scale), where=valid), valid)

    x, y, valid = project(_unit_sphere_points(lat, lon))
    ring_x, ring_y, ring_valid = project(vertices)
    assert ring_valid.all()
    inside = np.zeros(np.shape(x), dtype=bool)
    for x1, y1, x2, y2 in zip(ring_x, ring_y, np.roll(ring_x, -1), np.roll(ring_y, -1), strict=True):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return inside & valid


def _nonconvex_query_regions():
    lat = np.array([30.00, 30.00, 30.08, 30.08, 30.20, 30.20])
    lon = np.array([-120.00, -119.75, -119.75, -119.93, -119.93, -120.00])
    angle = np.arange(10) * (2 * np.pi / 10)
    radius = np.where(np.arange(10) % 2 == 0, 0.1, 0.04)
    return [
        (lat, lon),
        (30.12 + radius * np.sin(angle), -119.84 + radius * np.cos(angle)),
    ]


def test_showcase_oracle_handles_concavity_orientation_and_boundary():
    from docs.figures.gather import in_spherical_polygon

    lat = np.array([0.0, 0.0, 1.0, 1.0, 3.0, 3.0])
    lon = np.array([0.0, 4.0, 4.0, 1.0, 1.0, 0.0])
    points_lat = np.array([0.5, 0.5, 2.0, 2.0, 0.0, 0.5])
    points_lon = np.array([0.5, 3.0, 0.5, 2.0, 0.0, 180.0])
    expected = [True, True, True, False, True, False]
    np.testing.assert_array_equal(in_spherical_polygon(points_lat, points_lon, lat, lon), expected)
    np.testing.assert_array_equal(in_spherical_polygon(points_lat, points_lon, lat[::-1], lon[::-1]), expected)
    np.testing.assert_array_equal(
        in_spherical_polygon(np.array([34.42110824584961, 34.42110824584961]),
                             np.array([-124.0, -124.000001])),
        [True, False],
    )


def test_showcase_granule_oracle_uses_the_requested_polygon():
    from docs.figures.gather import oracle

    root = zarr.group()
    lat, lon = np.meshgrid(np.linspace(30.01, 30.19, 20), np.linspace(-119.99, -119.76, 20), indexing="ij")
    root.create_array("lat", data=lat)
    root.create_array("lon", data=lon)
    root.create_array(ARR, data=np.ones((1, *lat.shape), dtype=np.int16))
    root.create_array("sst_dtime", data=np.zeros((1, *lat.shape), dtype=np.int16))
    ring_lat, ring_lon = _nonconvex_query_regions()[0]
    _, _, inside = oracle(root, ring_lat, ring_lon)
    expected = _inside_spherical_polygon(lat, lon, ring_lat, ring_lon)
    assert expected.any() and (~expected).any()
    np.testing.assert_array_equal(inside, expected)


def test_showcase_coastline_region_has_an_offshore_notch():
    from docs.figures.gather import BIGHT_LAT, BIGHT_LON, in_spherical_polygon

    lat = np.array([33.2, 33.2])
    lon = np.array([-121.3, -120.5])
    np.testing.assert_array_equal(in_spherical_polygon(lat, lon, BIGHT_LAT, BIGHT_LON), [False, True])


@pytest.fixture(params=["native_store", "native_store_l2p"])
def covered_root(request, stare):
    repo, _ = request.getfixturevalue(request.param)
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    # level=8/dilation_level=11 (used elsewhere for this fixture) dilates each chunk hull by ~half a
    # degree, bigger than the whole swath, so every chunk cover matches any region regardless of level;
    # a finer build level and lighter dilation are needed for the partial-selection assertions below.
    demo_store.add_covers(root, scheme=stare, level=12, dilation_level=14, arrays=(ARR,))
    session.commit("covers")
    return repo, zarr.open_group(repo.readonly_session("main").store, mode="r")


# (12, 10): nested STARE cells make the post-filter level choice
# observationally *irrelevant* whenever pixel_level >= region_level (a pixel's finer-level cell always
# has a unique region_level ancestor, so testing at pixel_level or at region_level agrees exactly) --
# confirmed by sweeping many ring placements with no divergence. The max/min choice only matters when
# pixel_level < region_level (a coarser pixel footprint can spuriously straddle a finer region cell), so
# this ordering is needed to make the `min` mutation observably wrong.
@pytest.mark.parametrize(("region_level", "pixel_level"), [(11, 11), (12, 10)])
def test_run_query_has_no_false_negatives_and_consistent_counts(covered_root, stare, region_level, pixel_level):
    _, root = covered_root
    rep = demo_query.run_query(root, ARR, RING_LAT, RING_LON, scheme=stare, region_level=region_level,
                               pixel_level=pixel_level)
    assert rep.false_negatives == 0
    assert 0 < rep.n_chunks_selected < rep.n_chunks_total == 12
    covers = ChunkCovers.open(root, ARR)
    region = stare.region_cover(RING_LAT, RING_LON, region_level)
    mask = covers.intersecting(region, stare)
    assert rep.n_chunks_selected == int(mask.sum())
    np.testing.assert_array_equal(rep.chunk_mask, mask)
    lat_all, lon_all = root["lat"][:], root["lon"][:]
    expected_kept = q.pixels_in_region(lat_all, lon_all, region, scheme=stare, level=max(region_level, pixel_level))
    assert rep.pixels_kept == int(expected_kept.sum())
    assert rep.bytes_fetched == sum(q.fetched_bytes(root[n], mask.reshape(root[n].cdata_shape)) for n in (ARR, "lat", "lon")) > 0
    assert 0 < rep.pixels_kept <= rep.pixels_fetched
    assert rep.bytes_kept == rep.pixels_kept * root[ARR].dtype.itemsize
    assert rep.bytes_decoded == rep.pixels_fetched * root[ARR].dtype.itemsize
    assert rep.overfetch == rep.bytes_decoded / rep.bytes_kept >= 1.0
    assert rep.query_seconds >= 0.0


@pytest.mark.parametrize(("region_lat", "region_lon"), _nonconvex_query_regions(), ids=["l-shape", "star"])
def test_run_query_nonconvex_regions_keep_exact_polygon_pixels(covered_root, stare, region_lat, region_lon):
    _, root = covered_root
    result = demo_query.run_query(root, ARR, region_lat, region_lon, scheme=stare, region_level=12, pixel_level=13)
    lat, lon = root["lat"][:], root["lon"][:]
    exact = _inside_spherical_polygon(lat, lon, region_lat, region_lon)
    region = stare.query_cover(region_lat, region_lon, 12)
    matches = q.pixels_in_region(lat, lon, region, scheme=stare, level=13)
    covers = ChunkCovers.open(root, ARR)
    selected = np.zeros(lat.shape, dtype=bool)
    for k in np.flatnonzero(result.chunk_mask.ravel()):
        selected[covers.meta.chunk_slice(int(k))] = True
    assert exact.any()
    assert matches[exact].all()
    assert selected[exact].all()
    assert result.false_negatives == 0


def test_overfetch_is_at_least_one_for_highly_compressible_data(native_store_constant, stare):
    repo, _ = native_store_constant
    session = repo.writable_session("main")
    demo_store.add_covers(zarr.open_group(session.store, mode="r+"), scheme=stare, level=12, dilation_level=14,
                          arrays=(ARR,))
    session.commit("covers")
    root = zarr.open_group(repo.readonly_session("main").store, mode="r")
    rep = demo_query.run_query(root, ARR, RING_LAT, RING_LON, scheme=stare, region_level=11, pixel_level=11)
    itemsize = root[ARR].dtype.itemsize
    assert 0 < rep.pixels_kept <= rep.pixels_fetched
    assert rep.bytes_decoded == rep.pixels_fetched * itemsize
    assert rep.overfetch == rep.bytes_decoded / rep.bytes_kept >= 1.0
    # the fixture is only a valid probe if stored data bytes fall below the kept decoded bytes
    region = stare.region_cover(RING_LAT, RING_LON, 11)
    mask = ChunkCovers.open(root, ARR).intersecting(region, stare)
    assert 0 < q.fetched_bytes(root[ARR], mask) < rep.bytes_kept


@pytest.mark.parametrize("fill_attribute", [-999.0, "AAAAAAA4j8A="])
def test_fill_valued_geolocation_is_excluded_from_build_and_query(native_store, stare, fill_attribute):
    repo, _ = native_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    for name in ("lat", "lon"):
        root[name].attrs["_FillValue"] = fill_attribute
        root[name][0, 0] = -999.0
        root[name][1, 1] = -999.0
    covers, _ = demo_store.add_covers(root, scheme=stare, level=12, dilation_level=14, arrays=(ARR,))
    mask = np.ones(covers.meta.chunks_per_axis(), dtype=bool)
    selected = q.read_chunks(root, covers.meta, mask, ("lat", "lon"))
    assert np.isnan(selected["lat"][0, 0])
    assert np.isnan(selected["lon"][1, 1])
    report = demo_query.run_query(root, ARR, RING_LAT, RING_LON, scheme=stare, region_level=11, pixel_level=11)
    assert report.false_negatives == 0
    assert report.pixels_kept > 0


def test_read_chunks_preserves_zero_geolocation_without_missing_value_attribute(covered_root):
    repo, _ = covered_root
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    root["lat"][0, 0] = 0.0
    meta = ChunkCovers.open(root, ARR).meta
    result = q.read_chunks(root, meta, np.ones(meta.chunks_per_axis(), dtype=bool), ("lat",))
    assert result["lat"][0, 0] == 0.0


def _poison_covers(repo, stare) -> None:
    """Write covers over `repo`'s main branch, then replace every chunk's cover with a span the region
    can never meet, so the region query must report false negatives.

    Shared by the broken-covers and CLI exit-code tests, which reuse the
    exact same poisoning without re-deriving it.
    """
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    covers, _ = demo_store.add_covers(root, scheme=stare, level=8, dilation_level=11, arrays=(ARR,))
    # Replace every chunk's cover with a span that cannot meet the region: keep CSR row-pointer shape,
    # poison values. The poisoned spans stay sorted/disjoint/non-adjacent (stride 4, width 1) so
    # `ChunkCovers.open` validation passes, but a single level-8 region trixel can never land on them.
    g = root["dggs_chunk_covers/g0"]
    poisoned = np.repeat(np.array([[1, 1]], dtype=np.uint64), covers.ranges.shape[0], axis=0) \
        + np.arange(covers.ranges.shape[0], dtype=np.uint64)[:, None] * np.uint64(4)
    g["ranges"][:] = poisoned
    # `extent`/`block_extents` must equal the coalesced union of the (now disjoint, non-merging)
    # poisoned ranges, which has as many rows as `ranges` itself -- a different row count than the
    # original (coalesced) extent, so this needs `create_array(..., overwrite=True)` rather than `[:] =`.
    coalesced = poisoned  # already sorted/disjoint/non-adjacent: coalescing changes nothing
    for name in ("extent", "block_extents"):
        z = g.create_array(name, shape=coalesced.shape, chunks=coalesced.shape, dtype=np.uint64, overwrite=True)
        z[:] = coalesced
    g["block_extent_offsets"][:] = np.array([0, coalesced.shape[0]], dtype=np.int64)
    session.commit("broken covers")


def test_run_query_reports_false_negatives_when_covers_are_broken(native_store, stare):
    repo, _ = native_store
    _poison_covers(repo, stare)
    ro = zarr.open_group(repo.readonly_session("main").store, mode="r")
    rep = demo_query.run_query(ro, ARR, RING_LAT, RING_LON, scheme=stare, region_level=11, pixel_level=11)
    assert rep.false_negatives > 0
    assert rep.n_chunks_selected == 0 and rep.bytes_fetched == 0 and rep.overfetch == float("inf")


def test_format_query_report_mentions_every_number():
    rep = demo_query.QueryReport(n_chunks_total=12, n_chunks_selected=3, bytes_fetched=600, bytes_kept=200,
                                 bytes_decoded=1200, pixels_fetched=300, pixels_kept=100, false_negatives=0, query_seconds=0.5)
    text = "\n".join(demo_query.format_query_report(rep))
    for token in ("3/12", "600", "1200", "200", "6.00", "100", "300", "false negatives: 0"):
        assert token in text, token


def _write_collection_granule(root, granule_id, lat, lon, sst, dtime, *, reference_ns,
                              granule_time_bounds, stare):
    group = root.create_group(f"granules/{granule_id}")
    group.create_array("lat", data=np.asarray(lat, dtype=np.float32), chunks=lat.shape)
    group.create_array("lon", data=np.asarray(lon, dtype=np.float32), chunks=lon.shape)
    shape = (1, *lat.shape)
    group.create_array(ARR, data=np.asarray(sst, dtype=np.int16).reshape(shape),
                       chunks=(1, *lat.shape), overwrite=True)
    dtime_array = group.create_array(
        "sst_dtime", data=np.asarray(dtime, dtype=np.int16).reshape(shape),
        chunks=(1, *lat.shape),
    )
    dtime_array.attrs["units"] = "seconds"
    dtime_array.attrs["_FillValue"] = -32768
    sst_array = group[ARR]
    sst_array.attrs["_FillValue"] = -32768
    sst_array.attrs["scale_factor"] = 0.5
    sst_array.attrs["add_offset"] = 0.0
    group.attrs["reference_time_ns"] = int(reference_ns)
    covers, _ = demo_store.add_covers(
        group, scheme=stare, level=11, dilation_level=13,
        arrays=(ARR, "sst_dtime"),
    )
    bounds = np.empty((covers.meta.n_chunks(), 2), dtype=np.int64)
    for k in range(covers.meta.n_chunks()):
        raw = np.asarray(dtime_array[covers.meta.full_chunk_slice(k)])
        valid = np.isfinite(raw) & (raw != -32768)
        if valid.any():
            ns = np.rint(raw[valid].astype(np.float64) * 1_000_000_000)
            bounds[k] = (reference_ns + int(ns.min()), reference_ns + int(ns.max()))
        else:
            bounds[k] = (np.iinfo(np.int64).max, np.iinfo(np.int64).min)
    cover_group = group["dggs_chunk_covers/g0"]
    cover_group.create_array("time_bounds_ns", data=bounds, chunks=bounds.shape, overwrite=True)
    return granule_time_bounds


def _write_index_spans(root, index, ids):
    extents = [ChunkCovers.open(root[f"granules/{name}"], ARR).extent for name in ids]
    offsets = np.concatenate(([0], np.cumsum([len(extent) for extent in extents]))).astype(np.int64)
    flat = np.concatenate(extents, axis=0)
    index.create_array("granule_span_offsets", data=offsets, chunks=offsets.shape)
    index.create_array("granule_spans", data=flat, chunks=(max(1, len(flat)), 2))


@pytest.fixture
def built_pruning_collection(tmp_path, stare):
    return _build_pruning_collection(tmp_path, stare)


def _build_pruning_collection(tmp_path, scheme):
    import xarray as xr
    import virtualizarr  # noqa: F401
    from virtual_swath_index.demo.inputs import GranuleRef

    names = ("near", "far", "late")
    datasets = {}
    for name in names:
        lat0, lon0 = (45.0, 10.0) if name == "far" else (30.1 if name == "late" else 30.0, -120.0)
        lat = np.broadcast_to(np.linspace(lat0, lat0 + 0.1, 40)[:, None], (40, 30)).copy()
        lon = np.broadcast_to(np.linspace(lon0, lon0 + 0.1, 30)[None, :], (40, 30)).copy()
        dtime = np.full((1, 40, 30), 5, dtype=np.int16)
        dtime[:, :, 15:] = 100
        ds = xr.Dataset(
            {
                ARR: (("time", "nj", "ni"), np.full((1, 40, 30), 290, dtype=np.int16)),
                "sst_dtime": (("time", "nj", "ni"), dtime, {"units": "seconds", "_FillValue": -32768}),
                "lat": (("nj", "ni"), lat),
                "lon": (("nj", "ni"), lon),
            },
            coords={"time": [np.datetime64("2024-06-15T00:10:00" if name == "late"
                                          else "2024-06-15T00:00:00", "ns")]},
        )
        for variable in (ARR, "sst_dtime"):
            ds[variable].encoding["chunks"] = (1, 20, 15)
        for variable in ("lat", "lon"):
            ds[variable].encoding["chunks"] = (20, 15)
        datasets[name] = ds
    refs = [GranuleRef(short_name="test", name=name, https_url=f"https://example.test/{name}.nc",
                       s3_url=None, size=None) for name in names]
    path = tmp_path / "built-collection"
    with pytest.warns(UserWarning, match="entirely non-virtual"):
        demo_store.build_collection_store(path, refs, open_fn=lambda ref: datasets[ref.name],
                                          scheme=scheme, level=12, dilation_level=14)
    root = zarr.open_group(demo_store.open_repo(path).readonly_session("main").store, mode="r")
    return root, datasets


def test_showcase_bight_run_preserves_rectangle_cache(tmp_path, built_pruning_collection, monkeypatch):
    from docs.figures import gather

    cache = tmp_path / "figure-cache"
    cache.mkdir()
    (cache / "summary.json").write_text("rectangle summary")
    (cache / "observations.npz").write_bytes(b"rectangle observations")
    ring_lat, ring_lon = _nonconvex_query_regions()[0]
    monkeypatch.setattr(gather, "BIGHT_LAT", ring_lat.tolist())
    monkeypatch.setattr(gather, "BIGHT_LON", ring_lon.tolist())
    monkeypatch.setattr(gather, "edl_token", lambda: None)
    monkeypatch.setattr(
        sys, "argv",
        ["gather.py", "--repo", str(tmp_path / "built-collection"), "--cache", str(cache), "--region", "bight"],
    )
    gather.main()
    summary = json.loads((cache / "summary-bight.json").read_text())
    assert summary["region_lat"] == ring_lat.tolist()
    assert summary["exact_polygon_expected"] > 0
    assert summary["exact_polygon_missed"] == 0
    assert summary["cmr_granules"] is None
    assert (cache / "observations-bight.npz").exists()
    assert (cache / "summary.json").read_text() == "rectangle summary"
    assert (cache / "observations.npz").read_bytes() == b"rectangle observations"


def test_showcase_refuses_to_write_results_with_missing_observations(tmp_path, built_pruning_collection, monkeypatch):
    from dataclasses import replace
    from docs.figures import gather

    cache = tmp_path / "figure-cache"
    cache.mkdir()
    ring_lat, ring_lon = _nonconvex_query_regions()[0]
    original_query = gather.run_collection_query

    def omit_observations(*args, **kwargs):
        result = original_query(*args, **kwargs)
        return replace(result, producer_granule_id=result.producer_granule_id[:0],
                       source_i=result.source_i[:0], source_j=result.source_j[:0])

    monkeypatch.setattr(gather, "BIGHT_LAT", ring_lat.tolist())
    monkeypatch.setattr(gather, "BIGHT_LON", ring_lon.tolist())
    monkeypatch.setattr(gather, "edl_token", lambda: None)
    monkeypatch.setattr(gather, "run_collection_query", omit_observations)
    monkeypatch.setattr(
        sys, "argv",
        ["gather.py", "--repo", str(tmp_path / "built-collection"), "--cache", str(cache), "--region", "bight"],
    )
    with pytest.raises(RuntimeError, match="missing observations"):
        gather.main()
    assert not (cache / "summary-bight.json").exists()
    assert not (cache / "observations-bight.npz").exists()


def test_built_collection_prunes_each_stage_and_preserves_spherical_observations(built_pruning_collection, stare):
    root, datasets = built_pruning_collection
    region_lat = np.array([29.9, 29.9, 30.3, 30.3])
    region_lon = np.array([-120.1, -119.8, -119.8, -120.1])
    start = int(np.datetime64("2024-06-15T00:00:00", "ns").astype(np.int64))
    for end_seconds, expected_count, granules, total, selected in (
        (10, 600, 1, 4, 2),
        (610, 1800, 2, 8, 6),
    ):
        end = start + end_seconds * 1_000_000_000
        expected = set()
        for name, ds in datasets.items():
            lat, lon = ds["lat"].values, ds["lon"].values
            times = ds["time"].values[0].astype("datetime64[ns]").astype(np.int64) + (
                ds["sst_dtime"].values[0].astype(np.int64) * 1_000_000_000
            )
            inside = _inside_spherical_convex_polygon(lat, lon, region_lat, region_lon)
            for i, j in np.argwhere(inside & (times >= start) & (times <= end)):
                expected.add((name, int(i), int(j), int(ds[ARR].values[0, i, j]), int(times[i, j])))
        result = q.run_collection_query(
            root, region_lat, region_lon, start=start, end=end,
            scheme=stare, region_level=12, pixel_level=13,
        )
        observed = set(zip(result.producer_granule_id.tolist(), result.source_i.tolist(),
                           result.source_j.tolist(), result.sst_raw.astype(np.int64).tolist(),
                           result.observation_time_ns.tolist(), strict=True))
        assert len(expected) == expected_count
        assert observed == expected
        assert result.n_granules_considered == granules
        assert result.n_chunks_total == total
        assert result.n_chunks_selected == selected


def _small_nonconvex_regions():
    angle = np.arange(10) * (2 * np.pi / 10)
    radius = np.where(np.arange(10) % 2 == 0, 0.02, 0.008)
    return [
        (np.array([30.00, 30.00, 30.01, 30.01, 30.03, 30.03]),
         np.array([-120.00, -119.97, -119.97, -119.985, -119.985, -120.00])),
        (30.015 + radius * np.sin(angle), -119.985 + radius * np.cos(angle)),
    ]


@pytest.mark.parametrize("region", [0, 1], ids=["concave-L", "star"])
def test_s2_collection_query_selects_chunks_without_missing_exact_polygon_pixels(tmp_path, region):
    pytest.importorskip("s2geometry")
    from virtual_swath_index import schemes

    s2 = schemes.get("s2")
    root, datasets = _build_pruning_collection(tmp_path, s2)
    lat, lon = _small_nonconvex_regions()[region]
    result = q.run_collection_query(root, lat, lon, scheme=s2, region_level=12, pixel_level=13)
    observed = set(zip(result.producer_granule_id.tolist(), result.source_i.tolist(), result.source_j.tolist()))
    expected = set()
    for name, ds in datasets.items():
        inside = _inside_spherical_polygon(ds["lat"].values, ds["lon"].values, lat, lon)
        for i, j in np.argwhere(inside):
            expected.add((name, int(i), int(j)))
    assert expected and not (expected - observed)
    assert "far" not in {name for name, _, _ in observed}
    selected = sum(int(mask.sum()) for mask in result.chunk_masks.values())
    assert 0 < selected < result.n_chunks_total
    reopened = zarr.open_group(demo_store.open_repo(tmp_path / "built-collection").readonly_session("main").store,
                               mode="r")
    pytest.importorskip("ruststare")
    with pytest.raises(ConventionError):
        q.run_collection_query(reopened, lat, lon, scheme=schemes.get("stare"), region_level=12, pixel_level=13)


def test_nonconvex_collection_query_and_lazy_subset_preserve_oracle_pixels(built_pruning_collection, stare):
    from virtual_swath_index.xarray import open_collection

    root, datasets = built_pruning_collection
    lat, lon = _nonconvex_query_regions()[0]
    kwargs = dict(region_level=12, pixel_level=13)
    eager = q.run_collection_query(root, lat, lon, scheme=stare, **kwargs)
    lazy = open_collection(root, scheme=stare).subset(lat, lon, **kwargs).compute()
    keep = lazy["matches"].values
    np.testing.assert_array_equal(lazy["producer_granule_id"].values[keep], eager.producer_granule_id)
    np.testing.assert_array_equal(lazy["source_i"].values[keep], eager.source_i)
    np.testing.assert_array_equal(lazy["source_j"].values[keep], eager.source_j)
    observed = set(zip(eager.producer_granule_id.tolist(), eager.source_i.tolist(), eager.source_j.tolist()))
    expected = set()
    for name, ds in datasets.items():
        inside = _inside_spherical_polygon(ds["lat"].values, ds["lon"].values, lat, lon)
        for i, j in np.argwhere(inside):
            expected.add((name, int(i), int(j)))
            assert eager.chunk_masks[name][0, i // 20, j // 15]
    assert expected
    assert {name for name, _, _ in expected} == {"near", "late"}
    assert expected <= observed


@pytest.mark.parametrize("window, expected_granules", [
    ({}, {"near", "late"}),
    ({"start": "2024-06-15T00:10:00", "end": "2024-06-15T00:12:00"}, {"late"}),
])
def test_fast_query_preserves_spherical_polygon_oracle(
        built_pruning_collection, tmp_path, stare, window, expected_granules):
    _, datasets = built_pruning_collection
    _, handle = _handle_for(tmp_path, stare)
    lat, lon = _nonconvex_query_regions()[0]
    result = q.run_collection_query(handle.root, lat, lon, scheme=stare, region_level=12, pixel_level=13,
                                    validated_snapshot=handle, **window)
    observed = set(zip(result.producer_granule_id.tolist(), result.source_i.tolist(), result.source_j.tolist()))
    expected = set()
    for name in expected_granules:
        inside = _inside_spherical_polygon(datasets[name]["lat"].values, datasets[name]["lon"].values, lat, lon)
        for i, j in np.argwhere(inside):
            expected.add((name, int(i), int(j)))
            assert result.chunk_masks[name][0, i // 20, j // 15]
    assert expected and expected <= observed
    assert {name for name, _, _ in observed} <= expected_granules
    assert set(result.chunk_masks) == expected_granules


def test_collection_query_reports_selected_stored_bytes(built_pruning_collection, stare):
    from zarr.core.sync import sync

    root, _ = built_pruning_collection
    result = q.run_collection_query(
        root, np.array([29.9, 29.9, 30.3, 30.3]),
        np.array([-120.1, -119.8, -119.8, -120.1]),
        start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
        scheme=stare, region_level=12, pixel_level=13,
    )
    expected = {}
    group = root["granules/near"]
    for name in (ARR, "sst_dtime", "lat", "lon"):
        arr = group[name]
        indices = [(0, 0, 0), (0, 1, 0)] if arr.ndim == 3 else [(0, 0), (1, 0)]
        expected[name] = sum(sync(arr.store.getsize(
            f"{arr.path}/{arr.metadata.chunk_key_encoding.encode_chunk_key(index)}"
        )) for index in indices)
    assert result.stored_bytes_by_array == expected
    assert result.decoded_overfetch == 1.0


def test_collection_query_returns_its_pruned_chunk_masks(built_pruning_collection, stare):
    root, _ = built_pruning_collection
    result = q.run_collection_query(
        root, np.array([29.9, 29.9, 30.3, 30.3]),
        np.array([-120.1, -119.8, -119.8, -120.1]),
        start="2024-06-15T00:00:00", end="2024-06-15T00:10:10",
        scheme=stare, region_level=12, pixel_level=13,
    )
    assert set(result.chunk_masks) == {"near", "late"}
    np.testing.assert_array_equal(result.chunk_masks["near"], [[[True, True], [True, True]]])
    np.testing.assert_array_equal(result.chunk_masks["late"], [[[True, False], [True, False]]])


def test_collection_query_rejects_duplicate_granule_ids(built_pruning_collection, tmp_path, stare):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    root = zarr.open_group(repo.writable_session("main").store, mode="r+")
    root["collection/index/granule_id"][2] = "near"
    with pytest.raises(ConventionError, match="duplicate granule"):
        q.run_collection_query(
            root, np.array([29.9, 29.9, 30.3, 30.3]),
            np.array([-120.1, -119.8, -119.8, -120.1]),
            start="2024-06-15T00:00:00", end="2024-06-15T00:10:10",
            scheme=stare, region_level=12, pixel_level=13,
        )


def test_core_collection_query_never_imports_demo(built_pruning_collection, tmp_path):
    script = """
import sys
import icechunk
import numpy as np
import zarr
from virtual_swath_index.query import run_collection_query
from virtual_swath_index.schemes.stare import StareScheme
repo = icechunk.Repository.open(icechunk.local_filesystem_storage(sys.argv[1]))
root = zarr.open_group(repo.readonly_session("main").store, mode="r")
result = run_collection_query(
    root, np.array([29.9, 29.9, 30.3, 30.3]), np.array([-120.1, -119.8, -119.8, -120.1]),
    start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
    scheme=StareScheme(), region_level=12, pixel_level=13,
)
assert result.n_observations == 600
assert not any(name == "virtual_swath_index.demo" or name.startswith("virtual_swath_index.demo.")
               for name in sys.modules)
"""
    proc = subprocess.run([sys.executable, "-W", "error", "-c", script,
                           str(tmp_path / "built-collection")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_measurement_cache_replays_source_chunks_without_source_reads(built_pruning_collection, monkeypatch):
    from zarr.core.buffer import default_buffer_prototype
    from zarr.core.sync import sync

    from virtual_swath_index.demo.measure import _SourceChunkCache

    root, _ = built_pruning_collection
    source = root["granules/near/lat"]
    mask = np.zeros(source.cdata_shape, dtype=bool)
    mask[0, 0] = True
    key = q.chunk_keys(source, mask)[0]
    cache = _SourceChunkCache(root.store)
    prototype = default_buffer_prototype()
    expected = sync(cache.get(key, prototype)).to_bytes()

    async def forbidden(*args, **kwargs):
        raise AssertionError("replay attempted a source read")

    monkeypatch.setattr(root.store, "get", forbidden)
    cache.replay = True
    assert sync(cache.get(key, prototype)).to_bytes() == expected
    with pytest.raises(RuntimeError, match="not cached"):
        sync(cache.get(f"{key}/missing", prototype))


def test_measurement_cache_getsize_does_not_fetch_source_chunk(built_pruning_collection, monkeypatch):
    from zarr.core.sync import sync

    from virtual_swath_index.demo.measure import _SourceChunkCache

    root, _ = built_pruning_collection
    source = root["granules/near/lat"]
    mask = np.zeros(source.cdata_shape, dtype=bool)
    mask[0, 0] = True
    key = q.chunk_keys(source, mask)[0]
    expected = sync(root.store.getsize(key))

    async def forbidden(*args, **kwargs):
        raise AssertionError("size accounting fetched source bytes")

    monkeypatch.setattr(root.store, "get", forbidden)
    assert sync(_SourceChunkCache(root.store).getsize(key)) == expected


def test_measurement_script_reports_offline_collection_query(built_pruning_collection, tmp_path):
    from zarr.core.sync import sync

    env = dict(os.environ, NETRC="/nonexistent")
    for key in ("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"):
        env.pop(key, None)
    proc = subprocess.run([
        sys.executable, "-W", "error", "-m", "virtual_swath_index.demo.measure",
        "--repo", str(tmp_path / "built-collection"), "--existing",
        "--region", "29.9,-120.1,29.9,-119.8,30.3,-119.8,30.3,-120.1",
        "--start", "2024-06-15T00:00:00Z", "--end", "2024-06-15T00:00:10Z",
    ], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["observations"] == 600
    assert set(result["stored_bytes_by_array"]) == {ARR, "sst_dtime", "lat", "lon"}
    assert result["source_read_seconds"] > 0
    assert result["other_query_seconds"] >= 0
    assert result["source_fetch_seconds"] > 0
    assert result["cached_query_seconds"] > 0
    assert result["cached_source_chunks"] > 0
    assert result["cached_query_observations"] == result["observations"]
    assert result["snapshot_logical_bytes"] > 0
    assert result["collection_granules"] == 3
    root, _ = built_pruning_collection
    expected_index_bytes = sum(
        sync(array.store.getsize(
            f"{array.path}/{array.metadata.chunk_key_encoding.encode_chunk_key(chunk)}"
        ))
        for _, array in root["collection/index"].arrays()
        for chunk in np.ndindex(array.cdata_shape)
    )
    assert result["index_stored_bytes"] == expected_index_bytes
    assert result["build_peak_rss_kib"] is None
    assert result["peak_rss_kib"] > 0


def test_measurement_records_peak_memory_before_query(built_pruning_collection, tmp_path, monkeypatch, capsys):
    from virtual_swath_index.demo import measure

    monkeypatch.setattr(measure.cli, "edl_token", lambda: None)
    monkeypatch.setattr(measure.inputs, "find_demo_collection", lambda: [object()])
    monkeypatch.setattr(measure, "build_collection_store", lambda *args, **kwargs: None)
    peaks = iter([100, 200])
    monkeypatch.setattr(measure, "_peak_rss_kib", lambda: next(peaks))
    assert measure.main([
        "--repo", str(tmp_path / "built-collection"),
        "--region", "29.9,-120.1,29.9,-119.8,30.3,-119.8,30.3,-120.1",
        "--start", "2024-06-15T00:00:00Z", "--end", "2024-06-15T00:00:10Z",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["build_peak_rss_kib"] == 100
    assert result["peak_rss_kib"] == 200


def test_measurement_emits_durable_progress_and_passes_checkpoint(tmp_path, monkeypatch, capsys):
    from virtual_swath_index.demo import measure

    monkeypatch.setattr(measure.cli, "edl_token", lambda: None)
    monkeypatch.setattr(measure.inputs, "find_demo_collection", lambda: [object()])

    def interrupted_build(*args, **kwargs):
        assert kwargs["checkpoint_path"] == tmp_path / "checkpoint"
        kwargs["progress"](12, 100, 10, "g11")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(measure, "build_collection_store", interrupted_build)
    with pytest.raises(RuntimeError, match="interrupted"):
        measure.main(["--repo", str(tmp_path / "collection"), "--checkpoint", str(tmp_path / "checkpoint")])
    output = capsys.readouterr()
    assert output.out == ""
    assert "12/100" in output.err
    assert "10/100" in output.err
    assert "g11" in output.err


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("missing_spans", "granule_spans"),
        ("missing_offsets", "granule_span_offsets"),
        ("nonzero_start", "granule_span_offsets"),
        ("bad_end", "granule_span_offsets"),
        ("inverted_span", "granule_spans"),
    ],
)
def test_version_two_rejects_invalid_granule_spans(built_pruning_collection, stare, defect, message):
    root, _ = built_pruning_collection
    editable = zarr.group()
    index = editable.create_group("collection").create_group("index")
    source = root["collection/index"]
    index.attrs.update(dict(source.attrs))
    for name in ("granule_id", "group_path", "granule_observation_time_bounds_ns",
                 "granule_span_offsets", "granule_spans"):
        if name == "granule_spans" and defect == "missing_spans":
            continue
        if name == "granule_span_offsets" and defect == "missing_offsets":
            continue
        data = source[name][:]
        if name == "granule_span_offsets" and defect == "nonzero_start":
            data[0] = 1
        if name == "granule_span_offsets" and defect == "bad_end":
            data[-1] += 1
        if name == "granule_spans" and defect == "inverted_span":
            data[-1] = [2, 1]
        index.create_array(name, data=data, chunks=data.shape)
    with pytest.raises(ConventionError, match=message):
        q.run_collection_query(
            editable, RING_LAT, RING_LON, start=0, end=0,
            scheme=stare, region_level=11, pixel_level=13,
        )


@pytest.mark.parametrize(("key", "value"), [("scale_factor", 60), ("add_offset", 5)])
def test_query_rejects_packed_time_offsets_in_candidate_granule(
    built_pruning_collection, tmp_path, stare, key, value
):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    root["granules/near/sst_dtime"].attrs[key] = value
    with pytest.raises(ConventionError, match="sst_dtime.*" + key):
        q.run_collection_query(
            root, RING_LAT, RING_LON,
            start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
            scheme=stare, region_level=11, pixel_level=13,
        )


@pytest.mark.parametrize(("key", "value"), [("scale_factor", 60), ("add_offset", 5)])
def test_query_ignores_packed_time_offsets_in_pruned_granule(
    built_pruning_collection, tmp_path, stare, key, value
):
    _, _ = built_pruning_collection
    repo = demo_store.open_repo(tmp_path / "built-collection")
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    root["granules/late/sst_dtime"].attrs[key] = value
    result = q.run_collection_query(
        root, RING_LAT, RING_LON,
        start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
        scheme=stare, region_level=11, pixel_level=13,
    )
    assert result.n_granules_considered >= 1


@pytest.mark.parametrize("granule", ["near", "late"])
def test_query_validates_cover_metadata_only_for_candidate_granules(
    built_pruning_collection, tmp_path, stare, granule
):
    _, _ = built_pruning_collection
    repo = demo_store.open_repo(tmp_path / "built-collection")
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    cover_group = root[f"granules/{granule}/dggs_chunk_covers/g0"]
    attrs = dict(cover_group.attrs["dggs_chunk_cover"])
    cover = dict(attrs["cover"])
    cover["level"] = 13
    attrs["cover"] = cover
    cover_group.attrs["dggs_chunk_cover"] = attrs
    if granule == "near":
        with pytest.raises(ConventionError, match="spatial level"):
            q.run_collection_query(
                root, RING_LAT, RING_LON,
                start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
                scheme=stare, region_level=11, pixel_level=13,
            )
    else:
        result = q.run_collection_query(
            root, RING_LAT, RING_LON,
            start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
            scheme=stare, region_level=11, pixel_level=13,
        )
        assert result.n_granules_considered >= 1


def test_collection_planning_opens_only_candidate_granule_groups(stare):
    from zarr.core.group import Group

    root = zarr.open_group(store={}, mode="w")
    index = root.create_group("collection").create_group("index")
    index.attrs["version"] = "2"
    index.attrs["spatial_summary"] = {
        "scheme": "stare",
        "position_encoding": "sid_span_v1",
    }
    names = [f"g{i}" for i in range(6)]
    index.create_array("granule_id", data=np.asarray(names, dtype=str), chunks=(6,))
    index.create_array(
        "group_path",
        data=np.asarray([f"granules/{name}" for name in names], dtype=str),
        chunks=(6,),
    )
    index.create_array(
        "granule_observation_time_bounds_ns",
        data=np.asarray([(0, 10), (0, 10)] + [(100, 110)] * 4, dtype=np.int64),
        chunks=(6, 2),
    )
    index.create_array(
        "granule_spans",
        data=np.repeat(
            np.asarray([[0, np.iinfo(np.uint64).max]], dtype=np.uint64),
            6,
            axis=0,
        ),
        chunks=(6, 2),
    )
    index.create_array(
        "granule_span_offsets",
        data=np.asarray([0, 1, 2, 3, 4, 5, 6], dtype=np.int64),
        chunks=(7,),
    )
    for name in names[:2]:
        group = root.create_group(f"granules/{name}")
        group.create_array("sst_dtime", data=np.asarray([0], dtype=np.int16), chunks=(1,))
        group.create_array(ARR, data=np.asarray([[0]], dtype=np.int16), chunks=(1, 1))
        group.create_array("lat", data=np.asarray([[30.0]], dtype=np.float64), chunks=(1, 1))
        group.create_array("lon", data=np.asarray([[-120.0]], dtype=np.float64), chunks=(1, 1))
        group.attrs["reference_time_ns"] = 0

    opened = []
    original_getitem = Group.__getitem__
    original_open = ChunkCovers.open
    from virtual_swath_index.collection import _plan_collection_query

    def tracked_getitem(self, key):
        if str(key).startswith("granules/"):
            opened.append(str(key))
        return original_getitem(self, key)

    def stop_at_chunk_covers(group, array):
        raise RuntimeError("stop after candidate validation")

    try:
        Group.__getitem__ = tracked_getitem
        ChunkCovers.open = stop_at_chunk_covers
        with pytest.raises(ConventionError, match="invalid chunk covers"):
            _plan_collection_query(
                root,
                np.asarray([30.0, 30.0, 30.1, 30.1]),
                np.asarray([-120.0, -119.9, -119.9, -120.0]),
                start=0,
                end=5,
                scheme=stare,
                region_level=12,
            )
    finally:
        Group.__getitem__ = original_getitem
        ChunkCovers.open = original_open

    assert set(opened) == {"granules/g0", "granules/g1"}


@pytest.mark.parametrize(("key", "value"), [("position_encoding", "leaf_range_v1"), ("level", 4)])
def test_query_rejects_collection_spatial_summary_mismatch(built_pruning_collection, tmp_path, stare, key, value):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    index = root["collection/index"]
    spatial = dict(index.attrs["spatial_summary"])
    spatial[key] = value
    index.attrs["spatial_summary"] = spatial
    with pytest.raises(ConventionError, match=key):
        q.run_collection_query(
            root, RING_LAT, RING_LON,
            start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
            scheme=stare, region_level=11, pixel_level=13,
        )


@pytest.mark.parametrize("quality_filter", [None, np.array([3])])
def test_query_rejects_mixed_quality_columns(built_pruning_collection, tmp_path, stare, quality_filter):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    root["granules/near"].create_array(
        "quality_level", data=np.full((1, 40, 30), 3, dtype=np.int16), chunks=(1, 20, 15),
    )
    with pytest.raises(ConventionError, match="quality"):
        q.run_collection_query(
            root, np.array([29.9, 29.9, 30.3, 30.3]),
            np.array([-120.1, -119.8, -119.8, -120.1]),
            start="2024-06-15T00:00:00", end="2024-06-15T00:10:10",
            scheme=stare, region_level=12, pixel_level=13, quality_filter=quality_filter,
        )


def test_query_rejects_quality_filter_when_quality_absent(built_pruning_collection, stare):
    root, _ = built_pruning_collection
    with pytest.raises(ConventionError, match="quality"):
        q.run_collection_query(
            root, np.array([29.9, 29.9, 30.3, 30.3]),
            np.array([-120.1, -119.8, -119.8, -120.1]),
            start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
            scheme=stare, region_level=12, pixel_level=13, quality_filter=np.array([3]),
        )


def test_query_returns_aligned_filtered_quality_values(built_pruning_collection, tmp_path, stare):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    values = np.full((1, 40, 30), 2, dtype=np.int16)
    values[:, :20, :] = 3
    root["granules/near"].create_array("quality_level", data=values, chunks=(1, 20, 15))
    result = q.run_collection_query(
        root, np.array([29.9, 29.9, 30.3, 30.3]),
        np.array([-120.1, -119.8, -119.8, -120.1]),
        start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
        scheme=stare, region_level=12, pixel_level=13, quality_filter=np.array([3]),
    )
    assert result.n_observations == 300
    assert result.quality_level.shape == (300,)
    assert np.all(result.quality_level == 3)
    assert np.all(result.source_i < 20)


@pytest.mark.parametrize(("start", "end"), [
    ("2024-06-15T00:00:05Z", "2024-06-15T00:00:05Z"),
    ("2024-06-15T02:00:05+02:00", "2024-06-14T17:00:05-07:00"),
    (dt.datetime.fromisoformat("2024-06-15T02:00:05+02:00"),
     dt.datetime.fromisoformat("2024-06-14T17:00:05-07:00")),
])
def test_query_accepts_utc_and_offset_aware_time_bounds(built_pruning_collection, stare, start, end):
    root, _ = built_pruning_collection
    result = q.run_collection_query(
        root, np.array([29.9, 29.9, 30.3, 30.3]),
        np.array([-120.1, -119.8, -119.8, -120.1]),
        start=start, end=end, scheme=stare, region_level=12, pixel_level=13,
    )
    assert result.n_observations == 600
    assert not hasattr(result, "false_negatives")
    assert not hasattr(result, "false_negatives_verified")


def test_query_preserves_nanosecond_precision_in_utc_time_bounds(built_pruning_collection, stare):
    root, _ = built_pruning_collection
    result = q.run_collection_query(
        root, np.array([29.9, 29.9, 30.3, 30.3]),
        np.array([-120.1, -119.8, -119.8, -120.1]),
        start="2024-06-15T00:00:05.000000001Z", end="2024-06-15T00:00:06Z",
        scheme=stare, region_level=12, pixel_level=13,
    )
    assert result.n_observations == 0


def test_cli_collection_query_accepts_readme_utc_bounds(built_pruning_collection, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "edl_token", lambda: None)
    code = cli.main([
        "query", "--repo", str(tmp_path / "built-collection"),
        "--region", "29.9,-120.1,29.9,-119.8,30.3,-119.8,30.3,-120.1",
        "--start", "2024-06-15T00:00:00Z", "--end", "2024-06-15T00:10:30Z",
        "--region-level", "12", "--pixel-level", "13",
    ])
    assert code == 0
    output = capsys.readouterr().out
    assert "false negatives: not independently verified" in output
    assert "stored bytes by array:" in output
    assert "over-fetch (decoded/kept, all arrays):" in output


def test_run_collection_query_rejects_granule_and_returns_exact_observations(tmp_path, stare):
    root = zarr.group(store=tmp_path / "collection.zarr", overwrite=True)
    reference_ns = np.datetime64("2024-06-15T00:00:00", "ns").astype(np.int64)

    lat0 = np.array([[30.0, 30.01], [29.99, 29.98]], dtype=np.float32)
    lon0 = np.array([[-120.0, -119.99], [-119.98, -119.97]], dtype=np.float32)
    sst0 = np.array([[290, 291], [292, -32768]], dtype=np.int16)
    dtime0 = np.array([[0, 1], [1, -32768]], dtype=np.int16)
    _write_collection_granule(
        root, "g0", lat0, lon0, sst0, dtime0,
        reference_ns=reference_ns,
        granule_time_bounds=(reference_ns, reference_ns + 2_000_000_000),
        stare=stare,
    )

    lat1 = np.array([[50.0, 50.01]], dtype=np.float32)
    lon1 = np.array([[10.0, 10.01]], dtype=np.float32)
    sst1 = np.array([[300, 301]], dtype=np.int16)
    dtime1 = np.array([[1, 2]], dtype=np.int16)
    _write_collection_granule(
        root, "g1", lat1, lon1, sst1, dtime1,
        reference_ns=reference_ns,
        granule_time_bounds=(reference_ns, reference_ns + 2_000_000_000),
        stare=stare,
    )

    index = root.create_group("collection").create_group("index")
    index.attrs["version"] = "2"
    index.attrs["spatial_summary"] = {"scheme": "stare", "position_encoding": "sid_span_v1"}
    index.create_array("granule_id", data=np.asarray(["g0", "g1"], dtype=str), chunks=(2,))
    index.create_array("group_path", data=np.asarray(["granules/g0", "granules/g1"], dtype=str), chunks=(2,))
    index.create_array("reference_time_ns", data=np.asarray([reference_ns, reference_ns], dtype=np.int64), chunks=(2,))
    index.create_array(
        "granule_observation_time_bounds_ns",
        data=np.asarray([[reference_ns, reference_ns + 2_000_000_000],
                         [reference_ns, reference_ns + 2_000_000_000]], dtype=np.int64),
        chunks=(2, 2),
    )
    _write_index_spans(root, index, ("g0", "g1"))

    region_lat = np.array([29.97, 29.97, 30.02, 30.02])
    region_lon = np.array([-120.02, -119.96, -119.96, -120.02])
    result = q.run_collection_query(
        root,
        region_lat,
        region_lon,
        start=reference_ns,
        end=reference_ns + 1_500_000_000,
        scheme=stare,
        region_level=11,
        pixel_level=13,
        array=ARR,
    )

    assert tuple(result.granule_ids) == ("g0",)
    assert result.n_granules_considered == 1
    assert result.n_observations == 3
    np.testing.assert_array_equal(result.sea_surface_temperature, np.array([290, 291, 292], dtype=np.float64))
    np.testing.assert_array_equal(result.source_i, np.array([0, 0, 1], dtype=np.int64))
    np.testing.assert_array_equal(result.source_j, np.array([0, 1, 0], dtype=np.int64))
    np.testing.assert_array_equal(
        result.observation_time_ns,
        np.array([reference_ns, reference_ns + 1_000_000_000, reference_ns + 1_000_000_000], dtype=np.int64),
    )

    decoded = q.run_collection_query(
        root,
        region_lat,
        region_lon,
        start=reference_ns,
        end=reference_ns + 1_500_000_000,
        scheme=stare,
        region_level=11,
        pixel_level=13,
        array=ARR,
        decode=True,
    )
    np.testing.assert_array_equal(decoded.sst_raw, np.array([290, 291, 292], dtype=np.float64))
    np.testing.assert_array_equal(
        decoded.sea_surface_temperature,
        np.array([145, 145.5, 146], dtype=np.float64),
    )


def test_run_collection_query_reads_only_selected_source_chunks(tmp_path, stare, monkeypatch):
    root = zarr.group(store=tmp_path / "selected-chunks.zarr", overwrite=True)
    reference_ns = np.datetime64("2024-06-15T00:00:00", "ns").astype(np.int64)
    lat = np.array([[30.0, 30.01], [29.99, 29.98]], dtype=np.float32)
    lon = np.array([[-120.0, -119.99], [-119.98, -119.97]], dtype=np.float32)
    sst = np.array([[290, 291], [292, -32768]], dtype=np.int16)
    dtime = np.array([[0, 1], [1, -32768]], dtype=np.int16)
    _write_collection_granule(
        root, "g0", lat, lon, sst, dtime,
        reference_ns=reference_ns,
        granule_time_bounds=(reference_ns, reference_ns + 1_000_000_000),
        stare=stare,
    )
    index = root.create_group("collection").create_group("index")
    index.attrs["version"] = "2"
    index.attrs["spatial_summary"] = {"scheme": "stare", "position_encoding": "sid_span_v1"}
    index.create_array("granule_id", data=np.asarray(["g0"], dtype=str), chunks=(1,))
    index.create_array("group_path", data=np.asarray(["granules/g0"], dtype=str), chunks=(1,))
    index.create_array(
        "granule_observation_time_bounds_ns",
        data=np.asarray([[reference_ns, reference_ns + 1_000_000_000]], dtype=np.int64),
        chunks=(1, 2),
    )
    _write_index_spans(root, index, ("g0",))

    from zarr.core.array import Array

    original_getitem = Array.__getitem__
    reads = []

    def tracked_getitem(self, selection):
        reads.append((str(self.path), selection))
        return original_getitem(self, selection)

    monkeypatch.setattr(Array, "__getitem__", tracked_getitem)

    q.run_collection_query(
        root,
        np.array([29.97, 29.97, 30.02, 30.02]),
        np.array([-120.02, -119.96, -119.96, -120.02]),
        start=reference_ns,
        end=reference_ns,
        scheme=stare,
        region_level=11,
        pixel_level=13,
        array=ARR,
    )

    target_paths = {
        "granules/g0/lat",
        "granules/g0/lon",
        "granules/g0/sst_dtime",
        f"granules/g0/{ARR}",
    }
    target_reads = [selection for path, selection in reads if path in target_paths]
    assert target_reads
    assert all(selection is not Ellipsis for selection in target_reads)
    assert all(selection != slice(None) for selection in target_reads)


def test_run_collection_query_matches_independent_full_data_geographic_and_time_scan(tmp_path, stare):
    root = zarr.group(store=tmp_path / "collection-oracle.zarr", overwrite=True)
    reference_ns = np.datetime64("2024-06-15T00:00:00", "ns").astype(np.int64)
    lat = np.array([[30.0, 30.01], [29.99, 29.98]], dtype=np.float32)
    lon = np.array([[-120.0, -119.99], [-119.98, -119.97]], dtype=np.float32)
    sst = np.array([[290, 291], [292, -32768]], dtype=np.int16)
    dtime = np.array([[0, 1], [1, -32768]], dtype=np.int16)
    _write_collection_granule(
        root, "g0", lat, lon, sst, dtime,
        reference_ns=reference_ns,
        granule_time_bounds=(reference_ns, reference_ns + 1_000_000_000),
        stare=stare,
    )
    index = root.create_group("collection").create_group("index")
    index.attrs["version"] = "2"
    index.attrs["spatial_summary"] = {"scheme": "stare", "position_encoding": "sid_span_v1"}
    index.create_array("granule_id", data=np.asarray(["g0"], dtype=str), chunks=(1,))
    index.create_array("group_path", data=np.asarray(["granules/g0"], dtype=str), chunks=(1,))
    index.create_array(
        "granule_observation_time_bounds_ns",
        data=np.asarray([[reference_ns, reference_ns + 1_000_000_000]], dtype=np.int64),
        chunks=(1, 2),
    )
    _write_index_spans(root, index, ("g0",))
    region_lat = np.array([29.97, 29.97, 30.02, 30.02])
    region_lon = np.array([-120.02, -119.96, -119.96, -120.02])

    start_ns = reference_ns
    end_ns = reference_ns + 1_000_000_000
    expected = []
    for i in range(lat.shape[0]):
        for j in range(lon.shape[1]):
            if sst[i, j] == -32768 or dtime[i, j] == -32768:
                continue
            observation_ns = reference_ns + int(dtime[i, j]) * 1_000_000_000
            if (
                _inside_spherical_convex_polygon(
                    float(lat[i, j]), float(lon[i, j]), region_lat, region_lon
                )
                and start_ns <= observation_ns <= end_ns
            ):
                expected.append((i, j, int(sst[i, j]), int(observation_ns)))

    result = q.run_collection_query(
        root,
        region_lat,
        region_lon,
        start=start_ns,
        end=end_ns,
        scheme=stare,
        region_level=11,
        pixel_level=13,
        array=ARR,
    )
    observed = list(zip(result.source_i.tolist(), result.source_j.tolist(),
                        result.sst_raw.astype(np.int64).tolist(),
                        result.observation_time_ns.tolist(), strict=True))
    assert observed == expected


def test_run_collection_query_rejects_mismatched_geolocation_chunks(tmp_path, stare):
    root = zarr.group(store=tmp_path / "mismatched-layout.zarr", overwrite=True)
    reference_ns = np.datetime64("2024-06-15T00:00:00", "ns").astype(np.int64)
    lat = np.array([[30.0, 30.01], [29.99, 29.98]], dtype=np.float32)
    lon = np.array([[-120.0, -119.99], [-119.98, -119.97]], dtype=np.float32)
    sst = np.array([[290, 291], [292, -32768]], dtype=np.int16)
    dtime = np.array([[0, 1], [1, -32768]], dtype=np.int16)
    _write_collection_granule(
        root, "g0", lat, lon, sst, dtime,
        reference_ns=reference_ns,
        granule_time_bounds=(reference_ns, reference_ns + 1_000_000_000),
        stare=stare,
    )
    group = root["granules/g0"]
    del group["lat"]
    group.create_array("lat", data=lat, chunks=(1, 1))
    index = root.create_group("collection").create_group("index")
    index.attrs["version"] = "2"
    index.attrs["spatial_summary"] = {"scheme": "stare", "position_encoding": "sid_span_v1"}
    index.create_array("granule_id", data=np.asarray(["g0"], dtype=str), chunks=(1,))
    index.create_array("group_path", data=np.asarray(["granules/g0"], dtype=str), chunks=(1,))
    index.create_array(
        "granule_observation_time_bounds_ns",
        data=np.asarray([[reference_ns, reference_ns + 1_000_000_000]], dtype=np.int64),
        chunks=(1, 2),
    )
    _write_index_spans(root, index, ("g0",))

    with pytest.raises(ConventionError, match="lat.*shape/chunks"):
        q.run_collection_query(
            root,
            np.array([29.97, 29.97, 30.02, 30.02]),
            np.array([-120.02, -119.96, -119.96, -120.02]),
            scheme=stare,
            region_level=11,
            pixel_level=13,
            array=ARR,
        )


def test_default_region_is_a_box_around_the_central_valid_pixel():
    lat = np.full((5, 7), np.nan)
    lon = np.full((5, 7), np.nan)
    lat[2, 3], lon[2, 3] = 10.0, 20.0
    rlat, rlon = cli.default_region(lat, lon, half_deg=2.0)
    assert sorted(set(rlat.tolist())) == [8.0, 12.0] and sorted(set(rlon.tolist())) == [18.0, 22.0]
    assert rlat.shape == rlon.shape == (4,)


# Reuses the same RING_LAT/RING_LON corner ring and (region_level=11, pixel_level=11) pair as
# test_demo_query.py's covered_root case: that fixture's build (level=12, dilation_level=14) and the
# centred ring would select every chunk, so a passing-but-vacuous CLI test
# needs the same non-trivial ring and levels.
def _forbid_token(monkeypatch):
    def refuse():
        raise AssertionError("edl_token must not be called for a store without container")
    monkeypatch.setattr(cli, "edl_token", refuse)


def test_cli_query_runs_against_a_local_store_and_exits_zero(covered_root, tmp_path, capsys, monkeypatch):
    _forbid_token(monkeypatch)
    region = ",".join(f"{lat},{lon}" for lat, lon in zip(RING_LAT.tolist(), RING_LON.tolist(), strict=True))
    code = cli.main(["query", "--repo", str(tmp_path / "repo"), "--region", region,
                     "--region-level", "11", "--pixel-level", "11"])
    out = capsys.readouterr().out
    assert code == 0 and "false negatives: 0" in out and "over-fetch:" in out


def test_cli_default_region_skips_fill_valued_centre(covered_root, tmp_path, capsys, monkeypatch):
    _forbid_token(monkeypatch)
    repo, _ = covered_root
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    for name in ("lat", "lon"):
        root[name].attrs["_FillValue"] = -999.0
        root[name][12, 16] = -999.0
    session.commit("missing centre")
    code = cli.main(["query", "--repo", str(tmp_path / "repo"), "--region-level", "11", "--pixel-level", "11"])
    assert code == 0 and "false negatives: 0" in capsys.readouterr().out


def test_cli_query_exits_one_on_false_negatives(native_store, stare, tmp_path, capsys, monkeypatch):
    _forbid_token(monkeypatch)
    repo, _ = native_store
    _poison_covers(repo, stare)
    region = ",".join(f"{lat},{lon}" for lat, lon in zip(RING_LAT.tolist(), RING_LON.tolist(), strict=True))
    code = cli.main(["query", "--repo", str(tmp_path / "repo"), "--region", region,
                     "--region-level", "11", "--pixel-level", "11"])
    assert code == 1 and "false negatives:" in capsys.readouterr().out


def test_cli_query_passes_the_token_when_the_repo_declares_the_podaac_container(tmp_path, monkeypatch):
    demo_store.create_repo(tmp_path / "r")
    monkeypatch.setattr(cli, "edl_token", lambda: "SENTINEL")
    tokens = []

    def spy(path, *, token=None):
        tokens.append(token)
        if token is not None:
            raise RuntimeError("stop after token open")
        return demo_store.open_repo(path)

    monkeypatch.setattr(cli, "open_repo", spy)
    with pytest.raises(RuntimeError, match="stop after token open"):
        cli.main(["query", "--repo", str(tmp_path / "r")])
    assert tokens == [None, "SENTINEL"]


def test_inputs_subcommand_forwards_its_options_to_inputs_main(monkeypatch):
    seen = []
    monkeypatch.setattr(cli.inputs, "main", lambda argv: seen.append(list(argv)) or 7)
    assert cli.main(["inputs", "--short-name", "X"]) == 7
    assert seen == [["--short-name", "X"]]


def test_cli_collection_build_discovers_and_builds_the_fixed_collection(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace

    refs = [SimpleNamespace(name=name) for name in cli.inputs.DEMO_GRANULE_NAMES]
    monkeypatch.setattr(cli.inputs, "find_demo_collection", lambda: refs)
    monkeypatch.setattr(cli, "edl_token", lambda: "SENTINEL")
    seen = {}

    def build(path, granules, *, open_fn, token, scheme, level, dilation_level, workers):
        seen.update(path=path, granules=granules, open_fn=open_fn, token=token, scheme=scheme,
                    level=level, dilation_level=dilation_level, workers=workers)
        return SimpleNamespace(
            granule_ids=tuple(ref.name for ref in granules),
            group_paths=tuple(f"granules/{ref.name}" for ref in granules),
        )

    monkeypatch.setattr(cli, "build_collection_store", build, raising=False)

    code = cli.main(["collection-build", "--repo", str(tmp_path / "repo"), "--level", "8",
                     "--dilation-level", "11"])

    assert code == 0
    assert seen["path"] == str(tmp_path / "repo")
    assert seen["granules"] == refs
    assert seen["open_fn"] is cli.inputs.open_virtual
    assert seen["token"] == "SENTINEL"
    assert seen["scheme"].name == "stare"
    assert seen["level"] == 8
    assert seen["dilation_level"] == 11
    assert seen["workers"] == 1
    output = capsys.readouterr().out
    assert all(name in output for name in cli.inputs.DEMO_GRANULE_NAMES)


def _collection_build_seen(monkeypatch, tmp_path, extra):
    from types import SimpleNamespace

    refs = [SimpleNamespace(name=name) for name in cli.inputs.DEMO_GRANULE_NAMES]
    monkeypatch.setattr(cli.inputs, "find_demo_collection", lambda: refs)
    monkeypatch.setattr(cli, "edl_token", lambda: None)
    seen = {}

    def build(path, granules, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(granule_ids=(), group_paths=())

    monkeypatch.setattr(cli, "build_collection_store", build, raising=False)
    assert cli.main(["collection-build", "--repo", str(tmp_path / "repo"), *extra]) == 0
    return seen


def test_cli_scheme_defaults_to_stare_and_s2_is_selectable_on_collection_build(monkeypatch, tmp_path):
    pytest.importorskip("s2geometry")
    assert _collection_build_seen(monkeypatch, tmp_path, [])["scheme"].name == "stare"
    assert _collection_build_seen(monkeypatch, tmp_path, ["--scheme", "s2"])["scheme"].name == "s2"


def test_cli_scheme_is_selectable_on_build(monkeypatch, tmp_path):
    pytest.importorskip("s2geometry")
    from types import SimpleNamespace

    monkeypatch.setattr(cli.inputs, "find_granules", lambda *a, **k: [SimpleNamespace(name="g")])
    monkeypatch.setattr(cli.inputs, "open_virtual", lambda ref: None)
    monkeypatch.setattr(cli, "edl_token", lambda: None)
    seen = []

    def build(path, ds, *, scheme, **kwargs):
        seen.append(scheme.name)
        return SimpleNamespace(n_chunks=0, n_intervals=0, max_intervals=0, manifest_bytes=0, build_seconds=0.0)

    monkeypatch.setattr(cli, "build_store", build)
    for extra in ([], ["--scheme", "s2"]):
        assert cli.main(["build", "--repo", str(tmp_path / "r"), *extra]) == 0
    assert seen == ["stare", "s2"]


def test_cli_scheme_is_selectable_on_query(monkeypatch, tmp_path):
    pytest.importorskip("s2geometry")
    from types import SimpleNamespace

    class Repo:
        def readonly_session(self, branch):
            return SimpleNamespace(store=None)

    seen = []
    monkeypatch.setattr(cli, "open_repo", lambda path, **k: Repo())
    monkeypatch.setattr(cli, "declares_podaac_container", lambda repo: False)
    monkeypatch.setattr(cli.zarr, "open_group", lambda store, mode: {"lat": 0, "lon": 0})
    monkeypatch.setattr(cli, "read_geolocation", lambda arr: np.zeros((2, 2)))
    monkeypatch.setattr(cli, "default_region", lambda lat, lon: (lat, lon))
    monkeypatch.setattr(cli, "format_query_report", lambda rep: [])

    def run(root, array, lat, lon, *, scheme, **kwargs):
        seen.append(scheme.name)
        return SimpleNamespace(false_negatives=0)

    monkeypatch.setattr(cli, "run_query", run)
    for extra in ([], ["--scheme", "s2"]):
        assert cli.main(["query", "--repo", "r", *extra]) == 0
    assert seen == ["stare", "s2"]


@pytest.mark.parametrize("command", ["build", "collection-build", "query"])
def test_cli_scheme_rejects_unknown_values(command, tmp_path):
    with pytest.raises(SystemExit):
        cli.main([command, "--repo", str(tmp_path / "r"), "--scheme", "h3"])


def test_cli_query_refuses_a_scheme_that_differs_from_the_stored_cover(tmp_path, monkeypatch):
    pytest.importorskip("s2geometry")
    pytest.importorskip("ruststare")
    from virtual_swath_index import schemes

    _build_pruning_collection(tmp_path, schemes.get("s2"))
    monkeypatch.setattr(cli, "edl_token", lambda: None)
    region = "30,-120,30,-119.97,30.03,-119.97,30.03,-120"
    with pytest.raises(ConventionError):
        cli.main(["query", "--repo", str(tmp_path / "built-collection"), "--region", region])
    assert cli.main(["query", "--repo", str(tmp_path / "built-collection"), "--region", region,
                     "--scheme", "s2"]) == 0


def test_cli_collection_build_reports_missing_inventory(monkeypatch, tmp_path, capsys):
    def missing():
        raise LookupError("CMR did not return a required demo granule")

    monkeypatch.setattr(cli.inputs, "find_demo_collection", missing)

    code = cli.main(["collection-build", "--repo", str(tmp_path / "repo")])

    assert code == 2
    assert "required demo granule" in capsys.readouterr().err


def test_cli_collection_build_accepts_time_window_and_limit(monkeypatch, tmp_path):
    from types import SimpleNamespace

    refs = [SimpleNamespace(name="g0")]
    calls = []
    monkeypatch.setattr(cli.inputs, "find_granules",
                        lambda short_name, temporal, *, limit: calls.append((short_name, temporal, limit)) or refs)
    monkeypatch.setattr(cli, "edl_token", lambda: None)
    monkeypatch.setattr(cli, "build_collection_store", lambda path, granules, **kwargs:
                        SimpleNamespace(granule_ids=("g0",), group_paths=("granules/g0",)))
    assert cli.main(["collection-build", "--repo", str(tmp_path / "repo"),
                     "--start", "2024-06-15T00:00:00Z", "--end", "2024-06-16T00:00:00Z",
                     "--limit", "30"]) == 0
    assert calls == [(cli.SHORT_NAME, ("2024-06-15T00:00:00Z", "2024-06-16T00:00:00Z"), 30)]


def test_bare_module_invocation_still_runs_inputs_help():
    proc = subprocess.run([sys.executable, "-m", "virtual_swath_index.demo", "--help"], capture_output=True, text=True)
    assert (
        proc.returncode == 0
        and "inputs" in proc.stdout
        and "build" in proc.stdout
        and "collection-build" in proc.stdout
        and "query" in proc.stdout
    )


@pytest.mark.network
def test_build_and_query_real_granule(tmp_path, stare):
    from virtual_swath_index.demo.inputs import DEFAULT_TEMPORAL, find_granules, open_virtual

    ref = find_granules("MODIS_A-JPL-L2P-v2019.0", DEFAULT_TEMPORAL, limit=1)[0]
    token = cli.edl_token()
    rep = demo_store.build_store(tmp_path / "repo", open_virtual(ref), scheme=stare, level=10, dilation_level=13,
                                 arrays=(ARR,), token=token)
    assert rep.n_chunks > 0 and rep.manifest_bytes > 0
    root = zarr.open_group(demo_store.open_repo(tmp_path / "repo", token=token).readonly_session("main").store,
                           mode="r")
    rlat, rlon = cli.default_region(q.read_geolocation(root["lat"]), q.read_geolocation(root["lon"]))
    q2 = demo_query.run_query(root, ARR, rlat, rlon, scheme=stare, region_level=12, pixel_level=13)
    assert q2.false_negatives == 0
    assert 0 < q2.overfetch < 50


@pytest.mark.network
def test_collection_build_persists_three_real_granules(tmp_path):
    from virtual_swath_index.demo.inputs import find_demo_collection

    refs = find_demo_collection()
    token = cli.edl_token()
    path = tmp_path / "collection"
    report = demo_store.build_collection_store(path, refs, token=token, scheme=cli._scheme(), level=10,
                                               dilation_level=13)
    root = zarr.open_group(demo_store.open_repo(path, token=token).readonly_session("main").store, mode="r")
    assert report.granule_ids == tuple(cli.inputs.DEMO_GRANULE_NAMES)
    assert report.group_paths == tuple(f"granules/{name}" for name in cli.inputs.DEMO_GRANULE_NAMES)
    assert list(root["collection/index/granule_id"][:]) == list(cli.inputs.DEMO_GRANULE_NAMES)
    index = root["collection/index"]
    assert index.attrs["version"] == "2"
    expected = {
        cli.inputs.DEMO_GRANULE_NAMES[0]: ((1, 2030, 1354), (1, 1015, 677), (1015, 677)),
        cli.inputs.DEMO_GRANULE_NAMES[1]: ((1, 2030, 1354), (1, 1015, 677), (1015, 677)),
        cli.inputs.DEMO_GRANULE_NAMES[2]: ((1, 2040, 1354), (1, 1020, 677), (1020, 677)),
    }
    for granule_index, (name, (shape, data_chunks, geo_chunks)) in enumerate(expected.items()):
        group = root[f"granules/{name}"]
        assert group[ARR].shape == group["sst_dtime"].shape == shape
        assert group[ARR].chunks == group["sst_dtime"].chunks == data_chunks
        assert group["lat"].shape == group["lon"].shape == shape[-2:]
        assert group["lat"].chunks == group["lon"].chunks == geo_chunks
        assert group.attrs["source_url"].endswith(f"{name}.nc")
        sample = group[ARR][0, :1, :1]
        assert sample.shape == (1, 1)
        covers = ChunkCovers.open(group, ARR)
        assert covers.meta.arrays == (ARR, "sst_dtime")
        chunk_time_bounds = group["dggs_chunk_covers/g0/time_bounds_ns"][:]
        assert chunk_time_bounds.shape == (covers.meta.n_chunks(), 2)
        reference_time_ns = group.attrs["reference_time_ns"]
        fill = group["sst_dtime"].attrs["_FillValue"]
        expected_bounds = []
        for chunk_index in range(covers.meta.n_chunks()):
            offsets = np.asarray(group["sst_dtime"][covers.meta.full_chunk_slice(chunk_index)])
            valid = np.isfinite(offsets) & (offsets != fill)
            expected_bounds.append(
                [reference_time_ns + int(offsets[valid].min()) * 1_000_000_000,
                 reference_time_ns + int(offsets[valid].max()) * 1_000_000_000]
            )
        np.testing.assert_array_equal(chunk_time_bounds, expected_bounds)
        span_start, span_stop = index["granule_span_offsets"][granule_index:granule_index + 2]
        np.testing.assert_array_equal(index["granule_spans"][span_start:span_stop], covers.extent)


@pytest.mark.network
def test_collection_query_real_three_granules_has_zero_exact_polygon_false_negatives(tmp_path, monkeypatch):
    from virtual_swath_index.demo.inputs import find_demo_collection
    from zarr.core.array import Array

    refs = find_demo_collection()
    token = cli.edl_token()
    path = tmp_path / "collection-query"
    demo_store.build_collection_store(
        path,
        refs,
        token=token,
        scheme=cli._scheme(),
        level=10,
        dilation_level=13,
    )
    root = zarr.open_group(
        demo_store.open_repo(path, token=token).readonly_session("main").store,
        mode="r",
    )

    ring_lat = np.array([-38.0, -38.0, -34.0, -34.0])
    ring_lon = np.array([12.5, 13.5, 13.5, 12.5])
    start_ns = np.datetime64("2024-06-15T00:04:00", "ns").astype(np.int64)
    end_ns = np.datetime64("2024-06-15T00:06:00", "ns").astype(np.int64)

    original_getitem = Array.__getitem__
    reads = []

    def tracked_getitem(self, selection):
        reads.append((str(self.path), selection))
        return original_getitem(self, selection)

    monkeypatch.setattr(Array, "__getitem__", tracked_getitem)
    try:
        result = q.run_collection_query(
            root,
            ring_lat,
            ring_lon,
            start=int(start_ns),
            end=int(end_ns),
            scheme=cli._scheme(),
            region_level=12,
            pixel_level=13,
            array=ARR,
        )
    finally:
        monkeypatch.setattr(Array, "__getitem__", original_getitem)

    target_paths = {
        f"{path_name}/{name}"
        for path_name in root["collection/index/group_path"][:].astype(str)
        for name in ("lat", "lon", "sst_dtime", ARR)
    }
    selected_reads = [(path, selection) for path, selection in reads if path in target_paths]
    assert selected_reads
    assert all(selection is not Ellipsis for _, selection in selected_reads)
    assert all(selection != slice(None) for _, selection in selected_reads)

    expected = set()
    index = root["collection/index"]
    ids = index["granule_id"][:].astype(str)
    paths = index["group_path"][:].astype(str)
    for granule_id, group_path in zip(ids, paths, strict=True):
        group = root[str(group_path)]
        lat = np.asarray(group["lat"][:], dtype=np.float64)
        lon = np.asarray(group["lon"][:], dtype=np.float64)
        sst = np.asarray(group[ARR][:])
        dtime = np.asarray(group["sst_dtime"][:])
        reference_ns = int(group.attrs["reference_time_ns"])
        sst_fill = group[ARR].attrs["_FillValue"]
        dtime_fill = group["sst_dtime"].attrs["_FillValue"]
        inside = _inside_spherical_convex_polygon(lat, lon, ring_lat, ring_lon)
        for i in range(sst.shape[-2]):
            for j in range(sst.shape[-1]):
                if not np.isfinite(lat[i, j]) or not np.isfinite(lon[i, j]):
                    continue
                if sst[0, i, j] == sst_fill or dtime[0, i, j] == dtime_fill:
                    continue
                observation_ns = reference_ns + int(dtime[0, i, j]) * 1_000_000_000
                if start_ns <= observation_ns <= end_ns and inside[i, j]:
                    expected.add((str(granule_id), i, j))

    observed = {
        (str(granule_id), int(i), int(j))
        for granule_id, i, j in zip(
            result.producer_granule_id,
            result.source_i,
            result.source_j,
            strict=True,
        )
    }
    expected_granules = {name for name, _, _ in expected}
    expected_by_granule = {
        name: sum(1 for expected_name, _, _ in expected if expected_name == name)
        for name in expected_granules
    }
    assert len(expected_granules) == 2, f"expected observations by granule: {expected_by_granule}"
    assert expected_granules == set(cli.inputs.DEMO_GRANULE_NAMES[:2])
    assert not (expected - observed), (
        f"expected={len(expected)} returned={len(observed)} "
        f"false_negatives={len(expected - observed)}"
    )
    assert result.n_granules_considered == 2
    assert result.n_granules_selected == 2
    assert set(result.granule_ids) == expected_granules
    assert result.n_chunks_total == 8
    assert 0 < result.n_chunks_selected < result.n_chunks_total


def test_collection_plan_selects_eager_chunks_without_reading_source_arrays(built_pruning_collection, stare, monkeypatch):
    from virtual_swath_index import collection
    from zarr.core.array import Array

    root, _ = built_pruning_collection
    region_lat = np.array([29.9, 29.9, 30.3, 30.3])
    region_lon = np.array([-120.1, -119.8, -119.8, -120.1])
    window = {"start": "2024-06-15T00:00:00", "end": "2024-06-15T00:00:10"}
    original_getitem = Array.__getitem__
    reads = []

    def tracked_getitem(self, selection):
        reads.append(str(self.path))
        return original_getitem(self, selection)

    monkeypatch.setattr(Array, "__getitem__", tracked_getitem)
    plan = collection._plan_collection_query(
        root, region_lat, region_lon, **window, scheme=stare, region_level=12, array=ARR,
    )
    monkeypatch.undo()
    source_names = {"lat", "lon", "sst_dtime", ARR, "quality_level"}
    assert not [path for path in reads
                if path.startswith("granules/") and path.rsplit("/", 1)[-1] in source_names]
    assert any("dggs_chunk_covers" in path for path in reads)

    eager = q.run_collection_query(
        root, region_lat, region_lon, **window, scheme=stare, region_level=12, pixel_level=13,
    )
    assert len(plan.chunks) == 2
    for chunk in plan.chunks:
        mask = eager.chunk_masks[chunk.granule_id].ravel()
        assert mask[chunk.chunk_index]
        assert chunk.spatial_slice == (slice(*[chunk.chunk_index // 2 * 20, chunk.chunk_index // 2 * 20 + 20]),
                                        slice(chunk.chunk_index % 2 * 15, chunk.chunk_index % 2 * 15 + 15))
        assert chunk.full_slice == (slice(0, 1), *chunk.spatial_slice)
        assert chunk.size == 300
    assert {c.granule_id: [x.chunk_index for x in plan.chunks if x.granule_id == c.granule_id]
            for c in plan.chunks} == {
        name: np.flatnonzero(mask.ravel()).tolist() for name, mask in eager.chunk_masks.items() if mask.any()
    }


def test_read_query_chunk_provenance_is_broadcast_not_allocated_per_sample(built_pruning_collection, stare):
    from virtual_swath_index import collection

    root, _ = built_pruning_collection
    plan = collection._plan_collection_query(
        root, np.array([29.9, 29.9, 30.3, 30.3]), np.array([-120.1, -119.8, -119.8, -120.1]),
        start="2024-06-15T00:00:00", end="2024-06-15T00:00:10", scheme=stare, region_level=12, array=ARR,
    )
    chunk = plan.chunks[-1]
    data = collection._read_query_chunk(root, plan, chunk, scheme=stare, pixel_level=13)
    rows, cols = data.lat.shape
    assert data.granule_id.strides == (0, 0)
    assert data.source_i.strides[1] == 0 and data.source_j.strides[0] == 0
    assert (data.granule_id == chunk.granule_id).all()
    r0, c0 = chunk.spatial_slice[0].start, chunk.spatial_slice[1].start
    np.testing.assert_array_equal(data.source_i[:, 0], np.arange(rows) + r0)
    np.testing.assert_array_equal(data.source_j[0], np.arange(cols) + c0)
    assert data.source_i.dtype == data.source_j.dtype == np.int64


def test_lazy_xarray_subset_matches_eager_collection(built_pruning_collection, stare):
    from virtual_swath_index.xarray import open_collection

    root, _ = built_pruning_collection
    lat = np.array([29.9, 29.9, 30.3, 30.3])
    lon = np.array([-120.1, -119.8, -119.8, -120.1])
    kwargs = dict(start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
                  region_level=12, pixel_level=13)
    eager = q.run_collection_query(root, lat, lon, scheme=stare, **kwargs)
    actual = open_collection(root, scheme=stare).subset(lat, lon, **kwargs)
    assert hasattr(actual["sea_surface_temperature"].data, "__dask_graph__")
    computed = actual.compute()
    keep = computed["matches"].values
    np.testing.assert_array_equal(computed["producer_granule_id"].values[keep],
                                  eager.producer_granule_id)
    np.testing.assert_array_equal(computed["source_i"].values[keep], eager.source_i)
    np.testing.assert_array_equal(computed["source_j"].values[keep], eager.source_j)
    np.testing.assert_allclose(computed[ARR].values[keep], eager.sea_surface_temperature)
    np.testing.assert_allclose(computed["lat"].values[keep], eager.lat)
    np.testing.assert_allclose(computed["lon"].values[keep], eager.lon)
    np.testing.assert_array_equal(computed["observation_time"].values[keep],
                                  eager.observation_time_ns.astype("datetime64[ns]"))
    assert np.isnan(computed[ARR].values[~keep]).all()


def test_lazy_xarray_dataset_layout_and_compact_provenance(built_pruning_collection, stare):
    from virtual_swath_index.xarray import open_collection

    root, _ = built_pruning_collection
    lat = np.array([29.9, 29.9, 30.3, 30.3])
    lon = np.array([-120.1, -119.8, -119.8, -120.1])
    actual = open_collection(root, scheme=stare).subset(
        lat, lon, start="2024-06-15T00:00:00", end="2024-06-15T00:00:10", region_level=12, pixel_level=13,
    )
    assert actual.sizes == {"observation": 600}
    assert set(actual.data_vars) == {"matches", ARR}
    assert set(actual.coords) == {"producer_granule_id", "source_i", "source_j", "lat", "lon",
                                  "observation_time"}
    assert actual["matches"].dtype == np.bool_
    # fixed-width Unicode would cost a full string copy per sample
    assert actual["producer_granule_id"].dtype == object
    assert set(actual["producer_granule_id"].compute().values) == {"near"}


def test_lazy_xarray_subset_reads_no_source_chunks_and_compute_reads_only_selected(
        built_pruning_collection, stare, monkeypatch):
    from zarr.core.array import Array
    from virtual_swath_index.xarray import open_collection

    root, _ = built_pruning_collection
    original = Array.__getitem__
    reads = []

    def tracked(self, selection):
        reads.append((str(self.path), selection))
        return original(self, selection)

    monkeypatch.setattr(Array, "__getitem__", tracked)
    source = {"lat", "lon", "sst_dtime", ARR, "quality_level"}

    def source_reads():
        return [(p, s) for p, s in reads if p.startswith("granules/") and p.rsplit("/", 1)[-1] in source]

    lat = np.array([29.9, 29.9, 30.3, 30.3])
    lon = np.array([-120.1, -119.8, -119.8, -120.1])
    actual = open_collection(root, scheme=stare).subset(
        lat, lon, start="2024-06-15T00:00:00", end="2024-06-15T00:00:10", region_level=12, pixel_level=13,
    )
    assert source_reads() == []
    actual.compute()
    got = source_reads()
    assert {p.split("/")[1] for p, _ in got} == {"near"}
    # the two selected chunks (first column block of `near`) read lat, lon, sst and dtime once each;
    # the column block holding later observations is never read
    assert len(got) == 2 * 4
    assert all(s[-1].start == 0 for p, s in got)


def _write_edge_granule(root, name, shape, chunks, *, seed, stare, quality=False):
    rng = np.random.default_rng(seed)
    nj, ni = shape
    lat = np.broadcast_to(np.linspace(30.0, 30.02, nj)[:, None], shape).astype(np.float32)
    lon = np.broadcast_to(np.linspace(-120.0, -119.97, ni)[None, :], shape).astype(np.float32)
    sst = rng.integers(280, 300, size=shape).astype(np.int16)
    sst[rng.random(shape) < 0.15] = -32768
    dtime = rng.integers(0, 4, size=shape).astype(np.int16)
    dtime[rng.random(shape) < 0.15] = -32768
    reference_ns = int(np.datetime64("2024-06-15T00:00:00", "ns").astype(np.int64))
    group = root.create_group(f"granules/{name}")
    group.create_array("lat", data=lat, chunks=chunks)
    group.create_array("lon", data=lon, chunks=chunks)
    sst_array = group.create_array(ARR, data=sst.reshape(1, *shape), chunks=(1, *chunks))
    dtime_array = group.create_array("sst_dtime", data=dtime.reshape(1, *shape), chunks=(1, *chunks))
    dtime_array.attrs["units"] = "seconds"
    dtime_array.attrs["_FillValue"] = -32768
    sst_array.attrs.update({"_FillValue": -32768, "scale_factor": 0.5, "add_offset": 2.0,
                            "valid_range": [282, 297]})
    group.attrs["reference_time_ns"] = reference_ns
    quality_values = None
    if quality:
        quality_values = rng.integers(0, 6, size=shape).astype(np.int8)
        group.create_array("quality_level", data=quality_values.reshape(1, *shape), chunks=(1, *chunks))
    covers, _ = demo_store.add_covers(group, scheme=stare, level=11, dilation_level=13,
                                      arrays=(ARR, "sst_dtime"))
    bounds = np.empty((covers.meta.n_chunks(), 2), dtype=np.int64)
    for k in range(covers.meta.n_chunks()):
        raw = np.asarray(dtime_array[covers.meta.full_chunk_slice(k)])
        valid = raw != -32768
        bounds[k] = (reference_ns + int(raw[valid].min()) * 1_000_000_000,
                     reference_ns + int(raw[valid].max()) * 1_000_000_000) if valid.any() else (
            np.iinfo(np.int64).max, np.iinfo(np.int64).min)
    group["dggs_chunk_covers/g0"].create_array("time_bounds_ns", data=bounds, chunks=bounds.shape)
    return lat, lon, sst, dtime, quality_values, reference_ns


def _edge_collection(tmp_path, stare, specs, *, quality=False):
    root = zarr.group(store=tmp_path / "edge.zarr", overwrite=True)
    data = {}
    for seed, (name, shape, chunks) in enumerate(specs):
        data[name] = _write_edge_granule(root, name, shape, chunks, seed=seed, stare=stare, quality=quality)
    names = tuple(data)
    reference_ns = data[names[0]][-1]
    index = root.create_group("collection").create_group("index")
    index.attrs["version"] = "2"
    index.attrs["spatial_summary"] = {"scheme": "stare", "position_encoding": "sid_span_v1"}
    index.create_array("granule_id", data=np.asarray(names, dtype=str), chunks=(len(names),))
    index.create_array("group_path", data=np.asarray([f"granules/{n}" for n in names], dtype=str),
                       chunks=(len(names),))
    index.create_array("granule_observation_time_bounds_ns",
                       data=np.tile(np.array([reference_ns, reference_ns + 3_000_000_000]), (len(names), 1)),
                       chunks=(len(names), 2))
    _write_index_spans(root, index, names)
    return root, data


EDGE_REGION = (np.array([29.99, 29.99, 30.03, 30.03]), np.array([-120.02, -119.95, -119.95, -120.02]))
EDGE_SPECS = (("a", (5, 7), (3, 4)), ("b", (4, 3), (4, 2)))
EDGE_WINDOW = dict(start="2024-06-15T00:00:00", end="2024-06-15T00:00:02", region_level=11, pixel_level=13)


@pytest.mark.parametrize("options", [
    {},
    {"decode": True},
    {"decode": True, "filter_valid_range": True},
    {"decode": True, "filter_valid_range": True, "quality_filter": np.array([1, 3])},
    {"quality_filter": lambda values: values >= 2},
    {"quality_filter": lambda values: values < 0},
])
def test_lazy_xarray_edge_chunks_and_filters_match_eager_and_independent_oracle(tmp_path, stare, options):
    from virtual_swath_index.xarray import open_collection

    root, data = _edge_collection(tmp_path, stare, EDGE_SPECS, quality=True)
    lat, lon = EDGE_REGION
    eager = q.run_collection_query(root, lat, lon, scheme=stare, **EDGE_WINDOW, **options)
    computed = open_collection(root, scheme=stare).subset(lat, lon, **EDGE_WINDOW, **options).compute()
    keep = computed["matches"].values
    assert keep.sum() == eager.n_observations
    never = callable(options.get("quality_filter")) and not options["quality_filter"](np.arange(6)).any()
    assert keep.any() != never
    np.testing.assert_array_equal(computed["producer_granule_id"].values[keep], eager.producer_granule_id)
    np.testing.assert_array_equal(computed["source_i"].values[keep], eager.source_i)
    np.testing.assert_array_equal(computed["source_j"].values[keep], eager.source_j)
    np.testing.assert_allclose(computed[ARR].values[keep], eager.sea_surface_temperature)
    np.testing.assert_array_equal(computed["quality_level"].values[keep], eager.quality_level)
    assert np.isnan(computed[ARR].values[~keep]).all()
    assert np.isnan(computed["quality_level"].values[~keep]).all()

    # size is the sum of the selected chunks' clipped extents (3x4 chunks of a 5x7 grid have edges 2 and 3)
    expected_size = 0
    for name, mask in eager.chunk_masks.items():
        shape = dict((n, s) for n, s, _ in EDGE_SPECS)[name]
        chunks = dict((n, c) for n, _, c in EDGE_SPECS)[name]
        for k in np.flatnonzero(mask.ravel()):
            r, c = divmod(int(k), mask.shape[-1])
            expected_size += (min(shape[0], (r + 1) * chunks[0]) - r * chunks[0]) * (
                min(shape[1], (c + 1) * chunks[1]) - c * chunks[1])
    assert computed.sizes["observation"] == expected_size
    assert any(m.any() for m in eager.chunk_masks.values())

    start = np.datetime64(EDGE_WINDOW["start"], "ns").astype(np.int64)
    end = np.datetime64(EDGE_WINDOW["end"], "ns").astype(np.int64)
    matched_times = computed["observation_time"].values[keep].astype(np.int64)
    assert ((matched_times >= start) & (matched_times <= end)).all()
    found = set(zip(computed["producer_granule_id"].values[keep].tolist(),
                    computed["source_i"].values[keep].tolist(), computed["source_j"].values[keep].tolist()))
    for name, (glat, glon, sst, dtime, quality, reference_ns) in data.items():
        for i, j in np.ndindex(sst.shape):
            if sst[i, j] == -32768 or dtime[i, j] == -32768:
                continue
            if options.get("filter_valid_range") and not 282 <= sst[i, j] <= 297:
                continue
            if "quality_filter" in options:
                if not np.asarray(options["quality_filter"](quality[i, j:j + 1])).all() if callable(
                        options["quality_filter"]) else quality[i, j] not in options["quality_filter"]:
                    continue
            when = reference_ns + int(dtime[i, j]) * 1_000_000_000
            if start <= when <= end and _inside_spherical_convex_polygon(
                    float(glat[i, j]), float(glon[i, j]), lat, lon):
                assert (name, i, j) in found


def test_lazy_xarray_decoded_values_and_invalid_times_are_masked_not_dropped(tmp_path, stare):
    from virtual_swath_index.xarray import open_collection

    root, data = _edge_collection(tmp_path, stare, EDGE_SPECS[:1])
    glat, glon, sst, dtime, _, reference_ns = data["a"]
    lat, lon = EDGE_REGION
    computed = open_collection(root, scheme=stare).subset(lat, lon, **EDGE_WINDOW, decode=True).compute()
    assert (dtime == -32768).any() and (sst == -32768).any()
    by_position = {(int(i), int(j)): n for n, (i, j) in enumerate(zip(computed["source_i"].values,
                                                                       computed["source_j"].values))}
    for (i, j), n in by_position.items():
        assert np.isnat(computed["observation_time"].values[n]) == (dtime[i, j] == -32768)
        if computed["matches"].values[n]:
            assert computed[ARR].values[n] == sst[i, j] * 0.5 + 2.0
        else:
            assert np.isnan(computed[ARR].values[n])
    invalid = [n for (i, j), n in by_position.items() if sst[i, j] == -32768]
    assert invalid and not computed["matches"].values[invalid].any()


@pytest.mark.parametrize("window", [
    dict(start="2030-01-01T00:00:00", end="2030-01-01T00:00:10"),
    dict(start="2024-06-15T00:00:00", end="2024-06-15T00:00:10", far=True),
])
def test_lazy_xarray_empty_selection_is_a_typed_zero_length_dataset(built_pruning_collection, stare, window):
    from virtual_swath_index.xarray import open_collection

    root, _ = built_pruning_collection
    window = dict(window)
    lat = np.array([29.9, 29.9, 30.3, 30.3])
    lon = np.array([-120.1, -119.8, -119.8, -120.1])
    if window.pop("far", False):
        lat, lon = lat - 60.0, lon + 100.0
    computed = open_collection(root, scheme=stare).subset(
        lat, lon, **window, region_level=12, pixel_level=13).compute()
    assert computed.sizes == {"observation": 0}
    assert set(computed.data_vars) == {"matches", ARR}
    assert set(computed.coords) == {"producer_granule_id", "source_i", "source_j", "lat", "lon",
                                    "observation_time"}
    assert computed["matches"].dtype == np.bool_ and computed[ARR].dtype == np.float64
    assert computed["observation_time"].dtype == np.dtype("datetime64[ns]")
    assert computed["source_i"].dtype == np.int64


def test_lazy_xarray_selected_chunks_without_hits_are_all_masked(tmp_path, stare):
    from virtual_swath_index.xarray import open_collection

    root, _ = _edge_collection(tmp_path, stare, EDGE_SPECS, quality=True)
    lat, lon = EDGE_REGION
    computed = open_collection(root, scheme=stare).subset(
        lat, lon, **EDGE_WINDOW, quality_filter=lambda values: values < 0).compute()
    assert computed.sizes["observation"] > 0
    assert not computed["matches"].values.any()
    assert np.isnan(computed[ARR].values).all() and np.isnan(computed["quality_level"].values).all()
    assert np.isfinite(computed["lat"].values).any()


def test_lazy_xarray_quality_metadata_errors_are_raised_when_planning(built_pruning_collection, tmp_path, stare):
    from virtual_swath_index.xarray import open_collection

    root, _ = built_pruning_collection
    lat = np.array([29.9, 29.9, 30.3, 30.3])
    lon = np.array([-120.1, -119.8, -119.8, -120.1])
    handle = open_collection(root, scheme=stare)
    with pytest.raises(ConventionError, match="quality"):
        handle.subset(lat, lon, start="2024-06-15T00:00:00", end="2024-06-15T00:00:10",
                      region_level=12, pixel_level=13, quality_filter=np.array([3]))
    repo = demo_store.open_repo(tmp_path / "built-collection")
    writable = zarr.open_group(repo.writable_session("main").store, mode="r+")
    writable["granules/near"].create_array(
        "quality_level", data=np.full((1, 40, 30), 3, dtype=np.int16), chunks=(1, 20, 15))
    with pytest.raises(ConventionError, match="inconsistent quality"):
        open_collection(writable, scheme=stare).subset(
            lat, lon, start="2024-06-15T00:00:00", end="2024-06-15T00:10:10",
            region_level=12, pixel_level=13)


def test_lazy_xarray_source_read_errors_propagate_from_compute(built_pruning_collection, stare, monkeypatch):
    from zarr.core.array import Array
    from virtual_swath_index.xarray import open_collection

    root, _ = built_pruning_collection
    original = Array.__getitem__

    def failing(self, selection):
        if str(self.path).endswith("/" + ARR):
            raise OSError("source chunk unavailable")
        return original(self, selection)

    monkeypatch.setattr(Array, "__getitem__", failing)
    lat = np.array([29.9, 29.9, 30.3, 30.3])
    lon = np.array([-120.1, -119.8, -119.8, -120.1])
    actual = open_collection(root, scheme=stare).subset(
        lat, lon, start="2024-06-15T00:00:00", end="2024-06-15T00:00:10", region_level=12, pixel_level=13)
    with pytest.raises(OSError, match="source chunk unavailable"):
        actual.compute()


def test_core_package_and_query_import_without_xarray_or_dask(tmp_path):
    script = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"xarray", "dask"}:
            raise ImportError(f"blocked {name}")
sys.meta_path.insert(0, Block())
import virtual_swath_index
import virtual_swath_index.query
import virtual_swath_index.collection
assert not any(m.split(".")[0] in {"xarray", "dask"} for m in sys.modules)
assert "virtual_swath_index.xarray" not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def _add_quality(tmp_path, **by_granule):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    root = zarr.open_group(repo.writable_session("main").store, mode="r+")
    for granule, values in by_granule.items():
        root[f"granules/{granule}"].create_array("quality_level", data=values.reshape(1, 40, 30),
                                                 chunks=(1, 20, 15))
    return root


_QUALITY_LAT = np.array([29.9, 29.9, 30.3, 30.3])
_QUALITY_LON = np.array([-120.1, -119.8, -119.8, -120.1])
_QUALITY_WINDOW = dict(region_level=12, pixel_level=13)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_lazy_xarray_wide_integer_quality_is_exact_beyond_float64_precision(
        built_pruning_collection, tmp_path, stare, dtype):
    from virtual_swath_index.xarray import open_collection

    base = 2**63 + 2**60 + 1 if dtype is np.uint64 else 2**62 + 1
    values = (np.arange(1200, dtype=np.uint64) + np.uint64(base)).astype(dtype).reshape(40, 30)
    root = _add_quality(tmp_path, near=values)
    kwargs = dict(start="2024-06-15T00:00:00", end="2024-06-15T00:00:10", **_QUALITY_WINDOW,
                  quality_filter=lambda v: (v % 3) == 0)
    eager = q.run_collection_query(root, _QUALITY_LAT, _QUALITY_LON, scheme=stare, **kwargs)
    computed = open_collection(root, scheme=stare).subset(_QUALITY_LAT, _QUALITY_LON, **kwargs).compute()
    keep = computed["matches"].values
    quality = computed["quality_level"].values
    assert 0 < keep.sum() == eager.n_observations < keep.size
    assert eager.quality_level.dtype == dtype
    assert any(float(v) != int(v) for v in eager.quality_level.tolist())
    assert quality[keep].tolist() == eager.quality_level.tolist()
    assert all(isinstance(v, float) and np.isnan(v) for v in quality[~keep])


def test_lazy_xarray_mixed_wide_integer_and_float_quality_keeps_each_granules_values(
        built_pruning_collection, tmp_path, stare):
    from virtual_swath_index.xarray import open_collection

    wide = (np.arange(1200, dtype=np.int64) + 2**62 + 1).reshape(40, 30)
    narrow = (np.arange(1200, dtype=np.float32) * 0.5).reshape(40, 30)
    root = _add_quality(tmp_path, near=wide, late=narrow)
    kwargs = dict(start="2024-06-15T00:00:00", end="2024-06-15T00:10:10", **_QUALITY_WINDOW,
                  quality_filter=lambda v: (v % 2) == 1)
    computed = open_collection(root, scheme=stare).subset(_QUALITY_LAT, _QUALITY_LON, **kwargs).compute()
    keep = computed["matches"].values
    source = {"near": wide, "late": narrow}
    ids = computed["producer_granule_id"].values
    assert {"near", "late"} <= set(ids[keep])
    assert 0 < keep.sum() < keep.size
    quality = computed["quality_level"].values
    for n in np.flatnonzero(keep):
        got = quality[n]
        want = source[ids[n]][computed["source_i"].values[n], computed["source_j"].values[n]]
        assert got == want and type(got) is type(want.item())
    assert all(isinstance(v, float) and np.isnan(v) for v in quality[~keep])
    assert any(int(v) != float(v) for v in quality[keep] if isinstance(v, int))


@pytest.mark.parametrize("dtype", [np.int8, np.uint16, np.int32, np.float16, np.float32])
def test_lazy_xarray_float64_exact_quality_dtypes_stay_compact_float64(
        built_pruning_collection, tmp_path, stare, dtype):
    from virtual_swath_index.xarray import open_collection

    values = (np.arange(1200) % 100).astype(dtype).reshape(40, 30)
    root = _add_quality(tmp_path, near=values)
    kwargs = dict(start="2024-06-15T00:00:00", end="2024-06-15T00:00:10", **_QUALITY_WINDOW,
                  quality_filter=lambda v: v >= 50)
    eager = q.run_collection_query(root, _QUALITY_LAT, _QUALITY_LON, scheme=stare, **kwargs)
    computed = open_collection(root, scheme=stare).subset(_QUALITY_LAT, _QUALITY_LON, **kwargs).compute()
    keep = computed["matches"].values
    assert computed["quality_level"].dtype == np.float64
    assert keep.sum() > 0
    np.testing.assert_array_equal(computed["quality_level"].values[keep], eager.quality_level)
    assert np.isnan(computed["quality_level"].values[~keep]).all()


def _write_quality_arrays(tmp_path, values_by_granule):
    root = zarr.open_group(demo_store.open_repo(tmp_path / "built-collection").writable_session("main").store,
                           mode="r+")
    for name, values in values_by_granule.items():
        root[f"granules/{name}"].create_array("quality_level", data=values, chunks=(1, 20, 15))
    return root


MIXED_QUERY = dict(start="2024-06-15T00:00:00", end="2024-06-15T00:10:10", region_level=12, pixel_level=13)
MIXED_REGION = (np.array([29.9, 29.9, 30.3, 30.3]), np.array([-120.1, -119.8, -119.8, -120.1]))


def test_eager_and_lazy_quality_keep_int64_beyond_float64_precision(built_pruning_collection, tmp_path, stare):
    from virtual_swath_index.xarray import open_collection

    big = 2**53 + 1
    sources = {
        "near": np.full((1, 40, 30), big, dtype=np.int64),
        "late": np.full((1, 40, 30), 1.5, dtype=np.float32),
    }
    root = _write_quality_arrays(tmp_path, sources)
    lat, lon = MIXED_REGION
    eager = q.run_collection_query(root, lat, lon, scheme=stare, **MIXED_QUERY)
    computed = open_collection(root, scheme=stare).subset(lat, lon, **MIXED_QUERY).compute()
    keep = computed["matches"].values
    assert set(eager.producer_granule_id) == {"near", "late"}
    oracle = [sources[g][0, i, j].item()
              for g, i, j in zip(eager.producer_granule_id, eager.source_i, eager.source_j)]
    assert eager.quality_level.dtype == object
    assert list(eager.quality_level) == oracle
    assert big in oracle and 1.5 in oracle
    np.testing.assert_array_equal(computed["producer_granule_id"].values[keep], eager.producer_granule_id)
    np.testing.assert_array_equal(computed["source_i"].values[keep], eager.source_i)
    np.testing.assert_array_equal(computed["source_j"].values[keep], eager.source_j)
    assert list(computed["quality_level"].values[keep]) == oracle


@pytest.mark.parametrize(("near", "late", "expected"), [
    (np.int8, np.int16, np.int16),
    (np.int32, np.float32, np.float64),
    (np.int16, np.float32, np.float32),
    (np.int16, np.int16, np.int16),
    (np.int64, np.int64, np.int64),
])
def test_eager_quality_keeps_dtype_when_promotion_is_exact(built_pruning_collection, tmp_path, stare,
                                                           near, late, expected):
    root = _write_quality_arrays(tmp_path, {"near": np.full((1, 40, 30), 3, dtype=near),
                                   "late": np.full((1, 40, 30), 2, dtype=late)})
    lat, lon = MIXED_REGION
    eager = q.run_collection_query(root, lat, lon, scheme=stare, **MIXED_QUERY)
    assert set(eager.producer_granule_id) == {"near", "late"}
    assert eager.quality_level.dtype == np.dtype(expected)
    assert set(eager.quality_level.tolist()) == {2, 3}


def test_eager_quality_is_empty_and_typed_when_no_observation_is_selected(built_pruning_collection, tmp_path,
                                                                          stare):
    root = _write_quality_arrays(tmp_path, {n: np.full((1, 40, 30), 3, dtype=np.int16) for n in ("near", "far", "late")})
    lat, lon = MIXED_REGION
    eager = q.run_collection_query(root, lat, lon, scheme=stare, **MIXED_QUERY, quality_filter=np.array([9]))
    assert eager.quality_level.shape == (0,)
    absent = q.run_collection_query(built_pruning_collection[0], lat, lon, scheme=stare, **MIXED_QUERY)
    assert absent.quality_level is None


def _prepare(repo, snapshot, stare, **kwargs):
    from virtual_swath_index._validated_snapshot import prepare_validated_snapshot

    return prepare_validated_snapshot(repo, snapshot, scheme=stare, trust_immutable=True, **kwargs)


def _commit_edit(repo, edit):
    session = repo.writable_session("main")
    edit(zarr.open_group(session.store, mode="r+"))
    return session.commit("edit")


def test_validation_requires_explicit_immutable_storage_trust(
    built_pruning_collection, tmp_path, stare
):
    from virtual_swath_index._validated_snapshot import prepare_validated_snapshot

    repo = demo_store.open_repo(tmp_path / "built-collection")
    snapshot = repo.lookup_branch("main")
    for trust in (False, 1, None):
        with pytest.raises(ValueError, match="immutable"):
            prepare_validated_snapshot(repo, snapshot, scheme=stare, trust_immutable=trust)


def test_validation_binds_read_only_pinned_snapshot(
    built_pruning_collection, tmp_path, stare
):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    snapshot = repo.lookup_branch("main")
    advanced = _commit_edit(repo, lambda r: r["collection/index"].attrs.update({"touched": 1}))
    handle = _prepare(repo, snapshot, stare)
    assert handle.snapshot_id == snapshot != advanced
    assert handle.read_only is True
    assert "touched" not in handle.root["collection/index"].attrs
    assert "touched" in _prepare(repo, advanced, stare).root["collection/index"].attrs


def test_validation_rejects_invalid_inputs(built_pruning_collection, tmp_path, stare):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    snapshot = repo.lookup_branch("main")
    with pytest.raises(ValueError, match="non-empty"):
        _prepare(repo, "", stare)
    with pytest.raises(TypeError, match="Repository"):
        _prepare(zarr.group(), snapshot, stare)
    with pytest.raises(icechunk.InvalidInputError, match="snapshot id"):
        _prepare(repo, "main", stare)


def test_validation_rejects_malformed_committed_snapshots(built_pruning_collection, tmp_path, stare):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    original = repo.lookup_branch("main")

    def invert(root):
        root["collection/index/granule_spans"][-1] = [2, 1]

    bad_spans = _commit_edit(repo, invert)
    with pytest.raises(ConventionError, match="granule_spans"):
        _prepare(repo, bad_spans, stare)

    def break_offsets(root):
        root["collection/index/granule_span_offsets"][-1] += 1

    bad_offsets = _commit_edit(repo, break_offsets)
    with pytest.raises(ConventionError, match="granule_span_offsets"):
        _prepare(repo, bad_offsets, stare)

    def other_encoding(root):
        root["collection/index"].attrs.update(
            {"spatial_summary": {**root["collection/index"].attrs["spatial_summary"],
                                 "position_encoding": "other"}})

    bad_encoding = _commit_edit(repo, other_encoding)
    with pytest.raises(ConventionError, match="position_encoding"):
        _prepare(repo, bad_encoding, stare)

    assert _prepare(repo, original, stare).snapshot_id == original


def test_validation_scheme_mismatch_is_refused(built_pruning_collection, tmp_path, stare):
    repo = demo_store.open_repo(tmp_path / "built-collection")

    class Other:
        name = "s2"
        max_level = 30

    from virtual_swath_index._validated_snapshot import prepare_validated_snapshot

    with pytest.raises(ConventionError, match="spatial scheme differs"):
        prepare_validated_snapshot(repo, repo.lookup_branch("main"), scheme=Other(), trust_immutable=True)


def test_validated_snapshot_cannot_be_constructed_directly(built_pruning_collection, tmp_path, stare):
    from virtual_swath_index._validated_snapshot import ValidatedSnapshot

    handle = _prepare(demo_store.open_repo(tmp_path / "built-collection"),
                      demo_store.open_repo(tmp_path / "built-collection").lookup_branch("main"), stare)
    with pytest.raises(TypeError, match="prepare_validated_snapshot"):
        ValidatedSnapshot(None, None, handle.root, handle.record)


FAST_REGION = (np.array([29.9, 29.9, 30.3, 30.3]), np.array([-120.1, -119.8, -119.8, -120.1]))
MISS_REGION = (np.array([0.0, 0.0, 0.1, 0.1]), np.array([0.0, 0.1, 0.1, 0.0]))
RING_REGION = (RING_LAT, RING_LON)
NEAR_START, NEAR_END = "2024-06-15T00:00:05", "2024-06-15T00:01:40"


def _handle_for(tmp_path, stare, snapshot=None):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    return repo, _prepare(repo, snapshot or repo.lookup_branch("main"), stare)


def _plan_pair(handle, stare, region, **window):
    from virtual_swath_index.collection import _plan_collection_query

    kwargs = dict(scheme=stare, region_level=11, **window)
    strict = _plan_collection_query(handle.root, *region, **kwargs)
    fast = _plan_collection_query(handle.root, *region, validated_snapshot=handle, **kwargs)
    return strict, fast


def _assert_same_plan(strict, fast):
    assert fast.chunks == strict.chunks
    assert fast.n_granules_considered == strict.n_granules_considered
    assert fast.n_chunks_total == strict.n_chunks_total
    assert fast.chunk_masks.keys() == strict.chunk_masks.keys()
    for name, mask in strict.chunk_masks.items():
        np.testing.assert_array_equal(fast.chunk_masks[name], mask)
    np.testing.assert_array_equal(fast.region, strict.region)


def _rewrite_spans(root, keep_empty_for=None, chunk_rows=None):
    index = root["collection/index"]
    ids = [str(x) for x in index["granule_id"][:]]
    offsets = index["granule_span_offsets"][:]
    flat = index["granule_spans"][:]
    parts = [flat[offsets[i]:offsets[i + 1]] for i in range(len(ids))]
    if keep_empty_for is not None:
        parts[ids.index(keep_empty_for)] = flat[:0]
    flat = np.concatenate(parts, axis=0)
    offsets = np.concatenate(([0], np.cumsum([len(p) for p in parts]))).astype(np.int64)
    index.create_array("granule_span_offsets", data=offsets, chunks=offsets.shape, overwrite=True)
    index.create_array("granule_spans", data=flat, chunks=(chunk_rows or max(1, len(flat)), 2), overwrite=True)


WINDOWS = {
    "none": {},
    "narrow": {"start": "2024-06-15T00:00:00", "end": "2024-06-15T00:00:10"},
    "late-only": {"start": "2024-06-15T00:10:00", "end": "2024-06-15T00:11:00"},
    "first-boundary": {"start": "2024-06-14T23:00:00", "end": "2024-06-15T00:00:05"},
    "last-boundary": {"start": NEAR_END, "end": "2024-06-15T00:05:00"},
    "just-after-boundary": {"start": "2024-06-15T00:01:40.000000001", "end": "2024-06-15T00:05:00"},
}


@pytest.mark.parametrize("window, region_name, empty_near", [
    ("none", "fast", False),
    ("narrow", "ring", False),
    ("first-boundary", "fast", False),
    ("last-boundary", "fast", False),
    ("none", "miss", False),
    ("narrow", "fast", True),
    ("none", "miss", True),
])
def test_fast_plan_matches_strict_plan(built_pruning_collection, tmp_path, stare, window, region_name, empty_near):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    snapshot = repo.lookup_branch("main")
    if empty_near:
        snapshot = _commit_edit(repo, lambda root: _rewrite_spans(root, keep_empty_for="near"))
    _, handle = _handle_for(tmp_path, stare, snapshot)
    region = {"fast": FAST_REGION, "miss": MISS_REGION, "ring": RING_REGION}[region_name]
    strict, fast = _plan_pair(handle, stare, region, **WINDOWS[window])
    _assert_same_plan(strict, fast)


def test_fast_plan_keeps_empty_span_candidates(built_pruning_collection, tmp_path, stare):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    snapshot = _commit_edit(repo, lambda root: _rewrite_spans(root, keep_empty_for="near"))
    _, handle = _handle_for(tmp_path, stare, snapshot)
    _, fast = _plan_pair(handle, stare, MISS_REGION, **WINDOWS["narrow"])
    assert fast.n_granules_considered == 1
    assert list(fast.chunk_masks) == ["near"]


def test_fast_plan_agrees_with_brute_force_span_oracle(built_pruning_collection, tmp_path, stare):
    _, handle = _handle_for(tmp_path, stare)
    index = handle.root["collection/index"]
    ids = [str(x) for x in index["granule_id"][:]]
    offsets, flat = index["granule_span_offsets"][:], index["granule_spans"][:]
    bounds = index["granule_observation_time_bounds_ns"][:]
    for region in (FAST_REGION, RING_REGION, MISS_REGION):
        for window in WINDOWS.values():
            _, fast = _plan_pair(handle, stare, region, **window)
            lo = np.datetime64(window["start"], "ns").astype("int64") if "start" in window else -2**63
            hi = np.datetime64(window["end"], "ns").astype("int64") if "end" in window else 2**63 - 1
            expected = []
            for i, name in enumerate(ids):
                rows = flat[offsets[i]:offsets[i + 1]]
                in_time = bounds[i, 0] <= hi and lo <= bounds[i, 1]
                hit = any(a <= int(r[1]) and int(r[0]) <= b for a, b in fast.region for r in rows)
                if in_time and (len(rows) == 0 or hit):
                    expected.append(name)
            assert sorted(fast.chunk_masks) == sorted(expected), (region, window)
            assert fast.n_granules_considered == len(expected)


def test_fast_observations_match_strict_observations(built_pruning_collection, tmp_path, stare):
    _, handle = _handle_for(tmp_path, stare)
    kwargs = dict(scheme=stare, region_level=11, pixel_level=13)
    strict = q.run_collection_query(handle.root, *FAST_REGION, **kwargs)
    fast = q.run_collection_query(handle.root, *FAST_REGION, validated_snapshot=handle, **kwargs)
    assert len(set(strict.granule_ids)) > 1
    assert len(strict.producer_granule_id) > 0
    assert strict.granule_ids == fast.granule_ids and strict.n_chunks_selected == fast.n_chunks_selected
    for name in ("producer_granule_id", "source_i", "source_j", "lat", "lon", "observation_time_ns",
                 "sea_surface_temperature", "sst_raw", "sst_dtime_ns"):
        np.testing.assert_array_equal(getattr(fast, name), getattr(strict, name))
    for name, mask in strict.chunk_masks.items():
        np.testing.assert_array_equal(fast.chunk_masks[name], mask)


def test_fast_plan_reads_only_time_candidate_span_chunks(built_pruning_collection, tmp_path, stare, monkeypatch):
    from virtual_swath_index.collection import _plan_collection_query

    repo = demo_store.open_repo(tmp_path / "built-collection")
    snapshot = _commit_edit(repo, lambda root: _rewrite_spans(root, chunk_rows=1))
    _, handle = _handle_for(tmp_path, stare, snapshot)
    index = handle.root["collection/index"]
    ids = [str(x) for x in index["granule_id"][:]]
    offsets = index["granule_span_offsets"][:]
    n_rows = int(offsets[-1])
    late = ids.index("late")
    late_rows = set(range(int(offsets[late]), int(offsets[late + 1])))
    assert 0 < len(late_rows) < n_rows

    store_type = type(handle.root.store)
    original_get = store_type.get
    requested = []

    async def recording_get(self, key, *args, **kwargs):
        if "collection/index/granule_spans/c/" in key:
            requested.append(int(key.rsplit("/", 2)[-2]))
        return await original_get(self, key, *args, **kwargs)

    monkeypatch.setattr(store_type, "get", recording_get)
    kwargs = dict(scheme=stare, region_level=11, **WINDOWS["late-only"])
    strict = _plan_collection_query(handle.root, *FAST_REGION, **kwargs)
    assert sorted(set(requested)) == list(range(n_rows))
    requested.clear()
    fast = _plan_collection_query(handle.root, *FAST_REGION, validated_snapshot=handle, **kwargs)
    assert set(requested) == late_rows
    _assert_same_plan(strict, fast)


@pytest.mark.parametrize("chunk_rows", [2, 4, 7])
def test_fast_plan_reads_each_shared_span_chunk_once(
        built_pruning_collection, tmp_path, stare, monkeypatch, chunk_rows):
    from virtual_swath_index.collection import _plan_collection_query

    repo = demo_store.open_repo(tmp_path / "built-collection")
    snapshot = _commit_edit(repo, lambda root: _rewrite_spans(root, keep_empty_for="far", chunk_rows=chunk_rows))
    _, handle = _handle_for(tmp_path, stare, snapshot)
    index = handle.root["collection/index"]
    offsets = index["granule_span_offsets"][:]
    granule_chunks = [set(range(int(a) // chunk_rows, (int(b) - 1) // chunk_rows + 1)) if b > a else set()
                      for a, b in zip(offsets[:-1], offsets[1:])]
    assert any(len(c) > 1 for c in granule_chunks), "a candidate must cross a physical chunk boundary"
    assert any(not c for c in granule_chunks), "an empty candidate is required"
    assert sum(len(c) for c in granule_chunks) > len(set().union(*granule_chunks)), "chunks must be shared"

    store_type = type(handle.root.store)
    original_get = store_type.get
    requested = []

    async def recording_get(self, key, *args, **kwargs):
        if "collection/index/granule_spans/c/" in key:
            requested.append(int(key.rsplit("/", 2)[-2]))
        return await original_get(self, key, *args, **kwargs)

    monkeypatch.setattr(store_type, "get", recording_get)
    kwargs = dict(scheme=stare, region_level=11)
    strict = _plan_collection_query(handle.root, *FAST_REGION, **kwargs)
    requested.clear()
    fast = _plan_collection_query(handle.root, *FAST_REGION, validated_snapshot=handle, **kwargs)
    assert sorted(requested) == sorted(set().union(*granule_chunks))
    _assert_same_plan(strict, fast)


def _forged(handle, issue="original", **fields):
    """Copy of an issued handle; `issue` registers it with the original record, its own record, or not at all."""
    from virtual_swath_index._validated_snapshot import _ISSUED, ValidatedSnapshot

    forged = object.__new__(ValidatedSnapshot)
    for slot in set(ValidatedSnapshot.__slots__) - {"__weakref__"}:
        setattr(forged, slot, getattr(handle, slot))
    for slot, value in fields.items():
        setattr(forged, slot, value)
    if issue == "original":
        _ISSUED[forged] = (handle.record, handle._session, handle._root)
    elif issue == "own":
        _ISSUED[forged] = (forged._record, forged._session, forged._root)
    return forged


def _refusal_cases(handle, repo, tmp_path):
    import dataclasses

    writable = repo.writable_session("main")  # still on the validated snapshot, so only read-only-ness differs
    other_snapshot = _commit_edit(repo, lambda r: r["collection/index"].attrs.update({"x": 1}))
    other_root = zarr.open_group(repo.readonly_session(snapshot_id=handle.snapshot_id).store, mode="r")
    return {
        "independent-root": (handle, other_root),
        "unissued": (_forged(handle, issue="none"), handle.root),
        "altered-record": (_forged(handle, _record=dataclasses.replace(handle.record, scheme_name="x")), handle.root),
        "missing-record": (_forged(handle, _record=None), handle.root),
        "changed-snapshot": (_forged(handle, "own", _record=dataclasses.replace(handle.record, snapshot_id=other_snapshot)),
                             handle.root),
        "validator-version": (_forged(handle, "own", _record=dataclasses.replace(handle.record, validator_version=0)),
                              handle.root),
        "index-path": (_forged(handle, "own", _record=dataclasses.replace(handle.record, index_path="elsewhere")),
                       handle.root),
        "writable": (_forged(handle, "own", _session=writable), handle.root),
        "not-a-handle": (object(), handle.root),
    }


@pytest.mark.parametrize("case", ["independent-root", "unissued", "altered-record", "missing-record", "changed-snapshot",
                                  "validator-version", "index-path", "writable", "not-a-handle"])
def test_fast_plan_refuses_unusable_handles(built_pruning_collection, tmp_path, stare, case):
    from virtual_swath_index.collection import _plan_collection_query

    repo, handle = _handle_for(tmp_path, stare)
    bad, root = _refusal_cases(handle, repo, tmp_path)[case]
    with pytest.raises(ConventionError, match="validated snapshot"):
        _plan_collection_query(root, *FAST_REGION, scheme=stare, region_level=11, validated_snapshot=bad)
    with pytest.raises(ConventionError, match="validated snapshot"):
        q.run_collection_query(root, *FAST_REGION, scheme=stare, region_level=11, pixel_level=13,
                               validated_snapshot=bad)


def test_fast_plan_refuses_wrong_scheme_and_record_scheme(built_pruning_collection, tmp_path, stare):
    import dataclasses
    from virtual_swath_index.collection import _plan_collection_query

    repo, handle = _handle_for(tmp_path, stare)
    bad = _forged(handle, "own", _record=dataclasses.replace(handle.record, scheme_name="s2"))
    with pytest.raises(ConventionError, match="validated snapshot"):
        _plan_collection_query(handle.root, *FAST_REGION, scheme=stare, region_level=11, validated_snapshot=bad)
    bad = _forged(handle, "own", _record=dataclasses.replace(handle.record, encoding="other"))
    with pytest.raises(ConventionError, match="validated snapshot"):
        _plan_collection_query(handle.root, *FAST_REGION, scheme=stare, region_level=11, validated_snapshot=bad)


def test_fast_plan_refuses_corrupt_candidate_cover(built_pruning_collection, tmp_path, stare):
    from virtual_swath_index.collection import _plan_collection_query

    repo = demo_store.open_repo(tmp_path / "built-collection")

    def corrupt(root):
        root["granules/near/dggs_chunk_covers/g0"].create_array(
            "extent", data=np.zeros((1, 2), dtype=np.int8), overwrite=True)

    snapshot = _commit_edit(repo, corrupt)
    _, handle = _handle_for(tmp_path, stare, snapshot)
    kwargs = dict(scheme=stare, region_level=11, **WINDOWS["narrow"])
    with pytest.raises(ConventionError, match="invalid chunk covers"):
        _plan_collection_query(handle.root, *FAST_REGION, **kwargs)
    with pytest.raises(ConventionError, match="invalid chunk covers"):
        _plan_collection_query(handle.root, *FAST_REGION, validated_snapshot=handle, **kwargs)
    late_only = dict(scheme=stare, region_level=11, **WINDOWS["late-only"])
    _plan_collection_query(handle.root, *FAST_REGION, validated_snapshot=handle, **late_only)


@pytest.mark.parametrize("defect", ["candidate-span", "offsets"])
def test_fast_plan_revalidates_what_it_reads_from_an_unvalidated_snapshot(
        built_pruning_collection, tmp_path, stare, monkeypatch, defect):
    from virtual_swath_index import _validated_snapshot
    from virtual_swath_index.collection import _plan_collection_query

    repo = demo_store.open_repo(tmp_path / "built-collection")

    def corrupt(root):
        index = root["collection/index"]
        if defect == "offsets":
            index["granule_span_offsets"][-1] += 1
        else:
            ids = [str(x) for x in index["granule_id"][:]]
            row = int(index["granule_span_offsets"][ids.index("late")])
            index["granule_spans"][row] = [2, 1]

    snapshot = _commit_edit(repo, corrupt)
    monkeypatch.setattr(_validated_snapshot, "_read_collection_index", lambda index: None)
    handle = _prepare(repo, snapshot, stare)
    monkeypatch.undo()
    expected = "granule_span_offsets" if defect == "offsets" else "granule_spans is invalid for granule"
    with pytest.raises(ConventionError, match=expected):
        _plan_collection_query(handle.root, *FAST_REGION, scheme=stare, region_level=11,
                               validated_snapshot=handle, **WINDOWS["late-only"])
    if defect == "candidate-span":
        _plan_collection_query(handle.root, *FAST_REGION, scheme=stare, region_level=11,
                               validated_snapshot=handle, **WINDOWS["narrow"])


@pytest.mark.parametrize("slot", ["_root", "_session"])
def test_fast_plan_refuses_handle_whose_root_or_session_was_swapped(
        built_pruning_collection, tmp_path, stare, slot):
    from virtual_swath_index.collection import _plan_collection_query

    repo, handle = _handle_for(tmp_path, stare)
    advanced = _commit_edit(repo, lambda r: r["collection/index"].attrs.update({"touched": 1}))
    other = _prepare(repo, advanced, stare)
    setattr(handle, slot, getattr(other, slot))
    with pytest.raises(ConventionError, match="validated snapshot"):
        _plan_collection_query(other.root, *FAST_REGION, scheme=stare, region_level=11,
                               validated_snapshot=handle)


def _set_column(name, make):
    def edit(root):
        index = root["collection/index"]
        old = index[name][:]
        new = make(old)
        index.create_array(name, data=new, chunks=new.shape, overwrite=True)

    return edit


BOUNDS = "granule_observation_time_bounds_ns"
MALFORMED_INDEX_COLUMNS = {
    "float-bounds": (BOUNDS, lambda old: np.array([[0.5, 1.5]] * len(old)), "must be int64"),
    "inverted-bounds": (BOUNDS, lambda old: np.concatenate([[[5, 3]], old[1:]]).astype(np.int64),
                        "inverted interval"),
    "2d-ids": ("granule_id", lambda old: old[:, None], "one-dimensional"),
    "2d-paths": ("group_path", lambda old: old[:, None], "one-dimensional"),
}


@pytest.mark.parametrize("defect", list(MALFORMED_INDEX_COLUMNS))
def test_malformed_granule_columns_are_refused_by_strict_prepare_and_fast(
        built_pruning_collection, tmp_path, stare, monkeypatch, defect):
    from virtual_swath_index import _validated_snapshot
    from virtual_swath_index.collection import _plan_collection_query

    name, make, message = MALFORMED_INDEX_COLUMNS[defect]
    repo = demo_store.open_repo(tmp_path / "built-collection")
    snapshot = _commit_edit(repo, _set_column(name, make))
    root = zarr.open_group(repo.readonly_session(snapshot_id=snapshot).store, mode="r")
    kwargs = dict(scheme=stare, region_level=11)
    with pytest.raises(ConventionError, match=f"collection index.*{message}"):
        _plan_collection_query(root, *FAST_REGION, **kwargs)
    with pytest.raises(ConventionError, match=f"collection index.*{message}"):
        _prepare(repo, snapshot, stare)
    monkeypatch.setattr(_validated_snapshot, "_read_collection_index", lambda index: None)
    handle = _prepare(repo, snapshot, stare)
    monkeypatch.undo()
    with pytest.raises(ConventionError, match=f"collection index.*{message}"):
        _plan_collection_query(handle.root, *FAST_REGION, validated_snapshot=handle, **kwargs)


def test_empty_time_sentinel_and_valid_columns_are_accepted(built_pruning_collection, tmp_path, stare):
    repo = demo_store.open_repo(tmp_path / "built-collection")
    sentinel = np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).min], dtype=np.int64)

    def set_sentinel(root):
        index = root["collection/index"]
        ids = [str(x) for x in index["granule_id"][:]]
        index[BOUNDS][ids.index("far")] = sentinel

    snapshot = _commit_edit(repo, set_sentinel)
    _, handle = _handle_for(tmp_path, stare, snapshot)
    strict, fast = _plan_pair(handle, stare, FAST_REGION)
    _assert_same_plan(strict, fast)
    assert "far" not in strict.chunk_masks
    assert "near" in strict.chunk_masks


def _live_s2_notebook_cell():
    from pathlib import Path

    notebook = json.loads((Path(__file__).resolve().parents[1] / "notebooks/chunk-covers.ipynb").read_text())
    return "".join(next(cell["source"] for cell in notebook["cells"]
                        if "s2-live-comparison" in cell.get("metadata", {}).get("tags", [])))


def test_s2_notebook_skips_without_built_stores(tmp_path, monkeypatch, capsys):
    work = tmp_path / "notebooks"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(cli, "edl_token", lambda: pytest.fail("must not authenticate without stores"))
    exec(_live_s2_notebook_cell(), {})
    assert "Build both" in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["s2geometry", "credentials"])
def test_s2_notebook_skips_missing_optional_prerequisites(tmp_path, monkeypatch, capsys, missing):
    import importlib.util

    work = tmp_path / "notebooks"
    work.mkdir()
    for scheme in ("stare", "s2"):
        (tmp_path / f"sst-three-{scheme}").mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if missing == "s2geometry" else object())
    monkeypatch.setattr(cli, "edl_token", lambda: None)
    exec(_live_s2_notebook_cell(), {})
    assert ("s2geometry" if missing == "s2geometry" else "Earthdata") in capsys.readouterr().out


def test_s2_notebook_runs_same_live_query_for_both_schemes(tmp_path, monkeypatch, capsys):
    import importlib.util
    from types import SimpleNamespace

    from virtual_swath_index import collection, schemes
    from virtual_swath_index.demo import notebook

    work = tmp_path / "notebooks"
    work.mkdir()
    for name in ("stare", "s2"):
        (tmp_path / f"sst-three-{name}").mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(cli, "edl_token", lambda: "configured")
    monkeypatch.setattr(notebook, "open_day", lambda path: SimpleNamespace(root=path.name))
    monkeypatch.setattr(schemes, "get", lambda name: SimpleNamespace(name=name))
    calls = []

    def run(root, lat, lon, **kwargs):
        calls.append((root, lat, lon, kwargs))
        return SimpleNamespace(n_granules_considered=2, n_chunks_selected=2, lat=np.zeros(3),
                               stored_bytes_by_array={"sst": 100}, query_seconds=1.5)

    monkeypatch.setattr(collection, "run_collection_query", run)
    exec(_live_s2_notebook_cell(), {})
    assert [call[0] for call in calls] == ["sst-three-stare", "sst-three-s2"]
    assert [call[3]["scheme"].name for call in calls] == ["stare", "s2"]
    for _, lat, lon, kwargs in calls:
        assert lat == [-38, -38, -34, -34] and lon == [12.5, 13.5, 13.5, 12.5]
        assert kwargs["start"] == "2024-06-15T00:04:00Z"
        assert kwargs["end"] == "2024-06-15T00:06:00Z"
        assert kwargs["region_level"] == 12 and kwargs["pixel_level"] == 13
    assert "STARE" in capsys.readouterr().out
