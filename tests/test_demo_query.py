import subprocess
import sys

import numpy as np
import pytest
import zarr

from virtualizarr_dggs import query as q
from virtualizarr_dggs.covers import ChunkCovers
from virtualizarr_dggs.demo import cli
from virtualizarr_dggs.demo import query as demo_query
from virtualizarr_dggs.demo import store as demo_store

ARR = "sea_surface_temperature"
# A corner ring, not the swath's centre: native_store's domain (~0.24 x 0.31 deg) is small enough that a
# centred ring falls inside a single region-level-10/11 cell and matches every chunk; a corner ring leaves
# the far chunks out of the region cells, giving the partial selection the assertions below require.
RING_LAT = np.array([30.00, 30.00, 30.02, 30.02])
RING_LON = np.array([-120.0, -119.98, -119.98, -120.0])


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
# this ordering is needed to make the `min` mutation in Step 5 observably wrong.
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
    lat_all, lon_all = root["lat"][:], root["lon"][:]
    expected_kept = q.pixels_in_region(lat_all, lon_all, region, scheme=stare, level=max(region_level, pixel_level))
    assert rep.pixels_kept == int(expected_kept.sum())
    assert rep.bytes_fetched == sum(q.fetched_bytes(root[n], mask.reshape(root[n].cdata_shape)) for n in (ARR, "lat", "lon")) > 0
    assert 0 < rep.pixels_kept <= rep.pixels_fetched
    assert rep.bytes_kept == rep.pixels_kept * root[ARR].dtype.itemsize
    assert rep.bytes_decoded == rep.pixels_fetched * root[ARR].dtype.itemsize
    assert rep.overfetch == rep.bytes_decoded / rep.bytes_kept >= 1.0
    assert rep.query_seconds >= 0.0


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

    region_lat = np.array([29.97, 29.97, 30.02, 30.02])
    region_lon = np.array([-120.02, -119.96, -119.96, -120.02])
    result = demo_query.run_collection_query(
        root,
        region_lat,
        region_lon,
        start_ns=reference_ns,
        end_ns=reference_ns + 1_500_000_000,
        scheme=stare,
        region_level=11,
        pixel_level=13,
        array=ARR,
    )

    assert tuple(result.granule_ids) == ("g0",)
    assert result.n_granules_considered == 2
    assert result.n_observations == 3
    np.testing.assert_array_equal(result.sea_surface_temperature, np.array([290, 291, 292], dtype=np.float64))
    np.testing.assert_array_equal(result.source_i, np.array([0, 0, 1], dtype=np.int64))
    np.testing.assert_array_equal(result.source_j, np.array([0, 1, 0], dtype=np.int64))
    np.testing.assert_array_equal(
        result.observation_time_ns,
        np.array([reference_ns, reference_ns + 1_000_000_000, reference_ns + 1_000_000_000], dtype=np.int64),
    )

    decoded = demo_query.run_collection_query(
        root,
        region_lat,
        region_lon,
        start_ns=reference_ns,
        end_ns=reference_ns + 1_500_000_000,
        scheme=stare,
        region_level=11,
        pixel_level=13,
        array=ARR,
        decode_sst=True,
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

    from zarr.core.array import Array

    original_getitem = Array.__getitem__
    reads = []

    def tracked_getitem(self, selection):
        reads.append((str(self.path), selection))
        return original_getitem(self, selection)

    monkeypatch.setattr(Array, "__getitem__", tracked_getitem)

    demo_query.run_collection_query(
        root,
        np.array([29.97, 29.97, 30.02, 30.02]),
        np.array([-120.02, -119.96, -119.96, -120.02]),
        start_ns=reference_ns,
        end_ns=reference_ns,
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
    region_lat = np.array([29.97, 29.97, 30.02, 30.02])
    region_lon = np.array([-120.02, -119.96, -119.96, -120.02])

    def point_in_ring(point_lat, point_lon):
        inside = False
        for (lat_a, lon_a), (lat_b, lon_b) in zip(
            zip(region_lat, region_lon, strict=True),
            zip(np.roll(region_lat, -1), np.roll(region_lon, -1), strict=True),
        ):
            if (lon_a > point_lon) != (lon_b > point_lon):
                crossing_lat = lat_a + (point_lon - lon_a) * (lat_b - lat_a) / (lon_b - lon_a)
                if point_lat < crossing_lat:
                    inside = not inside
        return inside

    start_ns = reference_ns
    end_ns = reference_ns + 1_000_000_000
    expected = []
    for i in range(lat.shape[0]):
        for j in range(lon.shape[1]):
            if sst[i, j] == -32768 or dtime[i, j] == -32768:
                continue
            observation_ns = reference_ns + int(dtime[i, j]) * 1_000_000_000
            if point_in_ring(float(lat[i, j]), float(lon[i, j])) and start_ns <= observation_ns <= end_ns:
                expected.append((i, j, int(sst[i, j]), int(observation_ns)))

    result = demo_query.run_collection_query(
        root,
        region_lat,
        region_lon,
        start_ns=start_ns,
        end_ns=end_ns,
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

    with pytest.raises(demo_query.ConventionError, match="lat.*shape/chunks"):
        demo_query.run_collection_query(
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

    def build(path, granules, *, open_fn, token, scheme, level, dilation_level):
        seen.update(path=path, granules=granules, open_fn=open_fn, token=token, scheme=scheme,
                    level=level, dilation_level=dilation_level)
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
    output = capsys.readouterr().out
    assert all(name in output for name in cli.inputs.DEMO_GRANULE_NAMES)


def test_cli_collection_build_reports_missing_inventory(monkeypatch, tmp_path, capsys):
    def missing():
        raise LookupError("CMR did not return a required demo granule")

    monkeypatch.setattr(cli.inputs, "find_demo_collection", missing)

    code = cli.main(["collection-build", "--repo", str(tmp_path / "repo")])

    assert code == 2
    assert "required demo granule" in capsys.readouterr().err


def test_bare_module_invocation_still_runs_inputs_help():
    proc = subprocess.run([sys.executable, "-m", "virtualizarr_dggs.demo", "--help"], capture_output=True, text=True)
    assert (
        proc.returncode == 0
        and "inputs" in proc.stdout
        and "build" in proc.stdout
        and "collection-build" in proc.stdout
        and "query" in proc.stdout
    )


@pytest.mark.network
def test_build_and_query_real_granule(tmp_path, stare):
    from virtualizarr_dggs.demo.inputs import DEFAULT_TEMPORAL, find_granules, open_virtual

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
    from virtualizarr_dggs.demo.inputs import find_demo_collection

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
    from virtualizarr_dggs.demo.inputs import find_demo_collection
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

    ring_lat = np.array([-27.835845947265625, -27.835845947265625,
                         -23.835845947265625, -23.835845947265625])
    ring_lon = np.array([14.069015502929688, 18.069015502929688,
                         18.069015502929688, 14.069015502929688])
    start_ns = np.datetime64("2024-06-15T00:00:00", "ns").astype(np.int64)
    end_ns = np.datetime64("2024-06-15T00:10:30", "ns").astype(np.int64)

    original_getitem = Array.__getitem__
    reads = []

    def tracked_getitem(self, selection):
        reads.append((str(self.path), selection))
        return original_getitem(self, selection)

    monkeypatch.setattr(Array, "__getitem__", tracked_getitem)
    try:
        result = demo_query.run_collection_query(
            root,
            ring_lat,
            ring_lon,
            start_ns=int(start_ns),
            end_ns=int(end_ns),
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

    def point_in_ring(lat, lon):
        inside = False
        for (lat_a, lon_a), (lat_b, lon_b) in zip(
            zip(ring_lat, ring_lon, strict=True),
            zip(np.roll(ring_lat, -1), np.roll(ring_lon, -1), strict=True),
        ):
            if (lon_a > lon) != (lon_b > lon):
                crossing_lat = lat_a + (lon - lon_a) * (lat_b - lat_a) / (lon_b - lon_a)
                if lat < crossing_lat:
                    inside = not inside
        return inside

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
        for i in range(sst.shape[-2]):
            for j in range(sst.shape[-1]):
                if not np.isfinite(lat[i, j]) or not np.isfinite(lon[i, j]):
                    continue
                if sst[0, i, j] == sst_fill or dtime[0, i, j] == dtime_fill:
                    continue
                observation_ns = reference_ns + int(dtime[0, i, j]) * 1_000_000_000
                if (start_ns <= observation_ns <= end_ns
                        and point_in_ring(float(lat[i, j]), float(lon[i, j]))):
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
    assert len(expected - observed) == 0
    assert result.n_granules_considered == 1
    assert result.n_granules_selected == 1
    assert result.n_chunks_total == 4
    assert result.n_chunks_selected == 2
