from types import SimpleNamespace

import numpy as np
import pytest
import zarr
from zarr.core.sync import sync

from virtualizarr_dggs.convention import ConventionError
from virtualizarr_dggs.covers import ChunkCovers
from virtualizarr_dggs.demo import store as demo_store

ARR = "sea_surface_temperature"


def test_add_covers_writes_openable_covers_and_reports_sizes(native_store, stare):
    repo, _ = native_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    covers, rep = demo_store.add_covers(root, scheme=stare, level=8, dilation_level=11, arrays=(ARR,))
    session.commit("covers")
    ro = zarr.open_group(repo.readonly_session("main").store, mode="r")
    again = ChunkCovers.open(ro, ARR)
    np.testing.assert_array_equal(again.ranges, covers.ranges)
    np.testing.assert_array_equal(again.offsets, covers.offsets)
    assert rep.n_chunks == 12 == covers.meta.n_chunks()
    assert rep.n_intervals == covers.ranges.shape[0] > 0
    assert rep.max_intervals == max(covers.chunk(k).shape[0] for k in range(12))
    arr = ro[ARR]
    keys = [f"{ARR}/c/{i}/{j}" for i in range(3) for j in range(4)]
    assert rep.manifest_bytes == sum(sync(arr.store.getsize(k)) for k in keys) > 0
    assert rep.build_seconds >= 0.0


def test_add_covers_ignores_finite_geolocation_fill_values(native_store, stare):
    repo, _ = native_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    for name in ("lat", "lon"):
        root[name].attrs["_FillValue"] = -999.0
        root[name][7, :10] = -999.0
    covers, _ = demo_store.add_covers(root, scheme=stare, level=12, dilation_level=14, arrays=(ARR,))
    lat_all, lon_all = root["lat"][:], root["lon"][:]
    lat_all[7, :10] = lon_all[7, :10] = np.nan
    expected = ChunkCovers.build(lat_all, lon_all, root[ARR].chunks, scheme=stare,
                                 level=12, dilation_level=14, arrays=(ARR,))
    np.testing.assert_array_equal(covers.chunk(0), expected.chunk(0))
    lat, lon = root["lat"][:7, :10], root["lon"][:7, :10]
    from virtualizarr_dggs import spans
    pixel_spans = stare.spans(stare.cells(lat.ravel(), lon.ravel(), 14))
    assert spans.contains(covers.chunk(0), pixel_spans).all()


def test_add_covers_rejects_arrays_with_different_chunking(native_store, stare):
    repo, _ = native_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    root.create_array("odd", shape=(24, 32), chunks=(4, 4), dtype="i2")
    with pytest.raises(ValueError, match="chunk"):
        demo_store.add_covers(root, scheme=stare, level=8, dilation_level=11, arrays=(ARR, "odd"))


def test_add_covers_requires_2d_geolocation(native_store, stare):
    repo, _ = native_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    root.create_array("lat1", shape=(24,), chunks=(8,), dtype="f8")
    with pytest.raises(ValueError, match="2-D"):
        demo_store.add_covers(root, scheme=stare, level=8, dilation_level=11, arrays=(ARR,),
                              geolocation=("lat1", "lon"))


def test_add_covers_accepts_the_l2p_time_leading_layout(native_store_l2p, stare):
    repo, _ = native_store_l2p
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    covers, rep = demo_store.add_covers(root, scheme=stare, level=8, dilation_level=11, arrays=(ARR,))
    assert covers.meta.array_shape == (1, 24, 32) and covers.meta.chunk_shape == (1, 8, 10)
    assert rep.n_chunks == 12
    keys = [f"{ARR}/c/0/{i}/{j}" for i in range(3) for j in range(4)]
    assert rep.manifest_bytes == sum(sync(root[ARR].store.getsize(k)) for k in keys) > 0


def test_add_covers_rejects_a_leading_axis_of_size_two(tmp_path, stare):
    import icechunk
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "r")))
    session = repo.writable_session("main")
    root = zarr.group(store=session.store, overwrite=True)
    for name in ("lat", "lon"):
        root.create_array(name, shape=(24, 32), chunks=(8, 10), dtype="f8")
    root.create_array(ARR, shape=(2, 24, 32), chunks=(1, 8, 10), dtype="i2")
    with pytest.raises(ConventionError, match="leading"):
        demo_store.add_covers(root, scheme=stare, level=8, dilation_level=11, arrays=(ARR,))


def test_add_covers_rejects_geolocation_chunked_differently_from_the_data(native_store, stare):
    repo, _ = native_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    root.create_array("lat2", shape=(24, 32), chunks=(4, 4), dtype="f8")
    with pytest.raises(ConventionError, match="lat2.*chunks"):
        demo_store.add_covers(root, scheme=stare, level=8, dilation_level=11, arrays=(ARR,),
                              geolocation=("lat2", "lon"))


def test_add_covers_names_a_missing_geolocation_array(native_store, stare):
    repo, _ = native_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    with pytest.raises(ConventionError, match="nope"):
        demo_store.add_covers(root, scheme=stare, level=8, dilation_level=11, arrays=(ARR,),
                              geolocation=("nope", "lon"))


def test_create_repo_registers_header_less_podaac_container(tmp_path):
    repo = demo_store.create_repo(tmp_path / "r")
    cont = repo.config.get_virtual_chunk_container(demo_store.PODAAC_HTTPS)
    assert cont is not None
    assert "Authorization" not in repr(cont)


def test_open_repo_with_token_never_persists_it(tmp_path):
    demo_store.create_repo(tmp_path / "r")
    repo = demo_store.open_repo(tmp_path / "r", token="SECRET-TOKEN")
    # icechunk redacts header *values* in repr/attribute access everywhere (by design), so the
    # literal token is never observable from Python even in memory; assert the header *key* is
    # present instead -- that's the strongest in-memory signal available for "token is wired in".
    assert "Authorization" in repr(repo.config.get_virtual_chunk_container(demo_store.PODAAC_HTTPS))
    on_disk = b"".join(p.read_bytes() for p in (tmp_path / "r").rglob("*") if p.is_file())
    assert b"SECRET-TOKEN" not in on_disk
    reopened = demo_store.open_repo(tmp_path / "r")
    assert "Authorization" not in repr(reopened.config.get_virtual_chunk_container(demo_store.PODAAC_HTTPS))


def test_committing_through_a_token_opened_repo_never_persists_the_token(tmp_path):
    demo_store.create_repo(tmp_path / "r")
    repo = demo_store.open_repo(tmp_path / "r", token="SECRET-TOKEN")
    session = repo.writable_session("main")
    root = zarr.group(store=session.store, overwrite=True)
    root.create_array("x", shape=(4,), chunks=(2,), dtype="i2")[:] = np.arange(4, dtype="i2")
    session.commit("write with token-opened repo")
    on_disk = b"".join(p.read_bytes() for p in (tmp_path / "r").rglob("*") if p.is_file())
    assert len(on_disk) > 0 and b"SECRET-TOKEN" not in on_disk
    reopened = demo_store.open_repo(tmp_path / "r")
    assert "Authorization" not in repr(reopened.config.get_virtual_chunk_container(demo_store.PODAAC_HTTPS))


def test_open_repo_with_token_refuses_repo_without_container(tmp_path):
    import icechunk
    icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "plain")))
    with pytest.raises(ValueError, match="container"):
        demo_store.open_repo(tmp_path / "plain", token="x")


def _collection_dataset(time, shape, *, leading=1):
    import xarray as xr
    import virtualizarr  # noqa: F401 - registers Dataset.vz

    nj, ni = shape
    sst = np.full((leading, nj, ni), 290, dtype=np.int16)
    offsets = np.zeros_like(sst)
    lat = np.arange(nj * ni, dtype=np.float32).reshape(shape)
    lon = lat + 10
    return xr.Dataset(
        {
            ARR: (("time", "nj", "ni"), sst),
            "sst_dtime": (("time", "nj", "ni"), offsets, {"units": "seconds", "_FillValue": -32768}),
            "lat": (("nj", "ni"), lat),
            "lon": (("nj", "ni"), lon),
        },
        coords={"time": np.repeat(np.datetime64(time, "ns"), leading)},
    )


def _collection_refs(names):
    from virtualizarr_dggs.demo.inputs import GranuleRef

    return [
        GranuleRef(
            short_name="MODIS_A-JPL-L2P-v2019.0",
            name=name,
            https_url=f"https://example.test/{name}.nc",
            s3_url=None,
            size=None,
        )
        for name in names
    ]


def test_build_collection_store_preserves_granule_groups_and_ordered_metadata(tmp_path, stare):
    names = ("g0", "g1", "g2")
    shapes = {"g0": (4, 6), "g1": (5, 7), "g2": (6, 8)}
    times = {
        "g0": "2024-06-15T00:00:00",
        "g1": "2024-06-15T00:05:00",
        "g2": "2024-06-15T00:10:00",
    }
    datasets = {name: _collection_dataset(times[name], shapes[name]) for name in names}
    offsets = np.arange(24, dtype=np.int16).reshape(1, 4, 6)
    offsets[0, -1, -1] = -32768
    datasets["g0"]["sst_dtime"].data[...] = offsets
    datasets["g2"]["sst_dtime"].data[...] = -32768
    path = tmp_path / "collection"

    with pytest.warns(UserWarning, match="entirely non-virtual"):
        report = demo_store.build_collection_store(
            path, _collection_refs(names), open_fn=lambda ref: datasets[ref.name],
            scheme=stare, level=8, dilation_level=11,
        )

    root = zarr.open_group(demo_store.open_repo(path).readonly_session("main").store, mode="r")
    index = root["collection/index"]
    assert tuple(report.granule_ids) == names
    assert tuple(report.group_paths) == tuple(f"granules/{name}" for name in names)
    assert [str(value) for value in index["granule_id"][:]] == list(names)
    assert [str(value) for value in index["group_path"][:]] == [f"granules/{name}" for name in names]
    expected_times = [np.datetime64(times[name], "ns").astype(np.int64) for name in names]
    np.testing.assert_array_equal(index["reference_time_ns"][:], expected_times)
    np.testing.assert_array_equal(
        index["granule_observation_time_bounds_ns"][0],
        [expected_times[0], expected_times[0] + 22_000_000_000],
    )
    np.testing.assert_array_equal(
        index["granule_observation_time_bounds_ns"][2],
        [np.iinfo(np.int64).max, np.iinfo(np.int64).min],
    )
    assert index.attrs["version"] == "2"
    assert index.attrs["spatial_summary"] == {
        "scheme": "stare", "position_encoding": "sid_span_v1"
    }
    assert index.attrs["time_summary"]["units"] == "nanoseconds since 1970-01-01T00:00:00Z"
    assert index.attrs["time_summary"]["no_observations"] == [
        np.iinfo(np.int64).max, np.iinfo(np.int64).min
    ]
    span_offsets = index["granule_span_offsets"][:]
    span_counts = index["granule_span_count"][:]
    assert list(span_offsets[1:] - span_offsets[:-1]) == list(span_counts)
    for name in names:
        group = root[f"granules/{name}"]
        assert group.attrs["producer_granule_id"] == name
        assert group[ARR].shape == (1, *shapes[name])
        assert group["sst_dtime"].shape == (1, *shapes[name])
        assert group["lat"].shape == group["lon"].shape == shapes[name]
        covers = ChunkCovers.open(group, ARR)
        assert ChunkCovers.open(group, "sst_dtime").meta == covers.meta
        assert covers.meta.arrays == (ARR, "sst_dtime")
        assert covers.meta.array_shape == group[ARR].shape
        assert covers.meta.chunk_shape == group[ARR].chunks
        time_bounds = group["dggs_chunk_covers/g0/time_bounds_ns"][:]
        assert time_bounds.shape == (covers.meta.n_chunks(), 2)
        if name == "g2":
            np.testing.assert_array_equal(
                time_bounds,
                np.tile([np.iinfo(np.int64).max, np.iinfo(np.int64).min], (covers.meta.n_chunks(), 1)),
            )
        i = names.index(name)
        start, stop = span_offsets[i:i + 2]
        np.testing.assert_array_equal(index["granule_spans"][start:stop], covers.extent)


def test_build_collection_store_rejects_non_seconds_observation_offsets_before_repo_creation(tmp_path):
    dataset = _collection_dataset("2024-06-15T00:00:00", (4, 6))
    dataset["sst_dtime"].attrs["units"] = "milliseconds"
    path = tmp_path / "invalid"

    with pytest.raises(ConventionError, match="seconds"):
        demo_store.build_collection_store(path, _collection_refs(("g0",)), open_fn=lambda _: dataset)

    assert not path.exists()


def test_build_collection_store_rejects_invalid_cover_level_before_repo_creation(tmp_path, stare):
    dataset = _collection_dataset("2024-06-15T00:00:00", (4, 6))
    path = tmp_path / "invalid"

    with pytest.raises(ConventionError, match="level"):
        demo_store.build_collection_store(
            path, _collection_refs(("g0",)), open_fn=lambda _: dataset, scheme=stare, level=99
        )

    assert not path.exists()


def test_build_collection_store_rejects_missing_geolocation_before_repo_creation(tmp_path):
    from virtualizarr_dggs.convention import ConventionError

    name = "g0"
    dataset = _collection_dataset("2024-06-15T00:00:00", (4, 6)).drop_vars("lat")
    path = tmp_path / "invalid"

    with pytest.raises(ConventionError, match="lat"):
        demo_store.build_collection_store(
            path, _collection_refs((name,)), open_fn=lambda _: dataset
        )

    assert not path.exists()


def test_build_collection_store_rejects_mismatched_geolocation_chunks_before_repo_creation(tmp_path):
    from virtualizarr_dggs.convention import ConventionError

    name = "g0"
    class SourceArray:
        def __init__(self, dims, shape, chunks, values=None):
            self.dims = dims
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = values.dtype if values is not None else np.dtype("int16")
            self.attrs = {}
            self.data = SimpleNamespace(metadata=SimpleNamespace(chunks=chunks))
            self.values = values

    class SourceDataset(dict):
        sizes = {"time": 1}

        def __init__(self, **variables):
            super().__init__(variables)

            def write_group(store, *, group):
                zarr.open_group(store, mode="a").create_group(group)

            self.vz = SimpleNamespace(to_icechunk=write_group)

    dataset = SourceDataset(
        sea_surface_temperature=SourceArray(("time", "nj", "ni"), (1, 8, 12), (1, 4, 6)),
        sst_dtime=SourceArray(("time", "nj", "ni"), (1, 8, 12), (1, 4, 6)),
        lat=SourceArray(("nj", "ni"), (8, 12), (2, 6)),
        lon=SourceArray(("nj", "ni"), (8, 12), (4, 6)),
        time=SourceArray(
            ("time",), (1,), (1,), np.array(["2024-06-15T00:00:00"], dtype="datetime64[ns]")
        ),
    )
    dataset["sst_dtime"].attrs["units"] = "seconds"
    path = tmp_path / "invalid"

    with pytest.raises(ConventionError, match="chunks"):
        demo_store.build_collection_store(
            path, _collection_refs((name,)), open_fn=lambda _: dataset
        )

    assert not path.exists()


def test_build_collection_store_rejects_non_singleton_time_before_repo_creation(tmp_path):
    from virtualizarr_dggs.convention import ConventionError

    name = "g0"
    dataset = _collection_dataset("2024-06-15T00:00:00", (4, 6), leading=2)
    time = np.datetime64("2024-06-15T00:00:00", "ns")
    dataset = dataset.assign_coords(time=np.array([time, time + np.timedelta64(1, "m")]))
    path = tmp_path / "invalid"

    with pytest.raises(ConventionError, match="singleton"):
        demo_store.build_collection_store(
            path, _collection_refs((name,)), open_fn=lambda _: dataset
        )

    assert not path.exists()


@pytest.mark.parametrize("name", ["../escape", "", "."])
def test_build_collection_store_rejects_unsafe_group_paths_before_repo_creation(tmp_path, name):
    from virtualizarr_dggs.convention import ConventionError

    path = tmp_path / "invalid"
    opened = []
    with pytest.raises(ConventionError, match="path-safe"):
        demo_store.build_collection_store(
            path,
            _collection_refs((name,)),
            open_fn=lambda ref: opened.append(ref.name) or _collection_dataset("2024-06-15T00:00:00", (4, 6)),
        )
    assert not path.exists()
    assert opened == []


def test_build_collection_store_rejects_duplicate_granule_ids_before_repo_creation(tmp_path):
    from virtualizarr_dggs.convention import ConventionError

    ref = _collection_refs(("g0",))[0]
    dataset = _collection_dataset("2024-06-15T00:00:00", (4, 6))
    path = tmp_path / "invalid"

    with pytest.raises(ConventionError, match="duplicate"):
        demo_store.build_collection_store(path, (ref, ref), open_fn=lambda _: dataset)

    assert not path.exists()
