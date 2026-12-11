import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import zarr
from zarr.core.sync import sync

from virtual_swath_index.convention import ConventionError
from virtual_swath_index.covers import ChunkCovers
from virtual_swath_index.demo import store as demo_store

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
    from virtual_swath_index import spans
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
    from virtual_swath_index.demo.inputs import GranuleRef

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
        "scheme": "stare", "position_encoding": "sid_span_v1", "level": 8, "dilation_level": 11,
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


def test_collection_build_streams_and_closes_each_dataset(tmp_path, stare, monkeypatch):
    refs = _collection_refs(("g0", "g1", "g2"))
    events = []
    original_write = demo_store.write_virtual

    def open_one(ref):
        events.append(("open", ref.name))
        ds = _collection_dataset("2024-06-15T00:00:00", (4, 6))
        ds.set_close(lambda: events.append(("close", ref.name)))
        return ds

    def write_one(dataset, session, *, group):
        events.append(("write", group.split("/")[-1]))
        return original_write(dataset, session, group=group)

    monkeypatch.setattr(demo_store, "write_virtual", write_one)
    with pytest.warns(UserWarning, match="entirely non-virtual"):
        demo_store.build_collection_store(tmp_path / "streamed", refs, open_fn=open_one, scheme=stare)
    # Each granule's references are written twice: into a scratch in-memory store, through which its
    # geolocation is read and its covers are built, and then into the destination. The next granule
    # is not opened until the previous one is closed.
    assert events == [(action, name) for name in ("g0", "g1", "g2")
                      for action in ("open", "write", "write", "close")]


def test_collection_build_removes_unpublished_store_after_mid_build_failure(tmp_path, stare, monkeypatch):
    refs = _collection_refs(("g0", "g1"))
    original = demo_store.add_covers
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("deliberate mid-build failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(demo_store, "add_covers", fail_second)
    path = tmp_path / "unpublished"
    with pytest.warns(UserWarning, match="entirely non-virtual"), pytest.raises(RuntimeError, match="mid-build"):
        demo_store.build_collection_store(
            path, refs, open_fn=lambda _: _collection_dataset("2024-06-15T00:00:00", (4, 6)),
            scheme=stare,
        )
    assert calls == 2
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_collection_checkpoint_resumes_after_partial_granule_failure(tmp_path, stare, monkeypatch):
    refs = _collection_refs(("g0", "g1", "g2"))
    path, checkpoint = tmp_path / "collection", tmp_path / "checkpoint"
    opened, progress = [], []
    original = demo_store.add_covers

    def open_one(ref):
        opened.append(ref.name)
        return _collection_dataset("2024-06-15T00:00:00", (4, 6))

    def fail_second(group, **kwargs):
        if group.path == "granules/g1":
            raise RuntimeError("interrupted inside second granule")
        return original(group, **kwargs)

    monkeypatch.setattr(demo_store, "add_covers", fail_second)
    with pytest.warns(UserWarning, match="entirely non-virtual"), pytest.raises(RuntimeError, match="interrupted"):
        demo_store.build_collection_store(
            path, refs, open_fn=open_one, scheme=stare, level=8, dilation_level=11,
            checkpoint_path=checkpoint, checkpoint_every=1, progress=lambda *args: progress.append(args),
        )
    assert not path.exists()
    assert checkpoint.is_dir()
    assert opened == ["g0", "g1"]
    assert (1, 3, 1, "g0") in progress

    monkeypatch.setattr(demo_store, "add_covers", original)
    opened.clear()
    with pytest.warns(UserWarning, match="entirely non-virtual"):
        demo_store.build_collection_store(
            path, refs, open_fn=open_one, scheme=stare, level=8, dilation_level=11,
            checkpoint_path=checkpoint, checkpoint_every=1, progress=lambda *args: progress.append(args),
        )
    assert opened == ["g1", "g2"]
    assert (1, 3, 1, None) in progress
    assert (3, 3, 3, "g2") in progress
    root = zarr.open_group(demo_store.open_repo(path).readonly_session("main").store, mode="r")
    assert list(root["collection/index/granule_id"][:]) == ["g0", "g1", "g2"]
    for name in ("g0", "g1", "g2"):
        assert root[f"granules/{name}"][ARR].shape == (1, 4, 6)
        assert ChunkCovers.open(root[f"granules/{name}"], ARR).meta.scheme == "stare"


@pytest.mark.parametrize("failure", ["reset", "unreachable", "timeout"])
def test_collection_retries_source_reads_without_duplicating_checkpointed_granules(tmp_path, stare, monkeypatch, failure):
    import errno
    import icechunk

    refs = _collection_refs(("g0", "g1", "g2"))
    network_errors = {
        "reset": icechunk.StorageError(
            "error fetching virtual reference: Generic HTTP error: connection error: Connection reset by peer "
            "(os error 104)"
        ),
        "unreachable": OSError(errno.ENETUNREACH, "Network is unreachable"),
        "timeout": TimeoutError("source read timed out"),
    }
    failures = {
        "granules/g1/lat": [network_errors[failure]],
        "granules/g1/sst_dtime": [
            icechunk.StorageError("error fetching virtual reference: Server returned non-2xx status code: "
                                  "403 Forbidden")
        ],
    }
    original_get = zarr.Array.__getitem__
    reads, delays, opened = [], [], []

    def flaky_get(array, selection):
        if array.path in failures:
            reads.append(array.path)
            if failures[array.path]:
                raise failures[array.path].pop()
        return original_get(array, selection)

    def open_one(ref):
        opened.append(ref.name)
        return _collection_dataset("2024-06-15T00:00:00", (4, 6))

    monkeypatch.setattr(zarr.Array, "__getitem__", flaky_get)
    monkeypatch.setattr(demo_store.time, "sleep", delays.append)
    with pytest.warns(UserWarning, match="entirely non-virtual"):
        demo_store.build_collection_store(
            tmp_path / "collection", refs, open_fn=open_one, scheme=stare, level=8, dilation_level=11,
            checkpoint_path=tmp_path / "checkpoint", checkpoint_every=1,
        )
    root = zarr.open_group(demo_store.open_repo(tmp_path / "collection").readonly_session("main").store, mode="r")
    assert list(root["collection/index/granule_id"][:]) == ["g0", "g1", "g2"]
    assert opened == ["g0", "g1", "g2"]
    assert reads.count("granules/g1/lat") == 2
    assert reads.count("granules/g1/sst_dtime") >= 2
    assert len(delays) == 2 and all(delay > 0 for delay in delays)


def test_collection_retries_reference_time_read(tmp_path, stare, monkeypatch):
    import xarray as xr

    original_values = xr.DataArray.values
    reads = []

    def flaky_values(array):
        if array.name == "time":
            reads.append(array.name)
            if len(reads) == 1:
                raise TimeoutError("source read timed out")
        return original_values.fget(array)

    monkeypatch.setattr(xr.DataArray, "values", property(flaky_values, original_values.fset))
    monkeypatch.setattr(demo_store.time, "sleep", lambda _: None)
    with pytest.warns(UserWarning, match="entirely non-virtual"):
        demo_store.build_collection_store(
            tmp_path / "collection", _collection_refs(("g0",)), scheme=stare,
            open_fn=lambda _: _collection_dataset("2024-06-15T00:00:00", (4, 6)),
        )
    root = zarr.open_group(demo_store.open_repo(tmp_path / "collection").readonly_session("main").store, mode="r")
    assert len(reads) >= 2
    assert list(root["collection/index/granule_id"][:]) == ["g0"]


@pytest.mark.parametrize(("status", "attempts"), [(403, 3), (429, 3), (503, 3), (401, 1), (404, 1)])
def test_collection_retry_limits_and_preserves_checkpoint(tmp_path, stare, monkeypatch, status, attempts):
    import icechunk

    refs = _collection_refs(("g0", "g1"))
    path, checkpoint = tmp_path / "collection", tmp_path / "checkpoint"
    original_get = zarr.Array.__getitem__
    calls, opened, delays, jitter_bounds = [], [], [], []

    def failing_get(array, selection):
        if array.path == "granules/g1/sst_dtime":
            calls.append(array.path)
            raise icechunk.StorageError(
                f"error fetching virtual reference: Server returned non-2xx status code: {status} error"
            )
        return original_get(array, selection)

    def open_one(ref):
        opened.append(ref.name)
        return _collection_dataset("2024-06-15T00:00:00", (4, 6))

    def jitter(low, high):
        jitter_bounds.append((low, high))
        return 0.75

    monkeypatch.setattr(zarr.Array, "__getitem__", failing_get)
    monkeypatch.setattr(demo_store.time, "sleep", delays.append)
    monkeypatch.setattr(demo_store.random, "uniform", jitter)
    with pytest.warns(UserWarning, match="entirely non-virtual"), pytest.raises(icechunk.StorageError, match=str(status)):
        demo_store.build_collection_store(
            path, refs, open_fn=open_one, scheme=stare, level=8, dilation_level=11,
            checkpoint_path=checkpoint, checkpoint_every=1,
        )
    assert len(calls) == attempts
    assert delays == ([0.75, 1.5] if attempts == 3 else [])
    assert jitter_bounds == ([(0.5, 1.5)] * 2 if attempts == 3 else [])
    assert not path.exists() and checkpoint.exists()
    monkeypatch.setattr(zarr.Array, "__getitem__", original_get)
    opened.clear()
    with pytest.warns(UserWarning, match="entirely non-virtual"):
        demo_store.build_collection_store(
            path, refs, open_fn=open_one, scheme=stare, level=8, dilation_level=11,
            checkpoint_path=checkpoint, checkpoint_every=1,
        )
    assert opened == ["g1"]
    root = zarr.open_group(demo_store.open_repo(path).readonly_session("main").store, mode="r")
    assert list(root["collection/index/granule_id"][:]) == ["g0", "g1"]


@pytest.mark.parametrize("failure", ["local-storage", "permission"])
def test_collection_does_not_retry_other_read_errors(tmp_path, stare, monkeypatch, failure):
    import icechunk

    errors = {
        "local-storage": icechunk.StorageError("local storage error: connection reset by peer"),
        "permission": PermissionError("local permission denied"),
    }
    original_get = zarr.Array.__getitem__
    calls = []

    def failing_get(array, selection):
        if array.path == "granules/g0/lat":
            calls.append(array.path)
            raise errors[failure]
        return original_get(array, selection)

    monkeypatch.setattr(zarr.Array, "__getitem__", failing_get)
    monkeypatch.setattr(demo_store.time, "sleep", lambda _: pytest.fail("unexpected retry"))
    with pytest.warns(UserWarning, match="entirely non-virtual"), pytest.raises(type(errors[failure])):
        demo_store.build_collection_store(
            tmp_path / "collection", _collection_refs(("g0",)), scheme=stare,
            open_fn=lambda _: _collection_dataset("2024-06-15T00:00:00", (4, 6)),
        )
    assert len(calls) == 1
    assert not (tmp_path / "collection").exists()


@pytest.mark.parametrize("change", ["order", "source", "level"])
def test_collection_checkpoint_refuses_changed_build_inputs(tmp_path, stare, change):
    refs = _collection_refs(("g0", "g1"))
    path, checkpoint = tmp_path / "collection", tmp_path / "checkpoint"

    def interrupted(ref):
        if ref.name == "g1":
            raise RuntimeError("network interrupted")
        return _collection_dataset("2024-06-15T00:00:00", (4, 6))

    with pytest.warns(UserWarning, match="entirely non-virtual"), pytest.raises(RuntimeError, match="interrupted"):
        demo_store.build_collection_store(
            path, refs, open_fn=interrupted, scheme=stare, level=8, dilation_level=11,
            checkpoint_path=checkpoint, checkpoint_every=1,
        )
    if change == "order":
        refs.reverse()
    if change == "source":
        from dataclasses import replace
        refs[1] = replace(refs[1], https_url="https://example.test/changed.nc")
    opened = []
    with pytest.raises(ConventionError, match="checkpoint"):
        demo_store.build_collection_store(
            path, refs, open_fn=lambda ref: opened.append(ref.name), scheme=stare,
            level=9 if change == "level" else 8, dilation_level=11,
            checkpoint_path=checkpoint, checkpoint_every=1,
        )
    assert opened == []
    assert not path.exists()
    assert checkpoint.exists()


def test_collection_checkpoint_reports_unsaved_work_and_rebuilds_it(tmp_path, stare):
    refs = _collection_refs(("g0", "g1", "g2"))
    path, checkpoint = tmp_path / "collection", tmp_path / "checkpoint"
    events, opened = [], []

    def interrupt(ref):
        if ref.name == "g1":
            raise RuntimeError("interrupted")
        return _collection_dataset("2024-06-15T00:00:00", (4, 6))

    with pytest.warns(UserWarning, match="entirely non-virtual"), pytest.raises(RuntimeError, match="interrupted"):
        demo_store.build_collection_store(
            path, refs, open_fn=interrupt, scheme=stare, checkpoint_path=checkpoint,
            checkpoint_every=2, progress=lambda *args: events.append(args),
        )
    assert (1, 3, 0, "g0") in events

    def open_one(ref):
        opened.append(ref.name)
        return _collection_dataset("2024-06-15T00:00:00", (4, 6))

    with pytest.warns(UserWarning, match="entirely non-virtual"):
        demo_store.build_collection_store(
            path, refs, open_fn=open_one, scheme=stare, checkpoint_path=checkpoint,
            checkpoint_every=2, progress=lambda *args: events.append(args),
        )
    assert opened == ["g0", "g1", "g2"]
    assert (2, 3, 2, "g1") in events
    assert (3, 3, 3, "g2") in events


def test_collection_checkpoint_resumes_after_final_commit_before_publish(tmp_path, stare, monkeypatch):
    refs = _collection_refs(("g0",))
    path, checkpoint = tmp_path / "collection", tmp_path / "checkpoint"
    publish = demo_store._publish_checkpoint

    def interrupt(source, destination):
        if source == checkpoint:
            assert not path.exists(), "publication must not expose a placeholder destination"
            raise OSError("publication interrupted")
        return publish(source, destination)

    monkeypatch.setattr(demo_store, "_publish_checkpoint", interrupt)
    with pytest.warns(UserWarning, match="entirely non-virtual"), pytest.raises(OSError, match="publication"):
        demo_store.build_collection_store(
            path, refs, open_fn=lambda _: _collection_dataset("2024-06-15T00:00:00", (4, 6)),
            scheme=stare, checkpoint_path=checkpoint,
        )
    assert not path.exists()
    monkeypatch.setattr(demo_store, "_publish_checkpoint", publish)
    demo_store.build_collection_store(
        path, refs, open_fn=lambda _: pytest.fail("committed granule must not be reopened"),
        scheme=stare, checkpoint_path=checkpoint,
    )
    root = zarr.open_group(demo_store.open_repo(path).readonly_session("main").store, mode="r")
    assert list(root["collection/index/granule_id"][:]) == ["g0"]


def test_collection_checkpoint_refuses_concurrent_writer(tmp_path, stare):
    import fcntl
    checkpoint = tmp_path / "checkpoint"
    with (tmp_path / "checkpoint.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already in use"):
            demo_store.build_collection_store(
                tmp_path / "collection", _collection_refs(("g0",)),
                open_fn=lambda _: pytest.fail("must not open source"),
                scheme=stare, checkpoint_path=checkpoint,
            )


def test_collection_checkpoint_does_not_replace_destination_created_during_build(tmp_path, stare):
    path, checkpoint = tmp_path / "collection", tmp_path / "checkpoint"

    def create_destination(done, total, saved, name):
        if done == total:
            path.mkdir()

    with pytest.warns(UserWarning, match="entirely non-virtual"), pytest.raises(FileExistsError):
        demo_store.build_collection_store(
            path, _collection_refs(("g0",)),
            open_fn=lambda _: _collection_dataset("2024-06-15T00:00:00", (4, 6)),
            scheme=stare, checkpoint_path=checkpoint, progress=create_destination,
        )
    assert path.is_dir()
    assert list(path.iterdir()) == []
    assert checkpoint.is_dir()


def test_collection_build_refuses_existing_destination_without_opening_sources(tmp_path, stare):
    path = tmp_path / "existing"
    path.mkdir()
    sentinel = path / "keep"
    sentinel.write_text("unchanged")
    opened = []
    with pytest.raises(FileExistsError):
        demo_store.build_collection_store(path, _collection_refs(("g0",)),
                                          open_fn=lambda ref: opened.append(ref.name), scheme=stare)
    assert sentinel.read_text() == "unchanged"
    assert opened == []


def test_build_collection_store_rejects_non_seconds_observation_offsets_before_repo_creation(tmp_path):
    dataset = _collection_dataset("2024-06-15T00:00:00", (4, 6))
    dataset["sst_dtime"].attrs["units"] = "milliseconds"
    path = tmp_path / "invalid"

    with pytest.raises(ConventionError, match="seconds"):
        demo_store.build_collection_store(path, _collection_refs(("g0",)), open_fn=lambda _: dataset)

    assert not path.exists()


@pytest.mark.parametrize(("metadata", "key", "value"), [
    ("attrs", "scale_factor", 60),
    ("attrs", "add_offset", 5),
    ("encoding", "scale_factor", 60.0),
])
@pytest.mark.filterwarnings("ignore:Attempting to write an entirely non-virtual Dataset:UserWarning")
def test_build_collection_rejects_packed_time_offsets_before_repo_creation(tmp_path, metadata, key, value):
    dataset = _collection_dataset("2024-06-15T00:00:00", (4, 6))
    if metadata == "encoding":
        dataset["sst_dtime"] = dataset["sst_dtime"].astype(np.float64)
    getattr(dataset["sst_dtime"], metadata)[key] = value
    path = tmp_path / "packed"
    with pytest.raises(ConventionError, match="sst_dtime.*" + key):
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
    from virtual_swath_index.convention import ConventionError

    name = "g0"
    dataset = _collection_dataset("2024-06-15T00:00:00", (4, 6)).drop_vars("lat")
    path = tmp_path / "invalid"

    with pytest.raises(ConventionError, match="lat"):
        demo_store.build_collection_store(
            path, _collection_refs((name,)), open_fn=lambda _: dataset
        )

    assert not path.exists()


def test_build_collection_store_rejects_mismatched_geolocation_chunks_before_repo_creation(tmp_path):
    from virtual_swath_index.convention import ConventionError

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
    from virtual_swath_index.convention import ConventionError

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
    from virtual_swath_index.convention import ConventionError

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
    from virtual_swath_index.convention import ConventionError

    ref = _collection_refs(("g0",))[0]
    dataset = _collection_dataset("2024-06-15T00:00:00", (4, 6))
    path = tmp_path / "invalid"

    with pytest.raises(ConventionError, match="duplicate"):
        demo_store.build_collection_store(path, (ref, ref), open_fn=lambda _: dataset)

    assert not path.exists()


def _collection_fingerprint(path):
    """Every array's bytes and every group's attrs, except the checkpoint attribute, in sorted path order."""
    root = zarr.open_group(demo_store.open_repo(path).readonly_session("main").store, mode="r")
    out = {}
    for key, node in sorted(root.members(max_depth=None)):
        attrs = {k: v for k, v in node.attrs.asdict().items() if k != demo_store._CHECKPOINT_ATTR}
        out[key] = (json.dumps(attrs, sort_keys=True, default=str),
                    node[:].tobytes() if isinstance(node, zarr.Array) else None)
    return out


@pytest.mark.parametrize("scheme_name", ["stare", "s2"])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_build_collection_store_with_workers_matches_serial_build(tmp_path, request, scheme_name, checkpointed):
    if scheme_name == "s2":
        pytest.importorskip("s2geometry")
        from virtual_swath_index import schemes

        scheme = schemes.get("s2")
    else:
        scheme = request.getfixturevalue("stare")
    names = tuple(f"g{i}" for i in range(7))
    datasets = {
        name: _collection_dataset(f"2024-06-15T00:{5 * i:02d}:00", (4 + i, 6 + i)) for i, name in enumerate(names)
    }
    datasets["g3"]["sst_dtime"].data[...] = -32768
    opened_on = {}

    def open_one(ref):
        opened_on.setdefault(ref.name, threading.get_ident())
        return datasets[ref.name]

    kwargs = dict(scheme=scheme, level=8, dilation_level=11)
    if checkpointed:
        kwargs.update(checkpoint_every=3)
    with pytest.warns(UserWarning, match="entirely non-virtual"):
        serial = demo_store.build_collection_store(
            tmp_path / "serial", _collection_refs(names), open_fn=open_one,
            checkpoint_path=(tmp_path / "ckpt-serial") if checkpointed else None, **kwargs,
        )
    opened_on.clear()
    with pytest.warns(UserWarning, match="entirely non-virtual"):
        threaded = demo_store.build_collection_store(
            tmp_path / "threaded", _collection_refs(names), open_fn=open_one, workers=4,
            checkpoint_path=(tmp_path / "ckpt-threaded") if checkpointed else None, **kwargs,
        )

    assert threaded == serial
    assert _collection_fingerprint(tmp_path / "threaded") == _collection_fingerprint(tmp_path / "serial")
    root = zarr.open_group(demo_store.open_repo(tmp_path / "threaded").readonly_session("main").store, mode="r")
    assert ChunkCovers.open(root["granules/g0"], ARR).meta.scheme == scheme_name
    assert threading.get_ident() not in opened_on.values(), "workers>1 must open granules off the main thread"


def test_build_collection_store_with_workers_rejects_bad_count(tmp_path, stare):
    with pytest.raises(ValueError, match="workers"):
        demo_store.build_collection_store(
            tmp_path / "x", _collection_refs(("g0",)), open_fn=lambda ref: None, scheme=stare, workers=0,
        )


def test_build_collection_store_with_workers_propagates_worker_error(tmp_path, stare):
    names = ("g0", "g1", "g2")

    def open_one(ref):
        if ref.name == "g1":
            raise RuntimeError("boom in worker")
        return _collection_dataset("2024-06-15T00:00:00", (4, 6))

    with pytest.raises(RuntimeError, match="boom in worker"):
        demo_store.build_collection_store(
            tmp_path / "x", _collection_refs(names), open_fn=open_one, scheme=stare, level=8,
            dilation_level=11, workers=3,
        )
    assert not (tmp_path / "x").exists()
