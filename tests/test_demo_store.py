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
