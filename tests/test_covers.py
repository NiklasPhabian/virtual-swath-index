import icechunk
import numpy as np
import pytest
import zarr

from virtualizarr_dggs import spans
from virtualizarr_dggs.convention import ChunkCoverMeta, ConventionError
from virtualizarr_dggs.covers import ChunkCovers


def _meta():
    return ChunkCoverMeta(scheme="stare", chunk_grid_shape=(4, 6), chunk_shape=(2, 3),
                          geolocation={"lat": "lat", "lon": "lon"},
                          cover={"strategy": "hull", "level": 10, "dilation_level": 13},
                          arrays=("x",))


def _per_chunk():
    # 2x2 chunk grid, C order: k=0 (0,0), k=1 (0,1), k=2 (1,0), k=3 (1,1)
    return [
        np.array([[0, 10], [11, 20]], dtype=np.uint64),      # adjacent -> coalesces to [0,20]
        np.array([[100, 200]], dtype=np.uint64),
        spans.EMPTY,
        np.array([[150, 300], [400, 450]], dtype=np.uint64),
    ]


def test_from_chunk_spans_builds_csr_and_extent():
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    assert cc.offsets.dtype == np.int64 and cc.offsets.tolist() == [0, 1, 2, 2, 4]
    assert np.array_equal(cc.chunk(0), np.array([[0, 20]], dtype=np.uint64))
    assert cc.chunk(2).shape == (0, 2)
    assert np.array_equal(cc.extent, np.array([[0, 20], [100, 300], [400, 450]], dtype=np.uint64))


def test_from_chunk_spans_refuses_wrong_count():
    with pytest.raises(ConventionError):
        ChunkCovers.from_chunk_spans(_meta(), _per_chunk()[:3])


def test_intersecting_returns_mask_shaped_like_chunk_grid():
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    mask = cc.intersecting(np.array([[180, 190]], dtype=np.uint64))
    assert mask.shape == (2, 2) and mask.dtype == bool
    assert mask.tolist() == [[False, True], [False, True]]
    assert not cc.intersecting(np.array([[500, 600]], dtype=np.uint64)).any()


def _repo(tmp_path):
    return icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))


def _root_with_array(session):
    root = zarr.group(store=session.store, overwrite=True)
    root.create_array("x", shape=(4, 6), chunks=(2, 3), dtype="f4")
    return root


def test_write_then_open_round_trips_through_icechunk(tmp_path):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    cc.write(root, "dggs_chunk_covers/g0")
    session.commit("covers")

    ro = zarr.open_group(repo.readonly_session("main").store, mode="r")
    assert ro["x"].attrs["dggs_chunk_cover"] == "dggs_chunk_covers/g0"
    assert ro["dggs_chunk_covers/g0"].attrs["zarr_conventions"][0]["name"] == "dggs_chunk_cover"
    got = ChunkCovers.open(ro, "x")
    assert got.meta == cc.meta
    assert np.array_equal(got.offsets, cc.offsets)
    assert np.array_equal(got.ranges, cc.ranges)
    assert np.array_equal(got.extent, cc.extent)


def test_open_refuses_chunk_grid_mismatch(tmp_path):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    root.create_array("y", shape=(4, 6), chunks=(4, 6), dtype="f4")      # different chunking
    ChunkCovers.from_chunk_spans(_meta(), _per_chunk()).write(root, "dggs_chunk_covers/g0")
    root["y"].attrs["dggs_chunk_cover"] = "dggs_chunk_covers/g0"      # a lie
    session.commit("bad")
    ro = zarr.open_group(repo.readonly_session("main").store, mode="r")
    with pytest.raises(ConventionError):
        ChunkCovers.open(ro, "y")


def test_open_refuses_corrupted_offsets(tmp_path):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    ChunkCovers.from_chunk_spans(_meta(), _per_chunk()).write(root, "dggs_chunk_covers/g0")
    root["dggs_chunk_covers/g0/offsets"][1] = 3                       # non-monotone
    session.commit("bad")
    ro = zarr.open_group(repo.readonly_session("main").store, mode="r")
    with pytest.raises(ConventionError):
        ChunkCovers.open(ro, "x")


def test_open_refuses_decreasing_offsets_even_when_slices_look_canonical(tmp_path):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    ChunkCovers.from_chunk_spans(_meta(), _per_chunk()).write(root, "dggs_chunk_covers/g0")
    root["dggs_chunk_covers/g0/offsets"][2] = 0                       # [0,1,0,2,4]: only monotonicity catches it
    session.commit("bad")
    ro = zarr.open_group(repo.readonly_session("main").store, mode="r")
    with pytest.raises(ConventionError):
        ChunkCovers.open(ro, "x")
