import re
from pathlib import Path
from urllib.parse import urlsplit

import icechunk
import numpy as np
import pytest
import zarr

from virtual_swath_index import spans
from virtual_swath_index.convention import ChunkCoverMeta, ConventionError
from virtual_swath_index.covers import ChunkCovers

_ROOT = Path(__file__).resolve().parents[1]


def _meta():
    return ChunkCoverMeta(scheme="stare", array_shape=(4, 6), chunk_shape=(2, 3),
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
    mask = cc.intersecting(np.array([[180, 190]], dtype=np.uint64), "stare")
    assert mask.shape == (2, 2) and mask.dtype == bool
    assert mask.tolist() == [[False, True], [False, True]]
    assert not cc.intersecting(np.array([[500, 600]], dtype=np.uint64), "stare").any()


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
    assert [c["name"] for c in ro.attrs["zarr_conventions"]] == ["dggs_chunk_cover"]
    assert "zarr_conventions" not in ro["dggs_chunk_covers/g0"].attrs
    got = ChunkCovers.open(ro, "x")
    assert got.meta == cc.meta
    assert np.array_equal(got.offsets, cc.offsets)
    assert np.array_equal(got.ranges, cc.ranges)
    assert np.array_equal(got.extent, cc.extent)


def test_two_granule_covers_round_trip_across_two_commits(tmp_path):
    repo = _repo(tmp_path)
    s1 = repo.writable_session("main")
    root = _root_with_array(s1)
    cc0 = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    cc0.write(root, "dggs_chunk_covers/g0")
    s1.commit("first granule")

    s2 = repo.writable_session("main")
    root = zarr.open_group(s2.store, mode="r+")
    root.create_array("y", shape=_meta().array_shape, chunks=_meta().chunk_shape, dtype="i2")
    meta1 = ChunkCoverMeta(
        scheme="stare",
        array_shape=_meta().array_shape,
        chunk_shape=_meta().chunk_shape,
        geolocation={"lat": "lat", "lon": "lon"},
        cover={"strategy": "hull", "level": 11, "dilation_level": 14},
        arrays=("y",),
    )
    cc1 = ChunkCovers.from_chunk_spans(meta1, _per_chunk())
    cc1.write(root, "dggs_chunk_covers/g1")
    s2.commit("second granule")

    ro = zarr.open_group(repo.readonly_session("main").store, mode="r")
    got0 = ChunkCovers.open(ro, "x")
    got1 = ChunkCovers.open(ro, "y")
    assert np.array_equal(got0.ranges, cc0.ranges)
    assert np.array_equal(got1.ranges, cc1.ranges)
    assert got0.meta == cc0.meta
    assert got1.meta == cc1.meta


def test_write_refuses_existing_array_at_group_path(tmp_path):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    with pytest.raises(ConventionError, match="group_path"):
        cc.write(root, "x")


def test_registered_convention_url_names_the_public_readme_section_and_document(tmp_path):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    ChunkCovers.from_chunk_spans(_meta(), _per_chunk()).write(root, "dggs_chunk_covers/g0")
    session.commit("covers")

    ro = zarr.open_group(repo.readonly_session("main").store, mode="r")
    (entry,) = [c for c in ro.attrs["zarr_conventions"] if c["name"] == "dggs_chunk_cover"]
    parsed = urlsplit(entry["spec_url"])
    assert (parsed.scheme, parsed.netloc, parsed.path) == ("https", "github.com", "/NiklasPhabian/virtual-swath-index")
    assert parsed.fragment == "chunk-cover-convention"

    readme = (_ROOT / "README.md").read_text()
    section = re.search(r"^## Chunk-cover convention\n(.*?)(?=^## |\Z)", readme, re.M | re.S)
    assert section is not None
    link = re.search(r"\]\((docs/dggs-chunk-cover\.md)\)", section.group(1))
    assert link is not None
    assert (_ROOT / link.group(1)).is_file()


@pytest.mark.parametrize("data", [
    np.zeros((3, 2), dtype=np.int64),
    np.zeros((4, 2), dtype=np.float64),
    np.array([[2, 1], [0, 0], [0, 0], [0, 0]], dtype=np.int64),
])
def test_open_rejects_invalid_optional_chunk_time_bounds(tmp_path, data):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    ChunkCovers.from_chunk_spans(_meta(), _per_chunk()).write(root, "dggs_chunk_covers/g0")
    root["dggs_chunk_covers/g0"].create_array("time_bounds_ns", data=data, chunks=data.shape)
    with pytest.raises(ConventionError, match="time_bounds_ns"):
        ChunkCovers.open(root, "x")


def test_open_refuses_chunk_grid_mismatch(tmp_path):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    root.create_array("y", shape=(4, 6), chunks=(4, 6), dtype="f4")      # different chunking
    ChunkCovers.from_chunk_spans(_meta(), _per_chunk()).write(root, "dggs_chunk_covers/g0")
    root["y"].attrs["dggs_chunk_cover"] = "dggs_chunk_covers/g0"      # a lie
    g = root["dggs_chunk_covers/g0"]
    attrs = g.attrs["dggs_chunk_cover"]
    g.attrs["dggs_chunk_cover"] = {**attrs, "arrays": [*attrs["arrays"], "y"]}   # listed, so only the grid check can refuse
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


def _opened(tmp_path, mutate, per_chunk=None):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    ChunkCovers.from_chunk_spans(_meta(), _per_chunk() if per_chunk is None else per_chunk).write(
        root, "dggs_chunk_covers/g0")
    mutate(root)
    session.commit("m")
    return zarr.open_group(repo.readonly_session("main").store, mode="r")


def _replace(root, name, data, dtype):
    data = np.asarray(data, dtype=dtype)
    z = root["dggs_chunk_covers/g0"].create_array(
        name, shape=data.shape, chunks=tuple(max(1, s) for s in data.shape), dtype=data.dtype, overwrite=True)
    if data.size:
        z[...] = data


def _list_array(root, name):
    g = root["dggs_chunk_covers/g0"]
    attrs = g.attrs["dggs_chunk_cover"]
    g.attrs["dggs_chunk_cover"] = {**attrs, "arrays": [*attrs["arrays"], name]}


def _refuses(ro, name="x"):
    with pytest.raises(ConventionError):
        ChunkCovers.open(ro, name)


def test_open_refuses_missing_pointer_attr(tmp_path):
    ro = _opened(tmp_path, lambda r: r["x"].attrs.pop("dggs_chunk_cover"))
    _refuses(ro)


def test_open_refuses_missing_array(tmp_path):
    _refuses(_opened(tmp_path, lambda r: None), "nope")


def test_open_refuses_dangling_pointer(tmp_path):
    ro = _opened(tmp_path, lambda r: r["x"].attrs.update(dggs_chunk_cover="no/such/group"))
    _refuses(ro)


def test_open_refuses_group_without_convention_attrs(tmp_path):
    ro = _opened(tmp_path, lambda r: r["x"].attrs.update(dggs_chunk_cover="dggs_chunk_covers"))
    _refuses(ro)


def test_open_refuses_malformed_convention_attrs(tmp_path):
    ro = _opened(tmp_path, lambda r: r["dggs_chunk_covers/g0"].attrs.update(dggs_chunk_cover="junk"))
    _refuses(ro)


@pytest.mark.parametrize("name", ["offsets", "ranges", "extent"])
def test_open_refuses_missing_companion_array(tmp_path, name):
    ro = _opened(tmp_path, lambda r: r["dggs_chunk_covers/g0"].__delitem__(name))
    _refuses(ro)


def test_open_refuses_offsets_end_not_matching_ranges(tmp_path):
    ro = _opened(tmp_path, lambda r: r["dggs_chunk_covers/g0/offsets"].__setitem__(4, 3))
    _refuses(ro)


def test_open_refuses_offsets_not_starting_at_zero(tmp_path):
    ro = _opened(tmp_path, lambda r: r["dggs_chunk_covers/g0/offsets"].__setitem__(0, 1))
    _refuses(ro)


def test_open_refuses_non_canonical_chunk_slice(tmp_path):
    # chunk 0 stored as two adjacent spans instead of coalesced [0, 20]
    def mutate(r):
        _replace(r, "ranges", [[0, 10], [11, 20], [100, 200], [150, 300], [400, 450]], np.uint64)
        _replace(r, "offsets", [0, 2, 3, 3, 5], np.int64)
    _refuses(_opened(tmp_path, mutate))


def test_open_refuses_incorrect_extent(tmp_path):
    ro = _opened(tmp_path, lambda r: _replace(r, "extent", [[0, 20], [100, 300]], np.uint64))
    _refuses(ro)


@pytest.mark.parametrize("name,dtype", [
    ("offsets", np.int32), ("offsets", np.float64), ("offsets", np.uint64),
    ("ranges", np.int64), ("ranges", np.float64), ("ranges", np.uint32),
    ("extent", np.int64), ("extent", np.float64),
])
def test_open_refuses_wrong_stored_dtype_without_coercion(tmp_path, name, dtype):
    def mutate(r):
        z = r[f"dggs_chunk_covers/g0/{name}"]
        _replace(r, name, z[...], dtype)
    _refuses(_opened(tmp_path, mutate))


@pytest.mark.parametrize("name,data", [
    ("ranges", [0, 20, 100, 200, 150, 300, 400, 450]),            # 1-D, even count
    ("ranges", [[0, 20, 1], [100, 200, 1]]),                      # width 3
    ("extent", [0, 20, 100]),                                     # odd 1-D
])
def test_open_refuses_ill_shaped_ranges_or_extent(tmp_path, name, data):
    _refuses(_opened(tmp_path, lambda r: _replace(r, name, data, np.uint64)))


def test_open_refuses_ill_shaped_offsets(tmp_path):
    _refuses(_opened(tmp_path, lambda r: _replace(r, "offsets", [[0, 1, 2, 2, 4]], np.int64)))


def test_open_refuses_companion_that_is_a_group(tmp_path):
    def mutate(r):
        del r["dggs_chunk_covers/g0"]["offsets"]
        r["dggs_chunk_covers/g0"].create_group("offsets")
    _refuses(_opened(tmp_path, mutate))


def test_intersecting_matches_brute_force_with_and_without_block_extent_candidates():
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    region = np.array([[500, 600]], dtype=np.uint64)
    assert not cc.intersecting(region, "stare").any()

    region = np.array([[180, 190]], dtype=np.uint64)
    actual = cc.intersecting(region, "stare")
    brute = np.array([
        spans.intersects_canonical(chunk, region)
        for chunk in [cc.chunk(k) for k in range(cc.meta.n_chunks())]
    ]).reshape(cc.meta.chunks_per_axis())
    assert np.array_equal(actual, brute)


def test_all_empty_covers_write_and_reopen(tmp_path):
    ro = _opened(tmp_path, lambda r: None, [spans.EMPTY] * 4)
    got = ChunkCovers.open(ro, "x")
    assert got.offsets.tolist() == [0, 0, 0, 0, 0]
    assert got.ranges.shape == (0, 2) and got.extent.shape == (0, 2)
    assert not got.intersecting(np.array([[0, 2**63]], dtype=np.uint64), "stare").any()


def test_some_empty_covers_write_and_reopen(tmp_path):
    per = [spans.EMPTY, np.array([[5, 9]], dtype=np.uint64), spans.EMPTY, spans.EMPTY]
    got = ChunkCovers.open(_opened(tmp_path, lambda r: None, per), "x")
    assert got.offsets.tolist() == [0, 0, 1, 1, 1]
    assert got.intersecting(np.array([[6, 7]], dtype=np.uint64), "stare").tolist() == [[False, True], [False, False]]


def test_from_chunk_spans_refuses_too_many_covers():
    with pytest.raises(ConventionError):
        ChunkCovers.from_chunk_spans(_meta(), _per_chunk() + [spans.EMPTY])


def test_intersecting_validates_region_once_not_per_chunk(monkeypatch):
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    calls = []
    real = spans.validate
    monkeypatch.setattr(spans, "validate", lambda a: calls.append(1) or real(a))
    assert cc.intersecting(np.array([[180, 190]], dtype=np.uint64), "stare").tolist() == [[False, True], [False, True]]
    assert len(calls) == 1
    with pytest.raises(spans.SpansError):
        cc.intersecting(np.array([[5, 1]], dtype=np.uint64), "stare")


def _csr(offsets, ranges, extent):
    return (np.array(offsets, dtype=np.int64), np.array(ranges, dtype=np.uint64).reshape(-1, 2),
            np.array(extent, dtype=np.uint64).reshape(-1, 2))


GOOD = ([0, 1, 2, 2, 4], [[0, 20], [100, 200], [150, 300], [400, 450]], [[0, 20], [100, 300], [400, 450]])


def test_direct_construction_accepts_valid_csr():
    cc = ChunkCovers(_meta(), *_csr(*GOOD))
    assert cc.chunk(3).tolist() == [[150, 300], [400, 450]]


@pytest.mark.parametrize("args", [
    _csr([0, 5, 1, 1, 1], [[0, 20]], [[0, 20]]),                      # decreasing, end != len(ranges)
    _csr([0, 1, 0, 2, 4], *GOOD[1:]),                                 # decreasing only
    _csr([1, 1, 2, 2, 4], *GOOD[1:]),                                 # does not start at 0
    _csr([0, 1, 2, 4], *GOOD[1:]),                                    # wrong length for 4 chunks
    _csr([0, 1, 2, 2, 3], *GOOD[1:]),                                 # end != len(ranges)
    _csr([0, 2, 2, 2, 2], [[0, 10], [11, 20]], [[0, 20]]),            # non-canonical chunk slice
    _csr(GOOD[0], GOOD[1], [[0, 20], [100, 300]]),                    # extent not the union
    (np.array(GOOD[0], dtype=np.int32), *_csr(*GOOD)[1:]),            # offsets dtype
    (_csr(*GOOD)[0], np.array(GOOD[1], dtype=np.int64), _csr(*GOOD)[2]),  # ranges dtype
    (_csr(*GOOD)[0], _csr(*GOOD)[1].ravel(), _csr(*GOOD)[2]),         # ranges shape
    (GOOD[0], *_csr(*GOOD)[1:]),                                      # offsets not an array
])
def test_direct_construction_refuses_broken_csr(args):
    with pytest.raises(ConventionError):
        ChunkCovers(_meta(), *args)


def _fresh_root(tmp_path, **arrays):
    session = _repo(tmp_path).writable_session("main")
    root = zarr.group(store=session.store, overwrite=True)
    for name, (shape, chunks) in arrays.items():
        root.create_array(name, shape=shape, chunks=chunks, dtype="f4")
    return root


@pytest.mark.parametrize("arrays", [
    {},                                                               # listed array missing
    {"x": ((4, 6), (4, 6))},                                          # wrong chunks
    {"x": ((4, 7), (2, 3))},                                          # wrong shape
])
def test_write_refuses_listed_array_not_matching_cover_grid(tmp_path, arrays):
    root = _fresh_root(tmp_path, **arrays)
    with pytest.raises(ConventionError):
        ChunkCovers.from_chunk_spans(_meta(), _per_chunk()).write(root, "dggs_chunk_covers/g0")
    assert "dggs_chunk_covers" not in root
    assert "zarr_conventions" not in root.attrs


def test_write_refuses_listed_name_that_is_a_group(tmp_path):
    root = _fresh_root(tmp_path)
    root.create_group("x")
    with pytest.raises(ConventionError):
        ChunkCovers.from_chunk_spans(_meta(), _per_chunk()).write(root, "dggs_chunk_covers/g0")
    assert "dggs_chunk_covers" not in root


def test_write_checks_every_listed_array_before_writing(tmp_path):
    meta = ChunkCoverMeta(scheme="stare", array_shape=(4, 6), chunk_shape=(2, 3),
                          geolocation={"lat": "lat", "lon": "lon"}, cover={"strategy": "hull"},
                          arrays=("x", "y"))
    root = _fresh_root(tmp_path, x=((4, 6), (2, 3)), y=((4, 6), (4, 6)))
    with pytest.raises(ConventionError):
        ChunkCovers.from_chunk_spans(meta, _per_chunk()).write(root, "dggs_chunk_covers/g0")
    assert "dggs_chunk_covers" not in root
    assert "dggs_chunk_cover" not in root["x"].attrs


def test_write_appends_to_existing_root_zarr_conventions_once(tmp_path):
    root = _fresh_root(tmp_path, x=((4, 6), (2, 3)))
    other = {"name": "dggs", "description": "pre-existing"}
    root.attrs["zarr_conventions"] = [other]
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    cc.write(root, "dggs_chunk_covers/g0")
    cc.write(root, "dggs_chunk_covers/g0")
    names = [c["name"] for c in root.attrs["zarr_conventions"]]
    assert names == ["dggs", "dggs_chunk_cover"]
    assert root.attrs["zarr_conventions"][0] == other


def test_open_refuses_array_not_listed_in_meta_arrays(tmp_path):
    def mutate(r):
        r.create_array("y", shape=(4, 6), chunks=(2, 3), dtype="f4")
        r["y"].attrs["dggs_chunk_cover"] = "dggs_chunk_covers/g0"     # same grid, but unlisted
    _refuses(_opened(tmp_path, mutate), "y")


def test_open_refuses_name_that_is_a_group(tmp_path):
    def mutate(r):
        r.create_group("y").attrs["dggs_chunk_cover"] = "dggs_chunk_covers/g0"
        _list_array(r, "y")                                          # listed, so only the type check can refuse
    _refuses(_opened(tmp_path, mutate), "y")


def test_intersecting_refuses_region_from_another_scheme():
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    region = np.array([[180, 190]], dtype=np.uint64)
    with pytest.raises(ConventionError):
        cc.intersecting(region, "s2")

    class S2:
        name = "s2"

    with pytest.raises(ConventionError):
        cc.intersecting(region, S2())
    with pytest.raises(TypeError):
        cc.intersecting(region, None)


def test_open_and_write_accept_a_store_instead_of_a_group(tmp_path):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    _root_with_array(session)
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    cc.write(session.store, "dggs_chunk_covers/g0")
    session.commit("covers")
    got = ChunkCovers.open(repo.readonly_session("main").store, "x")
    assert np.array_equal(got.ranges, cc.ranges)


def test_write_to_store_never_creates_a_root(tmp_path):
    session = _repo(tmp_path).writable_session("main")
    with pytest.raises(ConventionError):
        ChunkCovers.from_chunk_spans(_meta(), _per_chunk()).write(session.store, "dggs_chunk_covers/g0")


def test_from_chunk_spans_builds_one_block_whose_extent_is_the_root_extent():
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    assert cc.n_blocks() == 1
    assert cc.block_offsets.tolist() == [0, 4] and cc.block_offsets.dtype == np.int64
    assert cc.block_extent_offsets.tolist() == [0, cc.extent.shape[0]]
    assert np.array_equal(cc.block_extent(0), cc.extent)


def _two_blocks():
    # Block 0 = chunks 0,1 ; block 1 = chunks 2,3 (see _per_chunk).
    offsets, ranges, extent = _csr(*GOOD)
    block_extents = np.array([[0, 20], [100, 200], [150, 300], [400, 450]], dtype=np.uint64)
    return (offsets, ranges, extent, np.array([0, 2, 4], dtype=np.int64),
            np.array([0, 2, 4], dtype=np.int64), block_extents)


def test_direct_construction_accepts_two_blocks():
    cc = ChunkCovers(_meta(), *_two_blocks())
    assert cc.n_blocks() == 2
    assert cc.block_extent(1).tolist() == [[150, 300], [400, 450]]


@pytest.mark.parametrize("mutate", [
    lambda a: a.__setitem__(3, np.array([0, 4], dtype=np.int64)),                 # block_offsets inconsistent with block_extents
    lambda a: a.__setitem__(3, np.array([0, 2, 2, 4], dtype=np.int64)),           # empty block
    lambda a: a.__setitem__(3, np.array([0, 2, 3], dtype=np.int64)),              # does not end at n_chunks
    lambda a: a.__setitem__(3, np.array([1, 2, 4], dtype=np.int64)),              # does not start at 0
    lambda a: a.__setitem__(3, np.array([0, 2, 4], dtype=np.int32)),              # dtype
    lambda a: a.__setitem__(4, np.array([0, 3, 4], dtype=np.int64)),              # block extent slice wrong
    lambda a: a.__setitem__(4, np.array([0, 2, 3], dtype=np.int64)),              # end != len(block_extents)
    lambda a: a.__setitem__(5, np.array([[0, 20], [100, 200], [150, 300], [400, 451]], dtype=np.uint64)),  # not the union
    lambda a: a.__setitem__(5, np.array([[0, 20], [100, 200], [150, 300], [400, 450]], dtype=np.int64)),   # dtype
    lambda a: a.__setitem__(2, np.array([[0, 20], [100, 450]], dtype=np.uint64)),  # root extent not union of block extents
    lambda a: a.__setitem__(4, None),                                               # partial None
])
def test_direct_construction_refuses_broken_blocks(mutate):
    args = list(_two_blocks())
    mutate(args)
    with pytest.raises(ConventionError):
        ChunkCovers(_meta(), *args)


def test_intersecting_skips_chunks_of_blocks_whose_extent_misses(monkeypatch):
    cc = ChunkCovers(_meta(), *_two_blocks())
    calls = []
    real = spans.intersects_canonical
    monkeypatch.setattr(spans, "intersects_canonical", lambda a, b: calls.append(1) or real(a, b))
    # Region [420, 430] lies only in block 1: root extent + 2 block extents + 2 chunks of block 1.
    mask = cc.intersecting(np.array([[420, 430]], dtype=np.uint64), "stare")
    assert mask.tolist() == [[False, False], [False, True]]
    assert len(calls) == 1 + 2 + 2


def test_write_then_open_round_trips_blocks(tmp_path):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    cc = ChunkCovers(_meta(), *_two_blocks())
    cc.write(root, "dggs_chunk_covers/g0")
    session.commit("covers")
    got = ChunkCovers.open(zarr.open_group(repo.readonly_session("main").store, mode="r"), "x")
    for name in ("block_offsets", "block_extent_offsets", "block_extents"):
        assert np.array_equal(getattr(got, name), getattr(cc, name)), name


@pytest.mark.parametrize("name", ["block_offsets", "block_extent_offsets", "block_extents"])
def test_open_refuses_missing_block_array(tmp_path, name):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    cc = ChunkCovers(_meta(), *_two_blocks())
    cc.write(root, "dggs_chunk_covers/g0")
    del root["dggs_chunk_covers/g0"][name]
    session.commit("m")
    ro = zarr.open_group(repo.readonly_session("main").store, mode="r")
    _refuses(ro)


def test_open_refuses_block_extents_not_matching_chunks(tmp_path):
    repo = _repo(tmp_path)
    session = repo.writable_session("main")
    root = _root_with_array(session)
    cc = ChunkCovers(_meta(), *_two_blocks())
    cc.write(root, "dggs_chunk_covers/g0")
    _replace(root, "block_extents", [[0, 20], [100, 300], [400, 451]], np.uint64)
    session.commit("m")
    ro = zarr.open_group(repo.readonly_session("main").store, mode="r")
    _refuses(ro)


def _meta_rows(rows, arrays=("x",)):
    return ChunkCoverMeta(scheme="stare", array_shape=(rows, 6), chunk_shape=(2, 3),
                          geolocation={"lat": "lat", "lon": "lon"},
                          cover={"strategy": "hull", "level": 10, "dilation_level": 13}, arrays=arrays)


def test_concat_equals_from_chunk_spans_over_joined_list_with_one_block_per_part():
    a = ChunkCovers.from_chunk_spans(_meta_rows(4), _per_chunk())
    b_chunks = [np.array([[1000, 1010]], dtype=np.uint64), spans.EMPTY]
    b = ChunkCovers.from_chunk_spans(_meta_rows(1), b_chunks)          # 1 row -> 1 chunk row, ragged
    cc = ChunkCovers.concat([a, b])
    joined = ChunkCovers.from_chunk_spans(_meta_rows(5), _per_chunk() + b_chunks)
    assert cc.meta == joined.meta
    assert np.array_equal(cc.offsets, joined.offsets) and np.array_equal(cc.ranges, joined.ranges)
    assert np.array_equal(cc.extent, joined.extent)
    assert cc.block_offsets.tolist() == [0, 4, 6]
    assert np.array_equal(cc.block_extent(0), a.extent) and np.array_equal(cc.block_extent(1), b.extent)


def test_concat_of_concat_keeps_all_blocks():
    a = ChunkCovers.from_chunk_spans(_meta_rows(4), _per_chunk())
    cc = ChunkCovers.concat([ChunkCovers.concat([a, a]), a])
    assert cc.n_blocks() == 3 and cc.block_offsets.tolist() == [0, 4, 8, 12]


def test_concat_mask_equals_stacked_part_masks():
    a = ChunkCovers.from_chunk_spans(_meta_rows(4), _per_chunk())
    b = ChunkCovers.from_chunk_spans(_meta_rows(4), _per_chunk()[::-1])
    region = np.array([[180, 190]], dtype=np.uint64)
    cc = ChunkCovers.concat([a, b])
    expected = np.concatenate([a.intersecting(region, "stare"), b.intersecting(region, "stare")])
    assert np.array_equal(cc.intersecting(region, "stare"), expected)


@pytest.mark.parametrize("parts", [
    [],
    [ChunkCovers.from_chunk_spans(_meta_rows(3), _per_chunk()),            # ragged part not last
     ChunkCovers.from_chunk_spans(_meta_rows(4), _per_chunk())],
    [ChunkCovers.from_chunk_spans(_meta_rows(4), _per_chunk()),
     ChunkCovers.from_chunk_spans(_meta_rows(4, arrays=("y",)), _per_chunk())],   # different arrays
])
def test_concat_refuses_incompatible_parts(parts):
    with pytest.raises(ConventionError):
        ChunkCovers.concat(parts)


def test_covers_survive_a_later_unrelated_commit(tmp_path):
    repo = _repo(tmp_path)
    s1 = repo.writable_session("main")
    root = _root_with_array(s1)
    cc = ChunkCovers(_meta(), *_two_blocks())
    cc.write(root, "dggs_chunk_covers/g0")
    s1.commit("covers")
    s2 = repo.writable_session("main")
    zarr.open_group(s2.store, mode="r+").create_array("unrelated", shape=(2,), chunks=(2,), dtype="i4")
    s2.commit("unrelated")
    got = ChunkCovers.open(repo.readonly_session("main").store, "x")
    for name in ("offsets", "ranges", "extent", "block_offsets", "block_extent_offsets", "block_extents"):
        assert np.array_equal(getattr(got, name), getattr(cc, name)), name
    assert got.meta == cc.meta
