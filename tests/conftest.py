import numpy as np
import importlib
import os

import pytest
from hypothesis import strategies as st

U64 = 2**64 - 1


def _import_ruststare(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        if os.environ.get("VDGGS_REQUIRE_RUSTSTARE") == "1":
            pytest.fail(
                "VDGGS_REQUIRE_RUSTSTARE=1 requires the ruststare oracle",
                pytrace=False,
            )
        return pytest.importorskip(name)


@pytest.fixture(scope="session")
def oracle():
    return _import_ruststare("ruststare")


@pytest.fixture(scope="session")
def stare():
    _import_ruststare("ruststare")
    from virtual_swath_index.schemes.stare import StareScheme

    return StareScheme()


@pytest.fixture(params=["stare", "s2"])
def scheme(request):
    """Every scheme-agnostic property runs for STARE and S2."""
    if request.param == "stare":
        return request.getfixturevalue("stare")
    pytest.importorskip("s2geometry")
    from virtual_swath_index import schemes

    return schemes.get("s2")


def _pair(lo, width):
    return (lo, min(lo + width, U64))


def _to_array(pairs):
    return np.array(pairs, dtype=np.uint64).reshape(-1, 2)


# Raw, possibly overlapping/adjacent spans, biased to collide.
raw_spans = st.lists(
    st.tuples(st.integers(0, 2**20), st.integers(0, 2**12)).map(lambda t: _pair(*t)),
    max_size=60,
).map(_to_array)


# Dense small-range spans so overlaps and exact adjacency (lo == prev_hi + 1) are common.
dense_spans = st.lists(
    st.tuples(st.integers(0, 200), st.integers(0, 8)).map(lambda t: _pair(*t)),
    max_size=40,
).map(_to_array)


@st.composite
def adjacent_spans(draw):
    """Chain of spans where each lo is prev_hi + gap, gap 0 (overlap) to 3 (hole), shuffled."""
    pairs, prev_hi = [], draw(st.integers(0, 50))
    for gap, width in draw(st.lists(st.tuples(st.integers(0, 3), st.integers(0, 4)), max_size=30)):
        lo = prev_hi + gap
        prev_hi = lo + width
        pairs.append((lo, prev_hi))
    return _to_array(draw(st.permutations(pairs)))


any_spans = st.one_of(raw_spans, dense_spans, adjacent_spans())


def _sid(face, path, level):
    """Canonical STARE SID: face in bits 61:59, 2-bit path chunks below, level tag in bits 4:0."""
    path &= (1 << (2 * level)) - 1
    return (face << 59) | (path << (59 - 2 * level)) | level


sids = st.lists(
    st.tuples(st.integers(0, 7), st.integers(0, 2**54 - 1), st.integers(0, 27)).map(lambda t: _sid(*t)),
    min_size=1,
    max_size=40,
).map(lambda xs: np.array(xs, dtype=np.uint64))


SWATH_SHAPE, SWATH_CHUNK = (24, 32), (8, 10)


def swath_grid(lat0=30.0, lon0=-120.0, dlat=0.01, dlon=0.01, shape=SWATH_SHAPE):
    i, j = np.meshgrid(np.arange(shape[0], dtype=float), np.arange(shape[1], dtype=float), indexing="ij")
    lat = lat0 + dlat * i + 0.2 * dlat * np.sin(j / 10)
    lon = lon0 + dlon * j + 0.3 * dlon * np.cos(i / 7)
    return lat, ((lon + 180.0) % 360.0) - 180.0


def _write_native_store(path, *, leading=(), constant=None):
    """Committed local icechunk repo with lat/lon (2-D) and sst of shape `leading + swath`; returns (repo, root)."""
    import icechunk
    import zarr

    lat, lon = swath_grid()
    if constant is None:
        sst = (np.arange(lat.size, dtype=np.int16) % 3000).reshape(lat.shape)
        sst[:3, :3] = -32768  # a few fill pixels
    else:
        sst = np.full(lat.shape, constant, dtype=np.int16)
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path / "repo")))
    session = repo.writable_session("main")
    root = zarr.group(store=session.store, overwrite=True)
    for name, arr in (("lat", lat), ("lon", lon)):
        z = root.create_array(name, shape=arr.shape, chunks=SWATH_CHUNK, dtype="f8")
        z[:] = arr
    z = root.create_array("sea_surface_temperature", shape=(*leading, *sst.shape), chunks=(*leading, *SWATH_CHUNK),
                          dtype="i2", fill_value=-32768)
    z[...] = sst.reshape(*leading, *sst.shape)
    session.commit("native swath")
    return repo, zarr.open_group(repo.readonly_session("main").store, mode="r")


@pytest.fixture
def native_store(tmp_path):
    """Committed local icechunk repo with lat/lon/sst written natively; returns (repo, read-only root)."""
    return _write_native_store(tmp_path)


@pytest.fixture
def native_store_constant(tmp_path):
    """As `native_store` but sst is all zeros, so stored chunks are far smaller than their decoded size."""
    return _write_native_store(tmp_path, constant=0)


@pytest.fixture
def native_store_l2p(tmp_path):
    """As `native_store` but sst is (time=1, nj, ni) with chunks (1, cj, ci), like real L2P granules."""
    return _write_native_store(tmp_path, leading=(1,))


def pytest_collection_modifyitems(config, items):
    from virtual_swath_index.demo.inputs import has_earthdata_credentials

    if has_earthdata_credentials():
        return
    skip = pytest.mark.skip(reason="no Earthdata credentials (~/.netrc or EARTHDATA_USERNAME)")
    for item in items:
        if item.get_closest_marker("network"):
            item.add_marker(skip)
