import numpy as np
import pytest
import zarr
from zarr.core.sync import sync

from virtual_swath_index import query
from virtual_swath_index.convention import ChunkCoverMeta, ConventionError
from tests.conftest import SWATH_CHUNK, SWATH_SHAPE, swath_grid


def _meta():
    return ChunkCoverMeta(scheme="stare", array_shape=SWATH_SHAPE, chunk_shape=SWATH_CHUNK,
                          geolocation={"lat": "lat", "lon": "lon"},
                          cover={"strategy": "hull", "level": 8, "dilation_level": 11},
                          arrays=("sea_surface_temperature",))


def test_chunk_keys_follow_c_order_and_array_path(native_store):
    _, root = native_store
    meta = _meta()
    mask = np.zeros(meta.chunks_per_axis(), dtype=bool)  # (3, 4)
    mask[0, 0] = mask[2, 3] = mask[1, 1] = True
    keys = query.chunk_keys(root["sea_surface_temperature"], mask)
    assert keys == ["sea_surface_temperature/c/0/0", "sea_surface_temperature/c/1/1",
                    "sea_surface_temperature/c/2/3"]


def test_fetched_bytes_sums_getsize_of_selected_chunks_only(native_store):
    _, root = native_store
    arr = root["sea_surface_temperature"]
    mask = np.zeros((3, 4), dtype=bool)
    assert query.fetched_bytes(arr, mask) == 0
    mask[1, 2] = mask[2, 3] = True
    expected = sum(sync(arr.store.getsize(k)) for k in
                   ("sea_surface_temperature/c/1/2", "sea_surface_temperature/c/2/3"))
    assert expected > 0
    assert query.fetched_bytes(arr, mask) == expected


def test_read_chunks_fills_nan_outside_selection_and_values_inside(native_store):
    _, root = native_store
    meta = _meta()
    mask = np.zeros((3, 4), dtype=bool)
    mask[1, 1] = mask[2, 3] = True
    out = query.read_chunks(root, meta, mask, ("sea_surface_temperature", "lat"))
    assert set(out) == {"sea_surface_temperature", "lat"}
    for name in out:
        a = out[name]
        assert a.shape == SWATH_SHAPE and a.dtype == np.float64
        full = root[name][:]
        sel = np.zeros(SWATH_SHAPE, dtype=bool)
        sel[meta.chunk_slice(5)] = True   # k = 1*4 + 1
        sel[meta.chunk_slice(11)] = True  # k = 2*4 + 3 (ragged)
        assert np.isnan(a[~sel]).all()
        np.testing.assert_array_equal(a[sel], full[sel].astype(np.float64))


def test_read_chunks_with_empty_mask_touches_no_chunk(native_store):
    _, root = native_store
    out = query.read_chunks(root, _meta(), np.zeros((3, 4), dtype=bool), ("lat",))
    assert np.isnan(out["lat"]).all()


@pytest.mark.parametrize("fill", ["not-base64", [1, 2]])
def test_read_geolocation_rejects_invalid_fill_metadata(native_store, fill):
    repo, _ = native_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    root["lat"].attrs["_FillValue"] = fill
    with pytest.raises(ConventionError, match="_FillValue"):
        query.read_geolocation(root["lat"])


def test_read_geolocation_masks_missing_values_as_well_as_fill(native_store):
    repo, _ = native_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    lat = root["lat"]
    lat.attrs["_FillValue"] = -999.0
    lat.attrs["missing_value"] = [-777.0, -888.0]
    lat[0, :3] = [-999.0, -777.0, -888.0]
    values = query.read_geolocation(lat)
    assert np.isnan(values[0, :3]).all()
    assert np.isfinite(values[0, 3])


@pytest.mark.parametrize(("reference", "offsets", "expected"), [
    (np.iinfo(np.int64).max - 1, [0, 1], [np.iinfo(np.int64).max - 1, np.iinfo(np.int64).max]),
    (np.iinfo(np.int64).min + 1, [0, -1], [np.iinfo(np.int64).min + 1, np.iinfo(np.int64).min]),
])
def test_observation_time_addition_preserves_int64_boundaries(reference, offsets, expected):
    from virtual_swath_index.collection import _observation_times_ns
    result = _observation_times_ns(int(reference), np.asarray(offsets, dtype=np.int64))
    np.testing.assert_array_equal(result, np.asarray(expected, dtype=np.int64))


@pytest.mark.parametrize(("reference", "offset"), [
    (np.iinfo(np.int64).max, 1),
    (np.iinfo(np.int64).min, -1),
])
def test_observation_time_addition_rejects_int64_overflow(reference, offset):
    from virtual_swath_index.collection import _observation_times_ns
    with pytest.raises(ConventionError, match="nanosecond range"):
        _observation_times_ns(int(reference), np.asarray([offset], dtype=np.int64))


def test_observation_offset_rejects_float_rounded_past_int64_max():
    from virtual_swath_index.collection import _offsets_to_ns
    with pytest.raises(ConventionError, match="nanosecond range"):
        _offsets_to_ns(np.asarray([2**63 / 1_000_000_000], dtype=np.float64))


def test_observation_offset_rejects_float_multiplication_overflow():
    from virtual_swath_index.collection import _offsets_to_ns
    with pytest.raises(ConventionError, match="nanosecond"):
        _offsets_to_ns(np.asarray([1e308], dtype=np.float64))


def _loop_oracle(stare, lat, lon, region, level):
    out = np.zeros(lat.shape, dtype=bool)
    for idx in np.ndindex(lat.shape):
        if not (np.isfinite(lat[idx]) and np.isfinite(lon[idx])):
            continue
        lo, hi = stare.spans(stare.cells(np.array([lat[idx]]), np.array([lon[idx]]), level))[0]
        out[idx] = any(lo <= r_hi and hi >= r_lo for r_lo, r_hi in region)
    return out


@pytest.mark.parametrize("level", [8, 11])
def test_pixels_in_region_matches_per_pixel_oracle(stare, level):
    lat, lon = swath_grid()
    lat[2, 5] = np.nan
    lon[7, :] = np.nan
    ring_lat = np.array([30.05, 30.05, 30.15, 30.15])
    ring_lon = np.array([-119.95, -119.80, -119.80, -119.95])
    region = stare.region_cover(ring_lat, ring_lon, 11)
    got = query.pixels_in_region(lat, lon, region, scheme=stare, level=level)
    expected = _loop_oracle(stare, lat, lon, region, level)
    assert got.shape == lat.shape and got.dtype == bool
    assert expected.any() and not expected.all(), "region must split the swath for the test to bite"
    np.testing.assert_array_equal(got, expected)
    assert not got[2, 5] and not got[7].any()


def test_pixels_in_region_is_all_false_for_disjoint_region(stare):
    lat, lon = swath_grid()
    far = stare.region_cover(np.array([-40.0, -40.0, -39.0, -39.0]), np.array([10.0, 11.0, 11.0, 10.0]), 10)
    assert not query.pixels_in_region(lat, lon, far, scheme=stare, level=11).any()


def test_read_chunks_refuses_geolocation_not_cochunked_with_the_cover_grid(native_store):
    repo, _ = native_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    root.create_array("odd_lat", shape=SWATH_SHAPE, chunks=(4, 4), dtype="f8")
    with pytest.raises(ConventionError, match="odd_lat"):
        query.read_chunks(root, _meta(), np.ones((3, 4), dtype=bool), ("odd_lat",))
