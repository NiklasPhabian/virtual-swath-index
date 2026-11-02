import numpy as np
import pytest
from zarr.core.sync import sync

from virtualizarr_dggs import query
from virtualizarr_dggs.convention import ChunkCoverMeta
from tests.conftest import SWATH_CHUNK, SWATH_SHAPE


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
