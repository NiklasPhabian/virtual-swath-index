import numpy as np
import pytest

from virtualizarr_dggs import build, hull, spans
from virtualizarr_dggs.convention import ConventionError

LEVEL, DILATION = 8, 11
SHAPE, CHUNK = (60, 90), (20, 30)


def _grid(lat0, lon0, dlat, dlon):
    i, j = np.meshgrid(np.arange(SHAPE[0], dtype=float), np.arange(SHAPE[1], dtype=float), indexing="ij")
    lat = lat0 + dlat * i + 0.2 * dlat * np.sin(j / 10)
    lon = lon0 + dlon * j + 0.3 * dlon * np.cos(i / 7)
    lon = ((lon + 180.0) % 360.0) - 180.0
    return lat, lon


def _swaths():
    mid = _grid(30.0, -120.0, 0.01, 0.01)
    antimeridian = _grid(-10.0, 179.5, 0.01, 0.01)
    pole = _grid(89.0, -170.0, 0.01, 4.0)
    ragged_lat, ragged_lon = _grid(30.0, -120.0, 0.01, 0.01)
    ragged_lat[0, ::3] = np.nan
    ragged_lon[::7, -1] = np.nan
    sparse_lat, sparse_lon = np.full(SHAPE, np.nan), np.full(SHAPE, np.nan)
    sparse_lat[5::CHUNK[0], 7::CHUNK[1]] = mid[0][5::CHUNK[0], 7::CHUNK[1]]
    sparse_lon[5::CHUNK[0], 7::CHUNK[1]] = mid[1][5::CHUNK[0], 7::CHUNK[1]]
    return {"mid": mid, "antimeridian": antimeridian, "pole": pole,
            "ragged": (ragged_lat, ragged_lon), "sparse": (sparse_lat, sparse_lon)}


def _chunk_slices(shape, chunk):
    for i in range(0, shape[0], chunk[0]):
        for j in range(0, shape[1], chunk[1]):
            yield slice(i, i + chunk[0]), slice(j, j + chunk[1])


@pytest.mark.parametrize("name", ["mid", "antimeridian", "pole", "ragged", "sparse"])
def test_every_pixel_dilation_cell_is_contained_by_its_chunk_cover(stare, name):
    lat, lon = _swaths()[name]
    cc = build.build(lat, lon, CHUNK, scheme=stare, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    assert cc.meta.array_shape == SHAPE and cc.meta.cover == {"strategy": "hull", "level": LEVEL,
                                                               "dilation_level": DILATION}
    for k, (si, sj) in enumerate(_chunk_slices(SHAPE, CHUNK)):
        la, lo = lat[si, sj], lon[si, sj]
        ok = np.isfinite(la) & np.isfinite(lo)
        if not ok.any():
            assert cc.chunk(k).shape[0] == 0
            continue
        pixel_spans = stare.spans(stare.cells(la[ok], lo[ok], DILATION))
        assert spans.contains(cc.chunk(k), pixel_spans).all(), f"{name} chunk {k} has an uncovered pixel"


def test_intersecting_has_zero_false_negatives_against_brute_force(stare):
    lat, lon = _swaths()["mid"]
    cc = build.build(lat, lon, CHUNK, scheme=stare, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    region = stare.region_cover(np.array([30.2, 30.2, 30.35, 30.35]), np.array([-119.8, -119.6, -119.6, -119.8]), 12)
    mask = cc.intersecting(region, stare).ravel()
    brute = np.zeros(mask.size, dtype=bool)
    for k, (si, sj) in enumerate(_chunk_slices(SHAPE, CHUNK)):
        cells = spans.coalesce(stare.spans(stare.cells(lat[si, sj].ravel(), lon[si, sj].ravel(), DILATION)))
        brute[k] = spans.intersects(region, cells)
    assert brute.any() and not brute.all()
    assert mask[brute].all(), "a chunk holding pixels in the region was not selected"


def test_chunk_samples_uses_boundary_when_valid_else_all_valid():
    lat, lon = _grid(30.0, -120.0, 0.01, 0.01)
    la, lo = lat[:CHUNK[0], :CHUNK[1]].copy(), lon[:CHUNK[0], :CHUNK[1]].copy()
    assert build.chunk_samples(la, lo).shape[0] == 2 * (CHUNK[0] + CHUNK[1]) - 4
    la[0, 0] = np.nan
    assert build.chunk_samples(la, lo).shape[0] == CHUNK[0] * CHUNK[1] - 1
    assert build.chunk_samples(np.full((2, 2), np.nan), np.zeros((2, 2))) is None


def test_build_refuses_shape_mismatch_and_bad_levels(stare):
    lat, lon = _grid(30.0, -120.0, 0.01, 0.01)
    with pytest.raises(ConventionError):
        build.build(lat, lon[:, :-1], CHUNK, scheme=stare, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    with pytest.raises(ConventionError):
        build.build(lat.ravel(), lon.ravel(), CHUNK, scheme=stare, level=LEVEL, dilation_level=DILATION,
                    arrays=("sst",))
    with pytest.raises(ValueError):
        build.build(lat, lon, CHUNK, scheme=stare, level=LEVEL, dilation_level=99, arrays=("sst",))


def test_build_propagates_hull_error_for_a_hemisphere_chunk(stare):
    lat = np.zeros((1, 3)); lon = np.array([[0.0, 120.0, -120.0]])
    with pytest.raises(hull.HullError):
        build.build(lat, lon, (1, 3), scheme=stare, level=LEVEL, dilation_level=DILATION, arrays=("sst",))


def test_build_handles_a_ragged_chunk_grid(stare):
    """array_shape is not a multiple of chunk_shape: the grid is ceil-division and the last row/column
    chunks must cover their (smaller) remainder, not drop it."""
    shape, chunk = (25, 35), (20, 30)
    i, j = np.meshgrid(np.arange(shape[0], dtype=float), np.arange(shape[1], dtype=float), indexing="ij")
    lat = 30.0 + 0.01 * i + 0.002 * np.sin(j / 10)
    lon = -120.0 + 0.01 * j + 0.003 * np.cos(i / 7)
    cc = build.build(lat, lon, chunk, scheme=stare, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    assert cc.meta.array_shape == shape
    assert cc.meta.chunks_per_axis() == (2, 2)

    def _ragged_slices():
        for i0 in range(0, shape[0], chunk[0]):
            for j0 in range(0, shape[1], chunk[1]):
                yield slice(i0, min(i0 + chunk[0], shape[0])), slice(j0, min(j0 + chunk[1], shape[1]))

    for k, (si, sj) in enumerate(_ragged_slices()):
        la, lo = lat[si, sj], lon[si, sj]
        pixel_spans = stare.spans(stare.cells(la.ravel(), lo.ravel(), DILATION))
        assert spans.contains(cc.chunk(k), pixel_spans).all(), f"ragged chunk {k} has an uncovered pixel"
    # Last row/column chunks cover the ragged remainder (5 rows, 5 cols), not just a full 20x30 block.
    last_row_si, last_row_sj = slice(20, 25), slice(0, 30)
    last_col_si, last_col_sj = slice(0, 20), slice(30, 35)
    for si, sj, k in [(last_row_si, last_row_sj, 2), (last_col_si, last_col_sj, 1)]:
        la, lo = lat[si, sj], lon[si, sj]
        pixel_spans = stare.spans(stare.cells(la.ravel(), lo.ravel(), DILATION))
        assert spans.contains(cc.chunk(k), pixel_spans).all()


def test_classmethod_delegates(stare):
    from virtualizarr_dggs import ChunkCovers
    lat, lon = _swaths()["mid"]
    a = ChunkCovers.build(lat, lon, CHUNK, scheme=stare, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    b = build.build(lat, lon, CHUNK, scheme=stare, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    assert np.array_equal(a.ranges, b.ranges) and a.meta == b.meta
