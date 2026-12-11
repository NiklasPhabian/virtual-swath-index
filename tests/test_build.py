import numpy as np
import pytest

from virtual_swath_index import build, hull, spans
from virtual_swath_index.convention import ConventionError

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


def _assert_pixel_cells_covered(scheme, cc, lat, lon, cell_level, name):
    for k, (si, sj) in enumerate(_chunk_slices(lat.shape, cc.meta.chunk_shape)):
        la, lo = lat[si, sj], lon[si, sj]
        ok = np.isfinite(la) & np.isfinite(lo)
        if not ok.any():
            assert cc.chunk(k).shape[0] == 0
            continue
        pixel_spans = scheme.spans(scheme.cells(la[ok], lo[ok], cell_level))
        covered = spans.contains(cc.chunk(k), pixel_spans)
        assert covered.all(), f"{name} chunk {k}: {np.count_nonzero(~covered)} uncovered pixel cells"


@pytest.mark.parametrize("name", ["mid", "antimeridian", "pole", "ragged", "sparse"])
def test_every_pixel_dilation_cell_is_contained_by_its_chunk_cover(scheme, name):
    lat, lon = _swaths()[name]
    cc = build.build(lat, lon, CHUNK, scheme=scheme, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    assert cc.meta.array_shape == SHAPE and cc.meta.cover == {"strategy": "hull", "level": LEVEL,
                                                               "dilation_level": DILATION}
    _assert_pixel_cells_covered(scheme, cc, lat, lon, DILATION, name)


@pytest.mark.parametrize("dilation_level", [16, 18, 20])
@pytest.mark.parametrize("name", ["mid", "sparse"])
def test_build_succeeds_at_fine_dilation_levels(scheme, name, dilation_level):
    """At dilation_level >= 16, dilated_hull_ring's octagon edges are ~4e-5 rad or shorter;
    this is a regression test for a RustSTARE convex_cover tolerance bug (fixed upstream in
    stare-geometry's build_constraints) that rejected such fine, genuinely convex rings."""
    lat, lon = _swaths()[name]
    cc = build.build(lat, lon, CHUNK, scheme=scheme, level=dilation_level, dilation_level=dilation_level,
                      arrays=("sst",))
    assert cc.meta.array_shape == SHAPE


@pytest.mark.parametrize("level, dilation_level", [(12, 10), (13, 9)])
@pytest.mark.parametrize("name", ["mid", "antimeridian"])
def test_pixel_dilation_cell_is_covered_when_cover_is_finer_than_dilation(scheme, name, level, dilation_level):
    """With level > dilation_level the cover resolves the dilation cell, so delta must reach a whole cell
    diameter from the pixel centre; at level <= dilation_level coarse cover cells hide a short delta."""
    lat, lon = _swaths()[name]
    cc = build.build(lat, lon, CHUNK, scheme=scheme, level=level, dilation_level=dilation_level, arrays=("sst",))
    _assert_pixel_cells_covered(scheme, cc, lat, lon, dilation_level, name)


def test_cover_reaches_095_delta_around_every_pixel_at_readme_settings(scheme):
    level, dilation_level = 10, 13
    delta = 2 * scheme.cell_radius(dilation_level)
    lat, lon = _swaths()["mid"]
    cc = build.build(lat, lon, CHUNK, scheme=scheme, level=level, dilation_level=dilation_level, arrays=("sst",))
    theta = np.arange(8) * (np.pi / 4)
    for k, (si, sj) in enumerate(_chunk_slices(SHAPE, CHUNK)):
        p = hull.unit_vectors(lat[si, sj].ravel(), lon[si, sj].ravel())
        east = p[:, [1, 0, 2]] * [-1.0, 1.0, 0.0]
        east /= np.linalg.norm(east, axis=1, keepdims=True)
        north = np.cross(p, east)
        r = 0.95 * delta
        ring = (np.cos(r) * p[:, None, :] + np.sin(r) * (np.cos(theta)[None, :, None] * east[:, None, :]
                                                         + np.sin(theta)[None, :, None] * north[:, None, :]))
        la, lo = hull.to_latlon(ring.reshape(-1, 3))
        covered = spans.contains(cc.chunk(k), scheme.spans(scheme.cells(la, lo, level)))
        assert covered.all(), f"chunk {k}: {np.count_nonzero(~covered)} uncovered points at 0.95 delta"


def test_intersecting_has_zero_false_negatives_against_brute_force(scheme):
    lat, lon = _swaths()["mid"]
    cc = build.build(lat, lon, CHUNK, scheme=scheme, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    region = scheme.region_cover(np.array([30.2, 30.2, 30.35, 30.35]), np.array([-119.8, -119.6, -119.6, -119.8]), 12)
    mask = cc.intersecting(region, scheme).ravel()
    brute = np.zeros(mask.size, dtype=bool)
    for k, (si, sj) in enumerate(_chunk_slices(SHAPE, CHUNK)):
        cells = spans.coalesce(scheme.spans(scheme.cells(lat[si, sj].ravel(), lon[si, sj].ravel(), DILATION)))
        brute[k] = spans.intersects(region, cells)
    assert brute.any() and not brute.all()
    assert mask[brute].all(), "a chunk holding pixels in the region was not selected"
    # Independent of the scheme: any pixel centre inside the spherical rectangle forces its chunk to be selected.
    from tests.test_demo_query import _inside_spherical_convex_polygon

    rect_lat, rect_lon = np.array([30.2, 30.2, 30.35, 30.35]), np.array([-119.8, -119.6, -119.6, -119.8])
    inside = _inside_spherical_convex_polygon(lat, lon, rect_lat, rect_lon)
    assert inside.any()
    for k, (si, sj) in enumerate(_chunk_slices(SHAPE, CHUNK)):
        if inside[si, sj].any():
            assert mask[k], f"chunk {k} holds a pixel centre inside the region but was pruned"


def test_intersecting_refuses_a_region_from_the_other_scheme(scheme):
    lat, lon = _swaths()["mid"]
    cc = build.build(lat, lon, CHUNK, scheme=scheme, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    other = "s2" if scheme.name == "stare" else "stare"
    with pytest.raises(ConventionError, match="scheme"):
        cc.intersecting(np.array([[0, 1]], dtype=np.uint64), other)


def test_chunk_samples_uses_boundary_when_valid_else_all_valid():
    lat, lon = _grid(30.0, -120.0, 0.01, 0.01)
    la, lo = lat[:CHUNK[0], :CHUNK[1]].copy(), lon[:CHUNK[0], :CHUNK[1]].copy()
    assert build.chunk_samples(la, lo).shape[0] == 2 * (CHUNK[0] + CHUNK[1]) - 4
    la[0, 0] = np.nan
    assert build.chunk_samples(la, lo).shape[0] == CHUNK[0] * CHUNK[1] - 1
    assert build.chunk_samples(np.full((2, 2), np.nan), np.zeros((2, 2))) is None


def test_build_refuses_shape_mismatch_and_bad_levels(scheme):
    lat, lon = _grid(30.0, -120.0, 0.01, 0.01)
    with pytest.raises(ConventionError):
        build.build(lat, lon[:, :-1], CHUNK, scheme=scheme, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    with pytest.raises(ConventionError):
        build.build(lat.ravel(), lon.ravel(), CHUNK, scheme=scheme, level=LEVEL, dilation_level=DILATION,
                    arrays=("sst",))
    with pytest.raises(ValueError):
        build.build(lat, lon, CHUNK, scheme=scheme, level=LEVEL, dilation_level=99, arrays=("sst",))


@pytest.mark.parametrize("level, dilation_level", [(99, 11), (-1, 11), (True, 11), (8.0, 11), (8, 31), (8, False)])
def test_build_refuses_bad_levels_even_when_every_chunk_is_empty(scheme, level, dilation_level):
    lat = np.full(SHAPE, np.nan)
    with pytest.raises(ConventionError, match="level"):
        build.build(lat, lat, CHUNK, scheme=scheme, level=level, dilation_level=dilation_level, arrays=("sst",))


def test_build_propagates_hull_error_for_a_hemisphere_chunk(scheme):
    lat = np.zeros((1, 3)); lon = np.array([[0.0, 120.0, -120.0]])
    with pytest.raises(hull.HullError):
        build.build(lat, lon, (1, 3), scheme=scheme, level=LEVEL, dilation_level=DILATION, arrays=("sst",))


def test_build_handles_a_ragged_chunk_grid(scheme):
    """array_shape is not a multiple of chunk_shape: the grid is ceil-division and the last row/column
    chunks must cover their (smaller) remainder, not drop it."""
    shape, chunk = (25, 35), (20, 30)
    i, j = np.meshgrid(np.arange(shape[0], dtype=float), np.arange(shape[1], dtype=float), indexing="ij")
    lat = 30.0 + 0.01 * i + 0.002 * np.sin(j / 10)
    lon = -120.0 + 0.01 * j + 0.003 * np.cos(i / 7)
    cc = build.build(lat, lon, chunk, scheme=scheme, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    assert cc.meta.array_shape == shape
    assert cc.meta.chunks_per_axis() == (2, 2)

    def _ragged_slices():
        for i0 in range(0, shape[0], chunk[0]):
            for j0 in range(0, shape[1], chunk[1]):
                yield slice(i0, min(i0 + chunk[0], shape[0])), slice(j0, min(j0 + chunk[1], shape[1]))

    for k, (si, sj) in enumerate(_ragged_slices()):
        la, lo = lat[si, sj], lon[si, sj]
        pixel_spans = scheme.spans(scheme.cells(la.ravel(), lo.ravel(), DILATION))
        assert spans.contains(cc.chunk(k), pixel_spans).all(), f"ragged chunk {k} has an uncovered pixel"
    # Last row/column chunks cover the ragged remainder (5 rows, 5 cols), not just a full 20x30 block.
    last_row_si, last_row_sj = slice(20, 25), slice(0, 30)
    last_col_si, last_col_sj = slice(0, 20), slice(30, 35)
    for si, sj, k in [(last_row_si, last_row_sj, 2), (last_col_si, last_col_sj, 1)]:
        la, lo = lat[si, sj], lon[si, sj]
        pixel_spans = scheme.spans(scheme.cells(la.ravel(), lo.ravel(), DILATION))
        assert spans.contains(cc.chunk(k), pixel_spans).all()


def test_classmethod_delegates(scheme):
    from virtual_swath_index import ChunkCovers
    lat, lon = _swaths()["mid"]
    a = ChunkCovers.build(lat, lon, CHUNK, scheme=scheme, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    b = build.build(lat, lon, CHUNK, scheme=scheme, level=LEVEL, dilation_level=DILATION, arrays=("sst",))
    assert np.array_equal(a.ranges, b.ranges) and a.meta == b.meta


def _bow_tie_swath(n_scans=6, n_pixels=240, n_detectors=10, altitude=705.0, radius=6371.0):
    """Whisk-broom geometry like MODIS: each mirror sweep images `n_detectors` lines whose along-track spread
    grows towards the swath edge, so consecutive sweeps overlap there and line order reverses (the bow-tie)."""
    inclination = np.radians(98.2)
    scan = np.radians(np.linspace(-55.0, 55.0, n_pixels))
    tilt = (np.arange(n_detectors) - (n_detectors - 1) / 2) / altitude  # 1 km lines at nadir
    xyz = np.empty((n_scans * n_detectors, n_pixels, 3))
    for k in range(n_scans):
        u = np.radians(30.0) + k * 10.0 / radius  # 10 km of ground track per sweep
        nadir = np.array([np.cos(u), np.sin(u) * np.cos(inclination), np.sin(u) * np.sin(inclination)])
        along = np.array([-np.sin(u), np.cos(u) * np.cos(inclination), np.cos(u) * np.sin(inclination)])
        across = np.cross(nadir, along)
        sat = nadir * (radius + altitude)
        for d in range(n_detectors):
            look = (-np.cos(tilt[d]) * np.cos(scan)[:, None] * nadir
                    + np.cos(tilt[d]) * np.sin(scan)[:, None] * across + np.sin(tilt[d]) * along)
            b = look @ sat
            t = -b - np.sqrt(b * b - (sat @ sat - radius * radius))
            xyz[k * n_detectors + d] = (sat + t[:, None] * look) / radius
    progress = xyz @ np.array([-np.sin(np.radians(30.0)), np.cos(np.radians(30.0)) * np.cos(inclination),
                               np.cos(np.radians(30.0)) * np.sin(inclination)])
    lat, lon = hull.to_latlon(xyz)
    return lat, lon, progress


@pytest.mark.parametrize("chunk", [(60, 240), (25, 120), (7, 80), (13, 240)])
@pytest.mark.parametrize("level,dilation_level", [(10, 13), (12, 27)])
def test_every_pixel_of_a_bow_tie_swath_lies_in_its_chunk_cover(scheme, chunk, level, dilation_level):
    lat, lon, progress = _bow_tie_swath()
    # The geometry must really fold: at the swath edge the first line of a sweep lies behind the last line
    # of the previous sweep, while at nadir line order is monotone.
    assert progress[10, 0] < progress[9, 0] and progress[10, -1] < progress[9, -1]
    assert np.all(np.diff(progress[:, progress.shape[1] // 2]) > 0)
    cc = build.build(lat, lon, chunk, scheme=scheme, level=level, dilation_level=dilation_level, arrays=("a",))
    for k in range(cc.meta.n_chunks()):
        sl = cc.meta.chunk_slice(k)
        cells = scheme.spans(scheme.cells(lat[sl], lon[sl], 24))
        assert spans.intersects_each(cc.chunk(k), cells).all(), f"chunk {k} cover misses one of its own pixels"
