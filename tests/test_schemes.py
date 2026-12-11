import math

import numpy as np
import pytest

from virtual_swath_index import schemes, spans


def test_scheme_name_accepts_string_or_scheme_object():
    class Fake:
        name = "s2"

    assert schemes.scheme_name("stare") == "stare"
    assert schemes.scheme_name(Fake()) == "s2"
    with pytest.raises(TypeError):
        schemes.scheme_name(42)


def test_get_refuses_unknown_scheme():
    with pytest.raises(ValueError):
        schemes.get("healpix")


def test_stare_scheme_satisfies_protocol(stare):
    assert isinstance(stare, schemes.Scheme)
    assert stare.name == "stare" and stare.max_level == 27
    assert schemes.get("stare").name == "stare"


def test_stare_cells_follow_input_shape_and_match_oracle(stare, oracle):
    lat = np.array([[10.0, 20.0], [-30.0, 45.0]])
    lon = np.array([[100.0, -100.0], [179.9, 0.0]])
    got = stare.cells(lat, lon, 12)
    assert got.shape == (2, 2) and got.dtype == np.uint64
    assert np.array_equal(got.ravel(), oracle.latlon_to_sid(lat.ravel(), lon.ravel(), 12))


def test_stare_spans_match_oracle(stare, oracle):
    cells = stare.cells(np.array([1.0, 2.0]), np.array([3.0, 4.0]), 9)
    assert np.array_equal(stare.spans(cells), oracle.sid_span(cells))


def test_stare_region_cover_is_canonical_and_matches_oracle(stare, oracle):
    from virtual_swath_index import spans

    lat = np.array([0.0, 0.0, 1.0, 1.0])
    lon = np.array([0.0, 1.0, 1.0, 0.0])
    got = stare.region_cover(lat, lon, 8)
    spans.validate(got)
    assert np.array_equal(got, oracle.convex_cover(lat, lon, 8))


def test_stare_query_cover_handles_concavity_orientation_and_convex_parity(stare):
    from virtual_swath_index.query import pixels_in_region

    lat = np.array([0.0, 0.0, 1.0, 1.0, 3.0, 3.0])
    lon = np.array([0.0, 4.0, 4.0, 1.0, 1.0, 0.0])
    region = stare.query_cover(lat, lon, 10)
    np.testing.assert_array_equal(region, stare.query_cover(lat[::-1], lon[::-1], 10))
    np.testing.assert_array_equal(
        pixels_in_region(np.array([0.5, 0.5, 2.0, 2.0]), np.array([0.5, 3.0, 0.5, 2.0]),
                         region, scheme=stare, level=13),
        [True, True, True, False],
    )
    convex_lat = np.array([0.0, 0.0, 1.0, 1.0])
    convex_lon = np.array([0.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(
        stare.query_cover(convex_lat, convex_lon, 10),
        stare.region_cover(convex_lat, convex_lon, 10),
    )


def test_stare_cell_radius_halves_per_level_and_bounds_a_level_0_trixel(stare):
    assert stare.cell_radius(0) == pytest.approx(math.pi / 2)
    assert stare.cell_radius(5) == pytest.approx(stare.cell_radius(4) / 2)
    # Level-0 circumradius is arccos(1/sqrt(3)); the bound must exceed it.
    assert stare.cell_radius(0) > math.acos(1 / math.sqrt(3))


@pytest.mark.parametrize("level", [8, 16])
def test_stare_cell_radius_bounds_sampled_trixels(stare, level):
    """No vertex API: sample each trixel densely around a random point and check its sampled extent. The
    trixel fits a disc of radius cell_radius about its sample centroid, and its diameter is within
    2*cell_radius — the bound build relies on (edges are ~1.5x cell_radius, so this is not an edge bound)."""
    from virtual_swath_index import hull

    bound = stare.cell_radius(level)
    rng = np.random.default_rng(level)
    for p in hull._normalise(rng.normal(size=(200, 3))):
        e1, e2 = hull._tangent_basis(p)
        r = 2.5 * bound * np.sqrt(rng.uniform(size=5000))
        th = rng.uniform(0.0, 2 * np.pi, size=5000)
        q = np.cos(r)[:, None] * p + np.sin(r)[:, None] * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
        q = np.vstack((p, hull._normalise(q)))
        lo_bound = stare.spans(stare.cells(*hull.to_latlon(q), level))[:, 0]
        cell = q[lo_bound == lo_bound[0]]
        assert cell.shape[0] > 20
        centre = hull._normalise(cell.mean(axis=0))
        assert np.arccos(np.clip(cell @ centre, -1, 1)).max() <= bound
        assert np.arccos(np.clip(cell @ cell.T, -1, 1)).max() <= 2 * bound


# ---- S2 backend -----------------------------------------------------------------------------------------------

import subprocess
import sys
import textwrap


@pytest.fixture(scope="module")
def s2g():
    return pytest.importorskip("s2geometry")


@pytest.fixture(scope="module")
def s2(s2g):
    return schemes.get("s2")


def _s2_cell_id(s2g, lat, lon, level):
    return s2g.S2CellId(s2g.S2LatLng.FromDegrees(float(lat), float(lon))).parent(level).id()


def test_s2_scheme_identity(s2):
    assert isinstance(s2, schemes.Scheme)
    assert s2.name == "s2" and s2.max_level == 30


@pytest.mark.parametrize("level", [0, 1, 10, 22, 30])
def test_s2_cells_match_direct_s2geometry(s2, s2g, level):
    lat = np.array([[0.0, 0.0], [45.0, -45.0], [89.9, -89.9], [10.0, -10.0]])
    lon = np.array([[0.0, 90.0], [179.999, -179.999], [180.0, -180.0], [179.5, -179.5]])
    got = s2.cells(lat, lon, level)
    assert got.shape == lat.shape and got.dtype == np.uint64
    expected = [_s2_cell_id(s2g, a, b, level) for a, b in zip(lat.ravel(), lon.ravel())]
    assert got.ravel().tolist() == expected


def test_s2_cells_empty_and_scalar_shapes(s2):
    for shape in [(0,), (0, 3)]:
        got = s2.cells(np.empty(shape), np.empty(shape), 5)
        assert got.shape == shape and got.dtype == np.uint64
    assert s2.cells(np.array(1.0), np.array(2.0), 5).shape == ()


@pytest.mark.parametrize("lat,lon", [(91.0, 0.0), (-90.5, 0.0), (0.0, 180.5), (0.0, -181.0), (np.nan, 0.0), (0.0, np.inf)])
def test_s2_cells_refuse_bad_coordinates(s2, lat, lon):
    with pytest.raises(ValueError):
        s2.cells(np.array([lat]), np.array([lon]), 5)


def test_s2_cells_refuse_shape_mismatch(s2):
    with pytest.raises(ValueError):
        s2.cells(np.zeros(2), np.zeros(3), 5)


@pytest.mark.parametrize("level", ["beyond", -1, 1.5, True, "5", None])
def test_cells_refuse_bad_levels(scheme, level):
    level = scheme.max_level + 1 if level == "beyond" else level
    with pytest.raises(ValueError):
        scheme.cells(np.zeros(1), np.zeros(1), level)


def test_s2_spans_match_direct_range_min_max(s2, s2g):
    ids = [s2g.S2CellId.FromFacePosLevel(f, 0, 0).id() for f in range(6)]
    ids += [_s2_cell_id(s2g, la, lo, lv) for la, lo in [(10, 20), (-80, 170), (0, 180)] for lv in (1, 12, 30)]
    got = s2.spans(np.array(ids, dtype=np.uint64))
    assert got.shape == (len(ids), 2) and got.dtype == np.uint64
    for (lo, hi), i in zip(got.tolist(), ids):
        c = s2g.S2CellId(int(i))
        assert (lo, hi) == (c.range_min().id(), c.range_max().id())
    assert got[:, 1].max() > 2**63


def test_s2_spans_flatten_and_empty(s2, s2g):
    ids = s2.cells(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0], [7.0, 8.0]]), 8)
    assert s2.spans(ids).shape == (4, 2)
    empty = s2.spans(np.empty((0,), dtype=np.uint64))
    assert empty.shape == (0, 2) and empty.dtype == np.uint64
    assert s2.spans(np.empty((0, 3), dtype=np.uint64)).shape == (0, 2)


@pytest.mark.parametrize("bad", [0, 2**64 - 1, 2, 2**63])
def test_s2_spans_refuse_invalid_ids(s2, bad):
    with pytest.raises(ValueError):
        s2.spans(np.array([bad], dtype=np.uint64))


def test_s2_spans_refuse_non_integer_ids(s2):
    with pytest.raises(ValueError):
        s2.spans(np.array([1.5]))


@pytest.mark.parametrize("level", [0, 8, 16, 30])
def test_s2_cell_radius_bounds_actual_cell_vertices(s2, s2g, level):
    rng = np.random.default_rng(level)
    ids = [s2g.S2CellId.FromFacePosLevel(f, 0, 0).id() for f in range(6)] if level == 0 else []
    lat, lon = rng.uniform(-90, 90, 60), rng.uniform(-180, 180, 60)
    ids += [_s2_cell_id(s2g, a, b, level) for a, b in zip(lat, lon)]
    if level > 0:
        ids += [s2g.S2CellId.FromFacePosLevel(f, 0, level).id() for f in range(6)]
    worst = 0.0
    for i in ids:
        cell = s2g.S2Cell(s2g.S2CellId(int(i)))
        centre = cell.GetCenter()
        worst = max(worst, max(s2g.S1Angle(centre, cell.GetVertex(k)).radians() for k in range(4)))
    assert worst <= s2.cell_radius(level)
    assert s2.cell_radius(level) == 3.0 * 2.0**-level


_BLOCK = textwrap.dedent(
    """
    import importlib.abc, sys

    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] == {blocked!r}:
                raise ImportError("blocked " + name)

    sys.meta_path.insert(0, Block())
    """
)


def _run(blocked, body):
    code = _BLOCK.format(blocked=blocked) + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_s2_path_never_imports_ruststare(s2g):
    r = _run(
        "ruststare",
        """
        import numpy as np
        from virtual_swath_index import schemes
        s = schemes.get("s2")
        c = s.cells(np.array([10.0]), np.array([20.0]), 8)
        assert s.spans(c).shape == (1, 2)
        assert "ruststare" not in sys.modules
        """,
    )
    assert r.returncode == 0, r.stderr


def test_s2_missing_s2geometry_gives_actionable_error():
    r = _run("s2geometry", 'from virtual_swath_index import schemes\nschemes.get("s2")\n')
    assert r.returncode != 0
    assert "ImportError" in r.stderr and "s2geometry" in r.stderr and "pip install" in r.stderr and "s2geometry>=0.14" in r.stderr and "[s2]" in r.stderr


# ---- Shared Scheme contract (runs for STARE and S2) -------------------------------------------------------------


def test_scheme_satisfies_protocol_and_registry_roundtrip(scheme):
    assert isinstance(scheme, schemes.Scheme)
    assert schemes.get(scheme.name).name == scheme.name
    assert schemes.scheme_name(scheme) == scheme.name
    assert scheme.max_level >= 20


@pytest.mark.parametrize("shape", [(2, 3), (4,), (0,)])
def test_cells_preserve_shape_and_match_pointwise_evaluation(scheme, shape):
    rng = np.random.default_rng(3)
    lat = rng.uniform(-80, 80, shape)
    lon = rng.uniform(-179, 179, shape)
    got = scheme.cells(lat, lon, 12)
    assert got.shape == shape and got.dtype == np.uint64
    for idx in np.ndindex(*shape):
        one = scheme.cells(np.array([lat[idx]]), np.array([lon[idx]]), 12)
        assert got[idx] == one[0]


@pytest.mark.parametrize("level", [8, 12])
def test_points_sharing_a_cell_are_within_twice_the_cell_radius(scheme, level):
    from virtual_swath_index import hull

    rng = np.random.default_rng(11)
    width = 8.0 * scheme.cell_radius(level)
    lat = 20.0 + np.degrees(rng.uniform(0, width, 4000))
    lon = 40.0 + np.degrees(rng.uniform(0, width, 4000))
    cells = scheme.cells(lat, lon, level)
    xyz = hull.unit_vectors(lat, lon)
    for cell in np.unique(cells):
        members = xyz[cells == cell]
        dots = np.clip(members @ members.T, -1, 1)
        assert np.arccos(dots).max() <= 2 * scheme.cell_radius(level) + 1e-12


def test_cells_of_distinct_places_differ_and_antimeridian_sides_are_distinct(scheme):
    got = scheme.cells(np.array([0.0, 0.0, 45.0, -45.0]), np.array([179.99, -179.99, 10.0, 10.0]), 12)
    assert len(set(got.tolist())) == 4


def test_spans_are_canonical_inclusive_and_nested_across_levels(scheme):
    rng = np.random.default_rng(5)
    lat, lon = rng.uniform(-80, 80, 30), rng.uniform(-179, 179, 30)
    coarse = scheme.spans(scheme.cells(lat, lon, 6))
    fine = scheme.spans(scheme.cells(lat, lon, 14))
    for got in (coarse, fine):
        assert got.shape == (30, 2) and got.dtype == np.uint64
        assert (got[:, 0] <= got[:, 1]).all()
    assert (coarse[:, 0] <= fine[:, 0]).all() and (fine[:, 1] <= coarse[:, 1]).all()
    assert ((coarse[:, 0] < fine[:, 0]) | (fine[:, 1] < coarse[:, 1])).all()


def test_spans_of_distinct_same_level_cells_are_disjoint_and_empty_input_is_empty(scheme):
    cells = scheme.cells(np.array([10.0, 10.0, -20.0]), np.array([20.0, 80.0, 150.0]), 8)
    got = spans.coalesce(scheme.spans(cells))
    assert got.shape == (3, 2)
    assert scheme.spans(np.empty(0, dtype=np.uint64)).shape == (0, 2)


def test_cover_contains_the_span_of_a_point_inside_its_region(scheme):
    lat, lon = CONVEX_RING
    cover = scheme.region_cover(lat, lon, 9)
    spans.validate(cover)
    inside = scheme.spans(scheme.cells(np.array([12.0]), np.array([23.0]), scheme.max_level))
    outside = scheme.spans(scheme.cells(np.array([-40.0]), np.array([120.0]), scheme.max_level))
    assert spans.intersects_each(cover, inside).all()
    assert not spans.intersects_each(cover, outside).any()


# ---- S2 polygon covers ----------------------------------------------------------------------------------------

CONVEX_RING = (np.array([10.0, 10.0, 14.0, 14.0]), np.array([20.0, 26.0, 26.0, 20.0]))
CONCAVE_RING = (np.array([0.0, 0.0, 1.0, 1.0, 3.0, 3.0]), np.array([0.0, 4.0, 4.0, 1.0, 1.0, 0.0]))
DATELINE_RING = (np.array([-5.0, -5.0, 5.0, 5.0]), np.array([175.0, -175.0, -175.0, 175.0]))
# Pole-enclosing rings are not "smaller than a hemisphere, away from the pole" in lat/lon terms; this one stays clear.
LEVELS = [4, 9, 14]


def _oracle_points(ring_lat, ring_lon, n=400, seed=0):
    """Random points near the ring plus its vertices and edge midpoints, as (lat, lon) in degrees."""
    from virtual_swath_index import hull

    rng = np.random.default_rng(seed)
    v = hull.unit_vectors(ring_lat, ring_lon)
    centre = v.mean(axis=0)
    centre /= np.linalg.norm(centre)
    spread = np.arccos(np.clip(v @ centre, -1, 1)).max() * 1.3
    jitter = rng.normal(size=(n, 3))
    jitter -= (jitter @ centre)[:, None] * centre
    jitter /= np.linalg.norm(jitter, axis=1, keepdims=True)
    pts = centre + jitter * np.tan(rng.uniform(0, spread, n))[:, None]
    mid = v + np.roll(v, -1, axis=0)
    allp = np.concatenate([pts, v, mid])
    allp /= np.linalg.norm(allp, axis=1, keepdims=True)
    return hull.to_latlon(allp)


def _inside(lat, lon, ring_lat, ring_lon, convex):
    from tests.test_demo_query import _inside_spherical_convex_polygon, _inside_spherical_polygon

    fn = _inside_spherical_convex_polygon if convex else _inside_spherical_polygon
    return fn(lat, lon, ring_lat, ring_lon)


def _assert_covers_inside_points(scheme, cover, ring, convex):
    lat, lon = _oracle_points(*ring)
    inside = _inside(lat, lon, *ring, convex)
    assert inside.sum() > 20
    leaf = scheme.spans(scheme.cells(lat[inside], lon[inside], scheme.max_level))
    assert spans.intersects_each(cover, leaf).all()
    assert cover.dtype == np.uint64 and cover.ndim == 2 and cover.shape[1] == 2
    np.testing.assert_array_equal(cover, spans.coalesce(cover))


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("ring", [CONVEX_RING, DATELINE_RING], ids=["convex", "dateline"])
def test_region_cover_contains_every_interior_and_boundary_point(scheme, ring, level):
    _assert_covers_inside_points(scheme, scheme.region_cover(*ring, level), ring, convex=True)
    _assert_covers_inside_points(scheme, scheme.query_cover(*ring, level), ring, convex=True)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("ring", [CONVEX_RING, DATELINE_RING], ids=["convex", "dateline"])
def test_s2_region_cover_accepts_either_winding(s2, ring, level):
    lat, lon = ring[0][::-1], ring[1][::-1]
    cover = s2.region_cover(lat, lon, level)
    _assert_covers_inside_points(s2, cover, (lat, lon), convex=True)
    np.testing.assert_array_equal(cover, s2.region_cover(*ring, level))


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("ring,convex", [(CONVEX_RING, True), (CONCAVE_RING, False), (DATELINE_RING, True)],
                         ids=["convex", "concave", "dateline"])
def test_query_cover_contains_every_interior_and_boundary_point(scheme, ring, convex, reverse, level):
    lat, lon = (ring[0][::-1], ring[1][::-1]) if reverse else ring
    _assert_covers_inside_points(scheme, scheme.query_cover(lat, lon, level), (lat, lon), convex)


def test_s2_covers_are_conservative_supersets_not_interior_covers(s2, s2g):
    lat, lon = CONVEX_RING
    cover = s2.region_cover(lat, lon, 9)
    # A vertex lies on the boundary, so only a covering (not an interior covering) reaches its cell.
    vertex = s2.spans(s2.cells(lat[:1], lon[:1], 30))
    assert spans.intersects_each(cover, vertex).all()
    assert cover.shape[0] >= 1


@pytest.mark.parametrize("level", [3, 12, 22])
def test_s2_covers_match_direct_region_coverer(s2, s2g, level):
    for lat, lon, fn in [(*CONCAVE_RING, s2.query_cover), (*CONVEX_RING, s2.region_cover),
                         (*DATELINE_RING, s2.query_cover)]:
        pts = [s2g.S2LatLng.FromDegrees(float(a), float(b)).ToPoint() for a, b in zip(lat, lon)]
        loop = s2g.S2Loop(pts)
        assert loop.IsValid()
        loop.Normalize()
        polygon = s2g.S2Polygon(loop)
        coverer = s2g.S2RegionCoverer()
        coverer.set_max_level(level)
        coverer.set_max_cells(256)
        raw = np.array([[c.range_min().id(), c.range_max().id()] for c in coverer.GetCovering(polygon)],
                       dtype=np.uint64).reshape(-1, 2)
        np.testing.assert_array_equal(fn(lat, lon, level), spans.coalesce(raw))


def test_s2_cover_endpoints_are_leaf_cells_in_a_single_face_range(s2, s2g):
    cover = s2.query_cover(*CONVEX_RING, 8)
    for lo, hi in cover.tolist():
        assert s2g.S2CellId(lo).is_leaf() and s2g.S2CellId(hi).is_leaf()


def test_s2_region_cover_refuses_concave_but_query_cover_accepts(s2):
    with pytest.raises(ValueError, match="convex"):
        s2.region_cover(*CONCAVE_RING, 8)
    assert s2.query_cover(*CONCAVE_RING, 8).shape[0] > 0


@pytest.mark.parametrize("fn", ["region_cover", "query_cover"])
@pytest.mark.parametrize(
    "lat,lon",
    [
        ([0, 0, 1, 1, 0], [0, 1, 1, 0, 0]),  # closing vertex repeats the first
        ([0, 0, 0, 1, 1], [0, 1, 1, 1, 0]),  # adjacent repeated vertex
        ([0, 1, 1, 0], [0, 1, 0, 1]),  # bow-tie
        ([0, 1, 2], [0, 0, 0]),  # collinear
        ([0, 1], [0, 1]),  # fewer than three vertices
        ([0, 0, 1], [0, np.nan, 1]),
        ([0, 0, np.inf], [0, 1, 1]),
        ([0, 0, 91], [0, 1, 1]),
        ([0, 0, 1], [0, 1, 181]),
        ([0, 0, 1, 1], [0, 1, 1]),  # shape mismatch
        ([[0, 0], [1, 1]], [[0, 1], [1, 0]]),  # not 1-D
    ],
)
def test_s2_covers_refuse_invalid_rings(s2, fn, lat, lon):
    with pytest.raises(ValueError):
        getattr(s2, fn)(np.array(lat, dtype=float), np.array(lon, dtype=float), 8)


@pytest.mark.parametrize("fn", ["region_cover", "query_cover"])
def test_s2_covers_refuse_rings_not_smaller_than_a_hemisphere(s2, fn):
    lat = np.array([0.0, 0.0, 0.0, 0.0])
    lon = np.array([0.0, 90.0, 180.0, -90.0])
    with pytest.raises(ValueError):
        getattr(s2, fn)(lat, lon, 8)


@pytest.mark.parametrize("fn", ["region_cover", "query_cover"])
@pytest.mark.parametrize("level", ["beyond", -1, 2.0, True, None])
def test_covers_refuse_bad_levels(scheme, fn, level):
    level = scheme.max_level + 1 if level == "beyond" else level
    with pytest.raises(ValueError):
        getattr(scheme, fn)(*CONVEX_RING, level)
