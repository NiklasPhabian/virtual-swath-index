import math

import numpy as np
import pytest

from virtual_swath_index import schemes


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


@pytest.mark.parametrize("level", [-1, 28, 3.0, True])
def test_stare_refuses_bad_level(stare, level):
    with pytest.raises(ValueError):
        stare.cells(np.array([0.0]), np.array([0.0]), level)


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
