import math

import numpy as np
import pytest

from virtualizarr_dggs import schemes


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
    from virtualizarr_dggs import spans

    lat = np.array([0.0, 0.0, 1.0, 1.0])
    lon = np.array([0.0, 1.0, 1.0, 0.0])
    got = stare.region_cover(lat, lon, 8)
    spans.validate(got)
    assert np.array_equal(got, oracle.convex_cover(lat, lon, 8))


@pytest.mark.parametrize("level", [-1, 28, 3.0, True])
def test_stare_refuses_bad_level(stare, level):
    with pytest.raises(ValueError):
        stare.cells(np.array([0.0]), np.array([0.0]), level)


def test_stare_cell_radius_halves_per_level_and_bounds_a_level_0_trixel(stare):
    assert stare.cell_radius(0) == pytest.approx(math.pi / 2)
    assert stare.cell_radius(5) == pytest.approx(stare.cell_radius(4) / 2)
    # Level-0 circumradius is arccos(1/sqrt(3)); the bound must exceed it.
    assert stare.cell_radius(0) > math.acos(1 / math.sqrt(3))
