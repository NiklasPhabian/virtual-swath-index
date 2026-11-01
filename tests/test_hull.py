import numpy as np
import pytest
from hypothesis import given, settings, example
from hypothesis import strategies as st

from virtualizarr_dggs import hull


def _turns(poly):
    """Cross products of consecutive edges, independent of the hull code."""
    a, b, c = poly, np.roll(poly, -1, axis=0), np.roll(poly, -2, axis=0)
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - b[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - b[:, 0])


def _inside_ccw(poly, pts, tol=1e-12):
    a, b = poly, np.roll(poly, -1, axis=0)
    cross = (b[None, :, 0] - a[None, :, 0]) * (pts[:, None, 1] - a[None, :, 1]) - \
            (b[None, :, 1] - a[None, :, 1]) * (pts[:, None, 0] - a[None, :, 0])
    return np.all(cross >= -tol, axis=1)


def test_unit_vectors_round_trip_to_latlon():
    lat = np.array([0.0, 45.0, -89.0, 10.0])
    lon = np.array([0.0, 179.5, -170.0, -0.5])
    la, lo = hull.to_latlon(hull.unit_vectors(lat, lon))
    assert np.allclose(la, lat) and np.allclose(lo, lon)


def test_to_latlon_longitude_in_signed_range():
    _, lo = hull.to_latlon(hull.unit_vectors(np.array([0.0, 0.0]), np.array([190.0, 359.0])))
    assert np.allclose(lo, [-170.0, -1.0])


def test_project_basis_is_right_handed_about_centroid():
    pts = hull.unit_vectors(np.array([10.0, 11.0, 10.5]), np.array([20.0, 20.0, 21.0]))
    c, e1, e2, xy = hull.project(pts)
    assert np.allclose(np.cross(e1, e2), c) and np.isclose(np.linalg.norm(c), 1.0)
    assert np.allclose(hull.unproject(c, e1, e2, xy), pts)


def test_project_refuses_points_a_hemisphere_apart():
    pts = hull.unit_vectors(np.array([0.0, 0.0, 0.0]), np.array([0.0, 120.0, 240.0]))
    with pytest.raises(hull.HullError):
        hull.project(pts)


def test_planar_ccw_matches_spherical_ccw_seen_from_outside():
    # Equator points at lon 0 then 90 with the interior toward the north pole: CCW from outside.
    pts = hull.unit_vectors(np.array([0.0, 0.0, 60.0]), np.array([0.0, 90.0, 45.0]))
    c, e1, e2, xy = hull.project(pts)
    assert _turns(xy).min() > 0
    assert np.dot(np.cross(pts[0], pts[1]), pts[2]) > 0


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(st.floats(-1, 1), st.floats(-1, 1)), min_size=1, max_size=40))
@example(points=[(0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.5786868064234328e-24, 0.0)])
def test_convex_hull_2d_is_ccw_convex_and_contains_every_input(points):
    xy = np.array(points)
    h = hull.convex_hull_2d(xy)
    scale = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1e-300)
    assert 1 <= h.shape[0] <= xy.shape[0]
    if h.shape[0] >= 3:
        assert _turns(h).min() > 0
        assert _inside_ccw(h, xy, tol=1e-9 * scale * scale).all()


def test_convex_hull_2d_collapses_collinear_and_duplicate_points():
    xy = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [1.0, 1.0], [1.0, 1.0 + 1e-15]])
    assert hull.convex_hull_2d(xy).shape[0] == 2
    assert hull.convex_hull_2d(np.array([[3.0, 3.0]] * 5)).shape[0] == 1


def test_convex_hull_2d_drops_interior_points_of_a_square():
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.2, 0.9]])
    h = hull.convex_hull_2d(xy)
    assert h.shape == (4, 2) and _turns(h).min() > 0


def test_convex_hull_2d_does_not_collapse_below_two_vertices():
    xy = np.array([[0.0, 0.0], [5.0, 1e-13], [10.0, 0.0]])
    h = hull.convex_hull_2d(xy)
    assert h.shape[0] == 2
    assert np.allclose(h, [[0.0, 0.0], [10.0, 0.0]])
