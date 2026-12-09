import numpy as np
import pytest
from hypothesis import given, settings, example
from hypothesis import strategies as st

from virtual_swath_index import hull


def _turns(poly):
    """Cross products of consecutive edges, independent of the hull code."""
    a, b, c = poly, np.roll(poly, -1, axis=0), np.roll(poly, -2, axis=0)
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - b[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - b[:, 0])


def _inside_ccw(poly, pts, tol=1e-12):
    """Every point is at most `tol` (a distance) outside every edge line."""
    a, b = poly, np.roll(poly, -1, axis=0)
    cross = (b[None, :, 0] - a[None, :, 0]) * (pts[:, None, 1] - a[None, :, 1]) - \
            (b[None, :, 1] - a[None, :, 1]) * (pts[:, None, 0] - a[None, :, 0])
    return np.all(cross >= -tol * np.linalg.norm(b - a, axis=1)[None, :], axis=1)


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
        assert _inside_ccw(h, xy, tol=1e-9 * scale).all()


def test_convex_hull_2d_collapses_collinear_and_duplicate_points():
    xy = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [1.0, 1.0], [1.0, 1.0 + 1e-15]])
    assert hull.convex_hull_2d(xy).shape[0] == 2
    assert hull.convex_hull_2d(np.array([[3.0, 3.0]] * 5)).shape[0] == 1


def test_convex_hull_2d_keeps_the_ends_of_a_jittered_sliver():
    """A float32-rounded straight line is a sliver ~1e-8 wide: its short end edges have tiny turn cross
    products, so an area-like collapse threshold ate the ends while the height of each was far above eps."""
    x = np.linspace(-0.2, 0.2, 1354)
    xy = np.stack((x, 0.1 * x), axis=1).astype(np.float32).astype(np.float64)
    h = hull.convex_hull_2d(xy)
    assert h[:, 0].min() == xy[:, 0].min() and h[:, 0].max() == xy[:, 0].max()
    # Successive collapses of the ~1e-9-wide jitter may each shave rel_eps * scale, so allow a few of them.
    assert h.shape[0] == 2 or _inside_ccw(h, xy, tol=1e-8 * 0.4).all()


def test_convex_hull_2d_drops_interior_points_of_a_square():
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.2, 0.9]])
    h = hull.convex_hull_2d(xy)
    assert h.shape == (4, 2) and _turns(h).min() > 0


def test_convex_hull_2d_does_not_collapse_below_two_vertices():
    xy = np.array([[0.0, 0.0], [5.0, 1e-13], [10.0, 0.0]])
    h = hull.convex_hull_2d(xy)
    assert h.shape[0] == 2
    assert np.allclose(h, [[0.0, 0.0], [10.0, 0.0]])


def _inward_normals(ring):
    return hull._normalise(np.cross(ring, np.roll(ring, -1, axis=0)))


def _square_ring(side_deg):
    h = side_deg / 2
    return hull.unit_vectors(np.array([-h, -h, h, h]), np.array([-h, h, h, -h]))


def test_disc_polygon_is_ccw_at_the_requested_angular_radius():
    v = hull.unit_vectors(np.array([40.0]), np.array([-100.0]))[0]
    poly = hull.disc_polygon(v, 0.05)
    assert poly.shape == (8, 3) and np.allclose(np.linalg.norm(poly, axis=1), 1.0)
    assert np.allclose(np.arccos(poly @ v), 0.05)
    assert np.all(np.cross(poly, np.roll(poly, -1, axis=0)) @ v > 0)


@pytest.mark.parametrize("radius", [0.0, -0.1, np.pi / 2])
def test_disc_polygon_rejects_radius_outside_open_quarter_turn(radius):
    with pytest.raises(hull.HullError, match="radius"):
        hull.disc_polygon(np.array([0.0, 0.0, 1.0]), radius)


@pytest.mark.parametrize("lat, lon", [
    (np.array([[10.0, 10.0, 10.1], [10.2, 10.2, 10.3]]), np.array([[20.0, 20.1, 20.2], [20.0, 20.1, 20.2]])),
    (np.array([[10.0, 10.0]]), np.array([[20.0, 20.0]])),            # one distinct point
    (np.array([[10.0, 10.5, 11.0]]), np.array([[20.0, 20.0, 20.0]])),  # collinear
    (np.array([[89.5, 89.5, 89.5]]), np.array([[0.0, 120.0, -120.0]])),  # around the pole
    (np.array([[0.0, 0.0, 0.5]]), np.array([[179.9, -179.9, 180.0]])),   # across the antimeridian
])
def test_dilated_hull_ring_contains_every_sample_at_least_delta_inside(lat, lon):
    delta = np.radians(0.2)
    pts = hull.unit_vectors(lat.ravel(), lon.ravel())
    ring = hull.dilated_hull_ring(pts, delta)
    assert ring.shape[0] >= 3
    n = _inward_normals(ring)
    assert np.all(pts @ n.T >= np.sin(delta) - 1e-9), "a sample is less than delta inside the ring"
    # Convex and CCW: every vertex is on the inside of every edge.
    assert np.all(ring @ n.T >= -1e-12)
    steps = np.arccos(np.clip(np.einsum("ij,ij->i", ring, np.roll(ring, -1, axis=0)), -1, 1))
    assert steps.min() >= 1e-9


SCAN_DELTA = 2 * (np.pi / 2) / 2**13


def _f32(a):
    return np.float32(a).astype(np.float64)


def _assert_dilated_ring(pts, delta):
    ring = hull.dilated_hull_ring(pts, delta)
    n = _inward_normals(ring)
    assert ring.shape[0] >= 3
    assert np.all(ring @ n.T >= -1e-12), "ring is not convex CCW"
    depth = np.arcsin(np.clip(pts @ n.T, -1.0, 1.0))
    assert depth.min() >= delta - 1e-9, f"a sample is only {depth.min()!r} inside (delta {delta!r})"
    def extent(x):
        return np.arccos(np.clip(x @ x.T, -1.0, 1.0)).max()
    assert extent(ring) <= extent(pts) + 4 * delta, "dilated ring spikes beyond the samples"


def _great_circle(lat0, lon0, azimuth_deg, length_deg, n):
    p = hull.unit_vectors(np.array([lat0]), np.array([lon0]))[0]
    east = hull._normalise(np.cross([0.0, 0.0, 1.0], p))
    north = np.cross(p, east)
    az = np.radians(azimuth_deg)
    t = np.radians(np.linspace(-length_deg / 2, length_deg / 2, n))[:, None]
    return np.cos(t) * p + np.sin(t) * (np.sin(az) * east + np.cos(az) * north)


@pytest.mark.parametrize("lat0, lon0, azimuth", [(30.0, -120.0, 80.0), (-62.0, 179.0, 100.0), (5.0, 10.0, 90.0)])
def test_dilated_hull_ring_handles_a_float32_scan_line(lat0, lon0, azimuth):
    """A MODIS-like cross-track scan line (1354 px, ~21 deg) with float32 geolocation: hull vertices are
    almost collinear and jittered, which drove the edge-offset dilation into 'dilation too large'."""
    la, lo = hull.to_latlon(_great_circle(lat0, lon0, azimuth, 21.0, 1354))
    _assert_dilated_ring(hull.unit_vectors(_f32(la), _f32(lo)), SCAN_DELTA)


@pytest.mark.parametrize("lat", [0.5, 2.0, 5.0])
def test_dilated_hull_ring_handles_a_row_along_a_parallel(lat):
    lon = np.linspace(-10.0, 10.0, 1354)
    _assert_dilated_ring(hull.unit_vectors(_f32(np.full_like(lon, lat)), _f32(lon)), SCAN_DELTA)


@pytest.mark.parametrize("lat, lon", [([12.0], [34.0]), ([12.0, 12.001], [34.0, 34.002])])
def test_dilated_hull_ring_handles_one_or_two_points(lat, lon):
    _assert_dilated_ring(hull.unit_vectors(np.array(lat), np.array(lon)), SCAN_DELTA)
