import numpy as np
import pytest

from virtual_swath_index.convention import CONVENTION_VERSION, ChunkCoverMeta, ConventionError


def _meta(**over):
    kw = dict(scheme="stare", array_shape=(2030, 1354), chunk_shape=(203, 271),
              geolocation={"lat": "lat", "lon": "lon"},
              cover={"strategy": "hull", "level": 10, "dilation_level": 13},
              arrays=("sea_surface_temperature",))
    kw.update(over)
    return ChunkCoverMeta(**kw)


def test_round_trips_through_attrs_and_matches_spec_shape():
    m = _meta()
    a = m.to_attrs()
    assert a["version"] == CONVENTION_VERSION
    assert a["dggs"] == {"name": "stare", "refinement_level": None, "position_encoding": "sid_span_v1"}
    assert a["chunk_grid"] == {"shape": [2030, 1354], "chunk_shape": [203, 271]}
    assert ChunkCoverMeta.from_attrs(a) == m


def test_n_chunks_is_ceil_division_per_axis():
    assert _meta().chunks_per_axis() == (10, 5)   # ceil(2030/203), ceil(1354/271)
    assert _meta().n_chunks() == 50


@pytest.mark.parametrize("mutate", [
    lambda a: a.update(version="9.9"),
    lambda a: a["dggs"].update(name="h3"),
    lambda a: a["dggs"].update(position_encoding="leaf_range_v1"),
    lambda a: a["dggs"].update(refinement_level=10),
    lambda a: a["chunk_grid"].update(chunk_shape=[203]),
    lambda a: a.pop("geolocation"),
])
def test_from_attrs_refuses_bad_metadata(mutate):
    a = _meta().to_attrs()
    mutate(a)
    with pytest.raises(ConventionError):
        ChunkCoverMeta.from_attrs(a)


@pytest.mark.parametrize("over", [
    dict(chunk_shape=(203,)),
    dict(chunk_shape=(0, 271)),
    dict(array_shape=(-1, 1354)),
    dict(geolocation={"lat": "lat"}),
    dict(geolocation={"lat": "lat", "lon": "lon", "alt": "alt"}),
    dict(scheme="h3"),
    dict(array_shape=(True, 1354)),
    dict(array_shape=(2030.0, 1354)),
    dict(array_shape=[np.float64(2030), 1354]),
    dict(chunk_shape=5),
    dict(geolocation={"lat": 1, "lon": "lon"}),
    dict(geolocation=[("lat", "lat"), ("lon", "lon")]),
    dict(cover={"level": 10}),
    dict(cover={"strategy": 3}),
    dict(cover={"strategy": "hull", "level": True}),
    dict(cover={"strategy": "hull", "dilation_level": 13.0}),
    dict(cover="hull"),
    dict(arrays=()),
    dict(arrays="sst"),
    dict(arrays=("sst", 1)),
])
def test_construction_refuses_nonconforming_fields(over):
    with pytest.raises(ConventionError):
        _meta(**over)


@pytest.mark.parametrize("mutate", [
    lambda a: a.update(extra=1),
    lambda a: a["chunk_grid"].update(extra=1),
    lambda a: a["geolocation"].update(alt="alt"),
    lambda a: a["chunk_grid"].update(shape=[2030.7, 1354]),
    lambda a: a["chunk_grid"].update(shape=[True, 1354]),
    lambda a: a["chunk_grid"].update(shape=5),
    lambda a: a["cover"].update(strategy=3),
    lambda a: a["cover"].update(level="10"),
    lambda a: a["cover"].update(dilation_level=13.5),
    lambda a: a["cover"].update(level=True),
    lambda a: a.update(arrays=[]),
    lambda a: a.update(arrays="sst"),
    lambda a: a.update(arrays=[1]),
    lambda a: a["geolocation"].update(lat=1),
    lambda a: a.update(dggs="stare"),
])
def test_from_attrs_refuses_strictly_malformed_object(mutate):
    a = _meta().to_attrs()
    mutate(a)
    with pytest.raises(ConventionError):
        ChunkCoverMeta.from_attrs(a)


def test_from_attrs_refuses_non_dict():
    with pytest.raises(ConventionError):
        ChunkCoverMeta.from_attrs("nope")


def test_construction_normalises_numpy_integer_dims_to_int():
    m = _meta(array_shape=(np.int64(2030), np.int32(1354)), chunk_shape=[203, 271])
    assert m.array_shape == (2030, 1354) and m.chunk_shape == (203, 271)
    assert all(type(d) is int for d in (*m.array_shape, *m.chunk_shape))
    assert ChunkCoverMeta.from_attrs(m.to_attrs()) == m


@pytest.mark.parametrize("mutate", [
    lambda a: a["cover"].update(extra=1),
    lambda a: a["dggs"].update(extra=1),
    lambda a: a["cover"].update(strategy="cells") or a["cover"].pop("dilation_level"),
])
def test_from_attrs_accepts_open_cover_and_dggs_keys(mutate):
    a = _meta().to_attrs()
    mutate(a)
    m = ChunkCoverMeta.from_attrs(a)
    assert m.cover == a["cover"]


def test_from_attrs_refuses_version_0_1():
    attrs = ChunkCoverMeta(
        scheme="stare", array_shape=(4, 6), chunk_shape=(2, 3), geolocation={"lat": "lat", "lon": "lon"},
        cover={"strategy": "hull"}, arrays=("x",)).to_attrs()
    assert CONVENTION_VERSION == "0.2"
    with pytest.raises(ConventionError):
        ChunkCoverMeta.from_attrs({**attrs, "version": "0.1"})


def _meta_small(array_shape, chunk_shape):
    from virtual_swath_index.convention import ChunkCoverMeta
    return ChunkCoverMeta(scheme="stare", array_shape=array_shape, chunk_shape=chunk_shape,
                          geolocation={"lat": "lat", "lon": "lon"},
                          cover={"strategy": "hull", "level": 8, "dilation_level": 11}, arrays=("x",))


def test_chunk_slice_enumerates_c_order_and_clips_ragged_edges():
    m = _meta_small((5, 7), (2, 3))
    assert m.chunks_per_axis() == (3, 3)
    assert m.chunk_slice(0) == (slice(0, 2), slice(0, 3))
    assert m.chunk_slice(1) == (slice(0, 2), slice(3, 6))
    assert m.chunk_slice(2) == (slice(0, 2), slice(6, 7))
    assert m.chunk_slice(3) == (slice(2, 4), slice(0, 3))
    assert m.chunk_slice(8) == (slice(4, 5), slice(6, 7))


def test_chunk_cover_meta_is_intentionally_unhashable():
    m = _meta_small((4, 6), (2, 3))
    assert ChunkCoverMeta.__hash__ is None
    with pytest.raises(TypeError):
        hash(m)


def test_require_ruststare_environment_flag(monkeypatch):
    import importlib
    import tests.conftest as conftest

    monkeypatch.setenv("VDGGS_REQUIRE_RUSTSTARE", "1")
    monkeypatch.setattr(importlib, "import_module", lambda name: (_ for _ in ()).throw(ModuleNotFoundError(name)))
    with pytest.raises(pytest.fail.Exception, match="VDGGS_REQUIRE_RUSTSTARE"):
        conftest._import_ruststare("ruststare")


def test_chunk_slice_rejects_out_of_range_index():
    m = _meta_small((5, 7), (2, 3))
    with pytest.raises(IndexError):
        m.chunk_slice(9)
    with pytest.raises(IndexError):
        m.chunk_slice(-1)


def test_chunk_slice_indexes_the_trailing_two_axes_of_a_singleton_leading_meta():
    m = _meta_small((1, 5, 7), (1, 2, 3))
    assert m.chunks_per_axis() == (1, 3, 3)
    assert m.chunk_slice(0) == (slice(0, 2), slice(0, 3))
    assert m.chunk_slice(5) == (slice(2, 4), slice(6, 7))
    assert m.chunk_slice(8) == (slice(4, 5), slice(6, 7))
    assert m.full_chunk_slice(5) == (slice(0, 1), slice(2, 4), slice(6, 7))


@pytest.mark.parametrize(("shape", "chunks"), [((7,), (3,)), ((2, 5, 7), (1, 2, 3)), ((1, 5, 7), (2, 2, 3))])
def test_chunk_slice_refuses_metas_without_singleton_leading_axes(shape, chunks):
    with pytest.raises(ConventionError):
        _meta_small(shape, chunks).chunk_slice(0)
