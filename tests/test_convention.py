import pytest

from virtualizarr_dggs.convention import CONVENTION_VERSION, ChunkCoverMeta, ConventionError


def _meta(**over):
    kw = dict(scheme="stare", chunk_grid_shape=(2030, 1354), chunk_shape=(203, 271),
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
    dict(chunk_grid_shape=(-1, 1354)),
    dict(geolocation={"lat": "lat"}),
    dict(geolocation={"lat": "lat", "lon": "lon", "alt": "alt"}),
    dict(scheme="h3"),
])
def test_construction_refuses_nonconforming_fields(over):
    with pytest.raises(ConventionError):
        _meta(**over)


@pytest.mark.parametrize("mutate", [
    lambda a: a.update(extra=1),
    lambda a: a["dggs"].update(extra=1),
    lambda a: a["chunk_grid"].update(extra=1),
    lambda a: a["cover"].update(extra=1),
    lambda a: a["geolocation"].update(alt="alt"),
    lambda a: a["chunk_grid"].update(shape=[2030.7, 1354]),
    lambda a: a["chunk_grid"].update(shape=[True, 1354]),
    lambda a: a["chunk_grid"].update(shape=5),
    lambda a: a["cover"].update(strategy=3),
    lambda a: a["cover"].update(level="10"),
    lambda a: a["cover"].update(dilation_level=13.5),
    lambda a: a["cover"].update(level=True),
    lambda a: a["cover"].pop("level"),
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
