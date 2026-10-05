import numpy as np
import pytest
from hypothesis import given, settings

from tests.conftest import raw_spans, sids
from virtualizarr_dggs import spans


def test_validate_accepts_canonical_and_returns_uint64_n2():
    ok = np.array([[1, 5], [7, 9]], dtype=np.uint64)
    out = spans.validate(ok)
    assert out.dtype == np.uint64 and out.shape == (2, 2) and out.flags.c_contiguous


@pytest.mark.parametrize("bad", [
    np.array([[5, 1]], dtype=np.uint64),              # inverted
    np.array([[1, 5], [6, 9]], dtype=np.uint64),      # adjacent, not coalesced
    np.array([[1, 5], [3, 9]], dtype=np.uint64),      # overlapping
    np.array([[1, 5], [0, 9]], dtype=np.uint64),      # unsorted
    np.array([1, 5], dtype=np.uint64),                # wrong shape
    np.array([[1, 5]], dtype=np.int64),               # wrong dtype
])
def test_validate_rejects_non_canonical(bad):
    with pytest.raises(spans.SpansError):
        spans.validate(bad)


def test_validate_accepts_empty():
    assert spans.validate(spans.EMPTY).shape == (0, 2)


def test_coalesce_merges_overlap_and_adjacency():
    raw = np.array([[50, 60], [10, 20], [21, 30], [25, 40]], dtype=np.uint64)
    assert np.array_equal(spans.coalesce(raw), np.array([[10, 40], [50, 60]], dtype=np.uint64))


def test_coalesce_output_is_canonical_and_covers_same_positions():
    raw = np.array([[0, 3], [2, 2], [5, 5], [6, 6], [9, 10]], dtype=np.uint64)
    out = spans.coalesce(raw)
    spans.validate(out)
    assert np.array_equal(out, np.array([[0, 3], [5, 6], [9, 10]], dtype=np.uint64))


@settings(max_examples=300)
@given(raw_spans)
def test_coalesce_matches_ruststare_oracle(oracle, raw):
    assert np.array_equal(spans.coalesce(raw), oracle.coalesce(raw))


def test_intersects_examples():
    a = np.array([[10, 20], [40, 50]], dtype=np.uint64)
    assert spans.intersects(a, np.array([[20, 25]], dtype=np.uint64))
    assert spans.intersects(a, np.array([[0, 10]], dtype=np.uint64))
    assert not spans.intersects(a, np.array([[21, 39]], dtype=np.uint64))
    assert not spans.intersects(a, spans.EMPTY)
    assert not spans.intersects(spans.EMPTY, spans.EMPTY)


@settings(max_examples=300)
@given(raw_spans, raw_spans)
def test_intersects_matches_ruststare_oracle(oracle, ra, rb):
    a, b = spans.coalesce(ra), spans.coalesce(rb)
    assert spans.intersects(a, b) == oracle.intersects(a, b)


def test_contains_requires_whole_query_span_inside_one_interval():
    cover = np.array([[10, 20], [30, 40]], dtype=np.uint64)
    q = np.array([[10, 20], [12, 18], [18, 32], [41, 41], [30, 40]], dtype=np.uint64)
    assert spans.contains(cover, q).tolist() == [True, True, False, False, True]


@settings(max_examples=300)
@given(sids, sids)
def test_contains_matches_ruststare_contains_sids(oracle, cover_sids, probe):
    cover = oracle.cover_from_sids(cover_sids)
    got = spans.contains(cover, oracle.sid_span(probe))
    assert got.tolist() == oracle.contains_sids(cover, probe).tolist()


@settings(max_examples=200)
@given(sids, sids)
def test_contains_distinct_equals_contains(oracle, cover_sids, probe):
    cover = oracle.cover_from_sids(cover_sids)
    q = oracle.sid_span(np.concatenate([probe, probe]))  # duplicates on purpose
    assert np.array_equal(spans.contains_distinct(cover, q), spans.contains(cover, q))
