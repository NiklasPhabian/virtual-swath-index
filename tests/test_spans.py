import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.conftest import any_spans, dense_spans, sids
from virtual_swath_index import spans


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
@given(any_spans)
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
@given(any_spans, any_spans)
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


TOP = 2**64 - 1


def _u(rows):
    return np.array(rows, dtype=np.uint64).reshape(-1, 2)


def test_coalesce_sorts_extremes_without_wrapping():
    raw = _u([[TOP - 1, TOP], [0, 1]])
    assert np.array_equal(spans.coalesce(raw), _u([[0, 1], [TOP - 1, TOP]]))


def test_coalesce_merges_adjacency_at_top_of_range():
    assert np.array_equal(spans.coalesce(_u([[TOP, TOP], [0, TOP - 1]])), _u([[0, TOP]]))


def test_ruststare_coalesce_agrees_at_top_of_range(oracle):
    assert np.array_equal(oracle.coalesce(_u([[TOP - 1, TOP], [0, 1]])), _u([[0, 1], [TOP - 1, TOP]]))
    assert np.array_equal(oracle.coalesce(_u([[TOP, TOP], [0, TOP - 1]])), _u([[0, TOP]]))


def test_validate_accepts_touching_extremes_with_gap():
    spans.validate(_u([[0, 0], [TOP, TOP]]))


def test_validate_rejects_adjacency_at_top_of_range():
    with pytest.raises(spans.SpansError):
        spans.validate(_u([[0, TOP - 1], [TOP, TOP]]))


def test_intersects_at_top_of_range():
    a, b = _u([[TOP, TOP]]), _u([[0, TOP]])
    assert spans.intersects(a, b) and spans.intersects(b, a)
    assert not spans.intersects(a, _u([[0, 0]]))


def test_ruststare_intersects_agrees_at_top_of_range(oracle):
    assert oracle.intersects(_u([[TOP, TOP]]), _u([[0, TOP]]))
    assert not oracle.intersects(_u([[TOP, TOP]]), _u([[0, 0]]))


def test_contains_at_top_of_range():
    cover = _u([[TOP - 1, TOP]])
    assert spans.contains(cover, _u([[TOP, TOP]])).tolist() == [True]
    assert spans.contains(cover, _u([[TOP - 2, TOP]])).tolist() == [False]


def test_contains_distinct_handles_rows_partly_outside_the_extent():
    cover = _u([[10, 20], [30, 40]])
    q = _u([[5, 12], [12, 15], [38, 45], [30, 40], [12, 15], [0, 3], [41, 50], [21, 29]])
    expected = [False, True, False, True, True, False, False, False]
    assert spans.contains(cover, q).tolist() == expected
    assert spans.contains_distinct(cover, q).tolist() == expected


def test_coalesce_of_empty_is_a_fresh_writeable_array():
    out = spans.coalesce(np.zeros((0, 2), dtype=np.uint64))
    assert out.shape == (0, 2) and out.flags.writeable
    assert not spans.EMPTY.flags.writeable


# Layer 1: brute-force membership over a small position space (dense_spans stays below 512).
N_POS = 512


def _member(s):
    m = np.zeros(N_POS, dtype=bool)
    for lo, hi in s.tolist():
        m[lo:hi + 1] = True
    return m


@settings(max_examples=300)
@given(dense_spans)
def test_coalesce_covers_exactly_the_input_positions_and_is_canonical(raw):
    out = spans.coalesce(raw)
    spans.validate(out)
    assert np.array_equal(_member(out), _member(raw))


@settings(max_examples=300)
@given(dense_spans, dense_spans)
def test_intersects_iff_some_position_is_in_both(ra, rb):
    a, b = spans.coalesce(ra), spans.coalesce(rb)
    assert spans.intersects(a, b) == bool(np.any(_member(a) & _member(b)))


@settings(max_examples=300)
@given(dense_spans, dense_spans)
def test_contains_iff_query_positions_are_members_of_one_interval(raw_cover, query):
    cover = spans.coalesce(raw_cover)
    member = _member(cover)
    interval = np.full(N_POS, -1)
    for i, (lo, hi) in enumerate(cover.tolist()):
        interval[lo:hi + 1] = i
    expected = [
        bool(member[lo:hi + 1].all()) and interval[lo] == interval[hi] for lo, hi in query.tolist()
    ]
    assert spans.contains(cover, query).tolist() == expected


def _u(pairs):
    return np.array(pairs, dtype=np.uint64).reshape(-1, 2)


def _loop_intersects(cover, query):
    return np.array([any(lo <= hi_r and hi >= lo_r for lo_r, hi_r in cover) for lo, hi in query], dtype=bool)


def test_intersects_each_touching_endpoints_and_containing_span():
    cover = _u([(10, 20), (30, 40)])
    query = _u([(0, 9), (0, 10), (20, 25), (21, 29), (5, 50), (35, 36), (41, 60)])
    assert spans.intersects_each(cover, query).tolist() == [False, True, True, False, True, True, False]
    assert spans.intersects_each_distinct(cover, query).tolist() == [False, True, True, False, True, True, False]


def test_intersects_each_empty_operands():
    assert spans.intersects_each(spans.EMPTY, _u([(1, 2)])).tolist() == [False]
    assert spans.intersects_each(_u([(1, 2)]), spans.EMPTY).shape == (0,)
    assert spans.intersects_each_distinct(spans.EMPTY, _u([(1, 2)])).tolist() == [False]


def test_intersects_each_distinct_evaluates_duplicate_rows_consistently():
    cover = _u([(10, 20), (30, 40)])
    query = _u([(12, 12), (12, 12), (0, 1)])
    assert spans.intersects_each_distinct(cover, query).tolist() == [True, True, False]


@given(any_spans, st.lists(st.tuples(st.integers(0, 200), st.integers(0, 40)), min_size=1, max_size=30))
def test_intersects_each_matches_loop_oracle(raw_cover, raw_query):
    cover = spans.coalesce(raw_cover)
    query = _u([(lo, lo + w) for lo, w in raw_query])
    expected = _loop_intersects(cover, query)
    np.testing.assert_array_equal(spans.intersects_each(cover, query), expected)
    np.testing.assert_array_equal(spans.intersects_each_distinct(cover, query), expected)
