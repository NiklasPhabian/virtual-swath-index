"""Sorted inclusive [lo, hi] uint64 intervals on a DGGS curve — pure numpy.

Stored format: shape (n, 2), sorted by lo, pairwise disjoint and non-adjacent
(lo[i] > hi[i-1] + 1). Scheme-agnostic: positions come from Scheme.spans.
"""

from __future__ import annotations

import numpy as np

EMPTY = np.zeros((0, 2), dtype=np.uint64)
EMPTY.flags.writeable = False


class SpansError(ValueError):
    """The array is not a canonical span set."""


def validate(spans: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(spans)
    if a.dtype != np.uint64:
        raise SpansError(f"spans must be uint64, got {a.dtype}")
    if a.ndim != 2 or a.shape[1] != 2:
        raise SpansError(f"spans must have shape (n, 2), got {a.shape}")
    if a.shape[0] == 0:
        return a
    lo, hi = a[:, 0], a[:, 1]
    if np.any(lo > hi):
        raise SpansError("inverted span (lo > hi)")
    # Sorted, disjoint and non-adjacent: next lo must exceed previous hi by >= 2.
    # Check ordering first so the unsigned subtraction cannot wrap.
    if np.any(lo[1:] <= hi[:-1]) or np.any(lo[1:] - hi[:-1] <= np.uint64(1)):
        raise SpansError("spans must be sorted, disjoint and non-adjacent")
    return a


def coalesce(raw: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(raw)
    if a.dtype != np.uint64 or a.ndim != 2 or a.shape[1] != 2:
        raise SpansError(f"expected uint64 (n, 2), got {a.dtype} {a.shape}")
    if a.shape[0] == 0:
        return EMPTY.copy()
    if np.any(a[:, 0] > a[:, 1]):
        raise SpansError("inverted span (lo > hi)")
    a = a[np.argsort(a[:, 0], kind="stable")]
    lo, hi = a[:, 0], a[:, 1]
    run_hi = np.maximum.accumulate(hi)
    prev_hi = run_hi[:-1]
    # A new run starts where this lo lies beyond the running hi + 1 (checked without wrap).
    starts = np.concatenate(([True], (lo[1:] > prev_hi) & (lo[1:] - prev_hi > np.uint64(1))))
    start_idx = np.flatnonzero(starts)
    end_idx = np.concatenate((start_idx[1:], [len(lo)])) - 1
    return np.ascontiguousarray(np.stack((lo[start_idx], run_hi[end_idx]), axis=1), dtype=np.uint64)


def intersects(a: np.ndarray, b: np.ndarray) -> bool:
    return intersects_canonical(validate(a), validate(b))


def intersects_canonical(a: np.ndarray, b: np.ndarray) -> bool:
    """`intersects` without validation; both operands must already be canonical."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return False
    small, large = (a, b) if a.shape[0] <= b.shape[0] else (b, a)
    j = np.searchsorted(large[:, 0], small[:, 1], side="right") - 1
    hit = j >= 0
    return bool(np.any(large[j[hit], 1] >= small[hit, 0]))


def _check_query(query: np.ndarray) -> np.ndarray:
    q = np.ascontiguousarray(query)
    if q.dtype != np.uint64 or q.ndim != 2 or q.shape[1] != 2:
        raise SpansError(f"query must be uint64 (k, 2), got {q.dtype} {q.shape}")
    if np.any(q[:, 0] > q[:, 1]):
        raise SpansError("inverted query span")
    return q


def contains(cover: np.ndarray, query: np.ndarray) -> np.ndarray:
    cover, q = validate(cover), _check_query(query)
    out = np.zeros(q.shape[0], dtype=bool)
    if cover.shape[0] == 0 or q.shape[0] == 0:
        return out
    i = np.searchsorted(cover[:, 0], q[:, 0], side="right") - 1
    ok = i >= 0
    out[ok] = cover[i[ok], 1] >= q[ok, 1]
    return out


def contains_distinct(cover: np.ndarray, query: np.ndarray) -> np.ndarray:
    """`contains`, evaluated once per distinct query row (STAREPandas speedy_subset)."""
    cover, q = validate(cover), _check_query(query)
    out = np.zeros(q.shape[0], dtype=bool)
    if cover.shape[0] == 0 or q.shape[0] == 0:
        return out
    in_extent = (q[:, 0] >= cover[0, 0]) & (q[:, 1] <= cover[-1, 1])
    if not np.any(in_extent):
        return out
    distinct, inverse = np.unique(q[in_extent], axis=0, return_inverse=True)
    out[in_extent] = contains(cover, distinct)[inverse.ravel()]
    return out


def intersects_each(cover: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Per query row, whether it meets any interval of `cover` (the row-wise form of `intersects`)."""
    cover, q = validate(cover), _check_query(query)
    out = np.zeros(q.shape[0], dtype=bool)
    if cover.shape[0] == 0 or q.shape[0] == 0:
        return out
    j = np.searchsorted(cover[:, 0], q[:, 1], side="right") - 1
    ok = j >= 0
    out[ok] = cover[j[ok], 1] >= q[ok, 0]
    return out


def intersects_each_distinct(cover: np.ndarray, query: np.ndarray) -> np.ndarray:
    """`intersects_each`, evaluated once per distinct query row (STAREPandas speedy_subset)."""
    cover, q = validate(cover), _check_query(query)
    out = np.zeros(q.shape[0], dtype=bool)
    if cover.shape[0] == 0 or q.shape[0] == 0:
        return out
    in_extent = (q[:, 1] >= cover[0, 0]) & (q[:, 0] <= cover[-1, 1])
    if not np.any(in_extent):
        return out
    distinct, inverse = np.unique(q[in_extent], axis=0, return_inverse=True)
    out[in_extent] = intersects_each(cover, distinct)[inverse.ravel()]
    return out
