"""Sorted inclusive [lo, hi] uint64 intervals on a DGGS curve — pure numpy.

Stored format: shape (n, 2), sorted by lo, pairwise disjoint and non-adjacent
(lo[i] > hi[i-1] + 1). Scheme-agnostic: positions come from Scheme.spans.
"""

from __future__ import annotations

import numpy as np

EMPTY = np.zeros((0, 2), dtype=np.uint64)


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
        return EMPTY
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
    a, b = validate(a), validate(b)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return False
    small, large = (a, b) if a.shape[0] <= b.shape[0] else (b, a)
    j = np.searchsorted(large[:, 0], small[:, 1], side="right") - 1
    hit = j >= 0
    return bool(np.any(large[j[hit], 1] >= small[hit, 0]))
