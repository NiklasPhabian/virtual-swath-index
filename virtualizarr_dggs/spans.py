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
