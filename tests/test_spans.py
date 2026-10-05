import numpy as np
import pytest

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
