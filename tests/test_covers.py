import numpy as np
import pytest

from virtualizarr_dggs import spans
from virtualizarr_dggs.convention import ChunkCoverMeta, ConventionError
from virtualizarr_dggs.covers import ChunkCovers


def _meta():
    return ChunkCoverMeta(scheme="stare", chunk_grid_shape=(4, 6), chunk_shape=(2, 3),
                          geolocation={"lat": "lat", "lon": "lon"},
                          cover={"strategy": "hull", "level": 10, "dilation_level": 13},
                          arrays=("x",))


def _per_chunk():
    # 2x2 chunk grid, C order: k=0 (0,0), k=1 (0,1), k=2 (1,0), k=3 (1,1)
    return [
        np.array([[0, 10], [11, 20]], dtype=np.uint64),      # adjacent -> coalesces to [0,20]
        np.array([[100, 200]], dtype=np.uint64),
        spans.EMPTY,
        np.array([[150, 300], [400, 450]], dtype=np.uint64),
    ]


def test_from_chunk_spans_builds_csr_and_extent():
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    assert cc.offsets.dtype == np.int64 and cc.offsets.tolist() == [0, 1, 2, 2, 4]
    assert np.array_equal(cc.chunk(0), np.array([[0, 20]], dtype=np.uint64))
    assert cc.chunk(2).shape == (0, 2)
    assert np.array_equal(cc.extent, np.array([[0, 20], [100, 300], [400, 450]], dtype=np.uint64))


def test_from_chunk_spans_refuses_wrong_count():
    with pytest.raises(ConventionError):
        ChunkCovers.from_chunk_spans(_meta(), _per_chunk()[:3])


def test_intersecting_returns_mask_shaped_like_chunk_grid():
    cc = ChunkCovers.from_chunk_spans(_meta(), _per_chunk())
    mask = cc.intersecting(np.array([[180, 190]], dtype=np.uint64))
    assert mask.shape == (2, 2) and mask.dtype == bool
    assert mask.tolist() == [[False, True], [False, True]]
    assert not cc.intersecting(np.array([[500, 600]], dtype=np.uint64)).any()
