"""DGGS chunk covers for virtual zarr stores."""

from . import spans
from .convention import ChunkCoverMeta, ConventionError

__all__ = ["ChunkCoverMeta", "ConventionError", "spans"]
