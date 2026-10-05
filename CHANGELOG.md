# Changelog

Newest first. Fixed defects record how they were found and why existing
tests missed them.

## Unreleased

### Added
- `spans`: `validate`, `coalesce`, `intersects`, `contains`, `contains_distinct`
  over `(n, 2) uint64` inclusive intervals; hypothesis-tested against `ruststare`.
- `convention.ChunkCoverMeta`: the `dggs_chunk_cover` attribute object, strict `from_attrs`.
- `covers.ChunkCovers`: CSR `offsets`/`ranges`/`extent`, `intersecting` mask,
  icechunk `write`/`open` with full validation on read.
