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

### Changed
- `ChunkCoverMeta.chunk_grid_shape` renamed to `array_shape` (it is the data
  array's shape, not the chunk grid's); the JSON key `chunk_grid.shape` is
  unchanged.
- `ChunkCoverMeta` validates every field in its constructor; `from_attrs` only
  checks JSON structure. `cover` and `dggs` now accept extra keys (`dggs` is
  the reused zarr-conventions/dggs object; `cover` is provenance), and
  `cover.level`/`dilation_level` are optional.
- The `zarr_conventions` entry is written on the root group (spec §4),
  appended to any existing list; it is advisory and not required by `open`.
- `spans.EMPTY` is read-only; `coalesce` of an empty input returns a fresh array.

### Fixed
- **Writer could produce stores the reader refuses.** Validation lived only in
  `from_attrs` and `open`, so `ChunkCoverMeta(...)`/`ChunkCovers(...)` built
  directly accepted bool/float dims, malformed `cover`/`arrays`, and broken CSR
  offsets/extent, and `write` did not check that the listed arrays exist with
  the cover's shape/chunks. Now `ChunkCoverMeta.__post_init__` and
  `ChunkCovers.__post_init__` enforce the invariants, and `write` refuses
  before writing anything. *Found by:* final whole-branch review of
  increment 1. *Missed because:* tests only round-tripped well-formed objects
  through `write`/`open`; refusal tests targeted the reader alone.
- **`open` accepted an array not listed in the cover's `arrays`** (and a group
  under the array name). Now refused. *Found by:* the same review. *Missed
  because:* no test pointed an unlisted array at a cover group with a matching
  grid.
- `spans` lacked layer-1 semantic properties: `coalesce`, `intersects` and
  `contains` were tested only against examples and the `ruststare` oracle.
  Brute-force membership properties added. *Found by:* the same review.
