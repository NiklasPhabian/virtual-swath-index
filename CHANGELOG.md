# Changelog

Newest first. Fixed defects record how they were found and why existing
tests missed them.

## Unreleased

### Increment 2

#### Added
- `schemes`: `Scheme` protocol (`name`, `region_cover`, `cell_radius`) and
  `StareScheme` over `ruststare`; `schemes.get`/`scheme_name` resolve a
  `Scheme | str`.
- `hull`: dilated spherical convex hull per chunk (`unit_vectors`,
  `convex_hull_2d`, `dilate`, `dilated_hull_ring`, `to_latlon`), with a
  hexagon fallback for near-degenerate (collinear/near-polar) chunks.
- `build`: samples a chunk's lat/lon border, projects to the unit sphere,
  takes the dilated hull, and calls `scheme.region_cover` — exposed as
  `ChunkCovers.build`.
- `ChunkCovers.concat`: joins parts (e.g. per-granule covers) along axis 0
  into one store, keeping one block per part; refuses parts that differ in
  scheme, chunk grid, geolocation, cover or arrays, or that are ragged
  anywhere but the last part.
- Block extents: `block_offsets`/`block_extent_offsets`/`block_extents`
  companion arrays give a second bounding-volume level between `extent` and
  chunks (one block per granule by default); `intersecting` skips a whole
  block before walking its chunks. Convention `version` bumped to `0.2`
  (`"0.1"` is refused — nothing is deployed).

#### Changed
- `intersecting(region, scheme)` now requires the caller's scheme and refuses
  a region tagged with a scheme other than `meta.scheme`. *Why:* a region
  built in S2 position space and checked against STARE covers (or vice
  versa) looked like an ordinary miss — silently wrong, not an error — and no
  test caught it because increment 1 had only one scheme to confuse it with.
- `ChunkCovers.write`/`ChunkCovers.open` accept a `zarr.Group` or anything
  `zarr.open_group` accepts (a store, including an icechunk session store),
  not only an already-open group.

#### Fixed (defects found while implementing this increment)
- **`convex_hull_2d`'s monotone chain popped on `cross <= eps`**, which drops
  a genuine extreme vertex when near-collinear points sort out of geometric
  order. *Found by:* the hypothesis property test, on the counterexample
  `[(0, 1), (0, -1), (1, 0), (-1.58e-24, 0)]`. *Why earlier tests missed it:*
  earlier example-based tests never generated a point whose
  near-zero cross product put it on the wrong side of the `eps` threshold.
  *Fix:* the chain pops on exact `cross <= 0`, then an eps collapse post-pass
  removes vertices with turn `cross <= eps` until the ring is stable.
- **The planned `dilate` test had its normal sign inverted** and asserted an
  exact plane shift that is geometrically false: dilating a 2° square by
  δ=0.1° bulges the new edge's great circle outward from the offset small
  circle by ≈5.6e-8 rad, not zero. *Found by:* running the correct `dilate`
  implementation against the planned test, which failed it. *Fix:* the test
  was rewritten as a containment-by-at-least-δ property (every original
  vertex lies at least δ inside every dilated edge plane, with a small
  tolerance for the bulge) instead of an exact-shift assertion.
- **The hexagon fallback's planned radius, `r_max + δ`, sizes clearance by
  circumradius**, but a sample toward an edge midpoint of the fallback
  hexagon only gets apothem clearance, which is smaller — the planned
  formula failed its own containment test. *Found by:* the semantic
  containment test. *Fix:* radius `(r_max + δ) / cos(π/6)`.
- **Dilation is load-bearing, not cosmetic**: with `δ = 0` the degenerate
  chunk (hexagon fallback) path raises instead of silently returning an
  undilated hull. *Found by:* mutation testing (forcing `δ = 0`
  and confirming the fallback test fails without the raise).

### Added (increment 1, carried forward)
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
