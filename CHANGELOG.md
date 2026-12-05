# Changelog

Newest first. Fixed defects record how they were found and why existing
tests missed them.

## Unreleased

### Collection query

#### Added
- Collection-wide region/time queries now use the native granule index and
  per-chunk observation-time bounds to reject granules and source chunks before
  reading data. Selected chunks are locally filtered by STARE-cell spatial,
  observation-time, fill, and SST predicates and returned as a flat table with
  granule, source-pixel, coordinate, and observation-time provenance. STARE-cell
  spatial membership is explicitly an approximation, not exact polygon
  membership. SST is raw by default, with explicit decode and valid-range
  options. The demo CLI dispatches collection stores through the existing
  `query` subcommand.

#### Fixed
- Collection queries read the full latitude, longitude, and observation-time
  arrays before filtering, and the collection false-negative field was
  computed only after granule/chunk pruning with the same STARE predicate.
  Selected-chunk reads now replace full-array reads, runtime layout mismatches
  fail explicitly, and collection false negatives are labeled as not
  independently verified instead of being presented as measured zero. Found
  while re-evaluating the collection query; the existing collection test
  asserted literal returned observations but did not instrument array selections
  or run an independent full-data geographic/time oracle.

#### Real collection verification
- The fixed three-GHRSST granule collection built into one Icechunk snapshot
  in 101.29 seconds with 356,388 KB peak RSS. A real region/time query for
  `2024-06-15T00:00:00Z` through `2024-06-15T00:10:30Z` considered 1 granule,
  selected 1 granule and 2 of 4 source chunks, returned 187 observations, and
  took 24.06 seconds. An independent full-data exact-polygon oracle expected
  160 observations and found zero false negatives; 27 STARE approximation
  extras are over-fetch, not missing observations. The query issued chunk-only
  reads across SST, `sst_dtime`, latitude and longitude, and fetched 9,162,715
  bytes of virtual source chunks by manifest length. The local Icechunk
  snapshot was 393,216 bytes. CMR discovery found 331 distinct granules for
  one day and 1,331 for four days; these inventories were not built, and
  broader source-layout and network scaling remain unverified.

### Real MODIS verification

#### Fixed
- Build and query treated finite geolocation fill values as coordinates;
  the real MODIS granule's `-999` fills caused hemisphere-sized hull errors.
  Declared `_FillValue` values, including the encoded DMR++ representation,
  are now masked when reading geolocation for covers, queries, and default
  regions. Found by the first credentialed end-to-end run; synthetic fixtures
  used NaNs instead of finite geolocation fills and missed it.

#### Verified
- Earthdata-authenticated virtual reads work outside AWS. For the sample
  granule, SST and geolocation are co-chunked. Default and smaller-region
  queries had zero false negatives; they selected four and one chunks
  respectively, with 16.17 and 370.04 decoded-byte over-fetch. The brute-force
  validation's full geolocation reads are excluded from selected-chunk bytes.

### Demo steps 2–3

#### Added
- `ChunkCoverMeta.chunk_slice`; `spans.intersects_each[_distinct]`.
- `virtualizarr_dggs.query`: `chunk_keys`, `fetched_bytes` (icechunk `getsize`,
  no data read), `read_chunks` (chunk-aligned), `pixels_in_region`
  (speedy-subset post-filter).
- `demo.store` (`create_repo`, `open_repo` with open-time-only URS token,
  `add_covers`, `build_store`), `demo.query` (`run_query`, over-fetch and
  brute-force false-negative check), CLI subcommands `inputs|build|query`.

#### Changed
- `build.build` enumerates chunks through `chunk_slice` (behaviour unchanged;
  `test_build` is the guard).

#### Fixed
- Over-fetch divided *stored* bytes (`getsize`) by *decoded* bytes kept, so
  compressible data reported ratios below 1. `QueryReport.overfetch` is now
  `bytes_decoded / bytes_kept` (decoded units only); `bytes_fetched` stays the
  stored size, now counting the lat/lon chunks too, and is reported
  separately. Found by the final whole-branch review; missed because the
  fixtures' pseudo-random int16 data barely compresses, so stored ~ decoded.
  Guard: `test_overfetch_is_at_least_one_for_highly_compressible_data`.

- `demo query` called `edl_token()` unconditionally, so the offline CLI tests
  attempted a login (network, and failures on credentialed machines). It now
  opens the repo without a token and requests one only when the repo declares
  the PO.DAAC virtual-chunk container; the CLI tests stub `edl_token` to raise.
  Found by the final review; missed because the tests only ran on machines
  without credentials, where `edl_token()` returns `None` before any network.

- Real L2P granules are `(time=1, nj, ni)` but `chunk_slice` assumed the
  array was 2-D and silently returned wrong slices for a 3-D meta, and
  `add_covers` demanded lat/lon equal the full data shape (so real data would
  have been rejected). The spatial axes are now the trailing two: `add_covers`
  accepts rank >= 2 with singleton leading axes (size 1, chunk 1), `chunk_slice`
  raises `ConventionError` otherwise, `ChunkCoverMeta.full_chunk_slice` indexes
  the full-rank array, and `read_chunks` reads lat/lon (2-D) and data
  (full-rank) accordingly. `add_covers` now also rejects lat/lon whose shape or
  chunking differs from the data's trailing axes, and wraps missing lat/lon
  into a `ConventionError` naming the array (was a zarr `KeyError`). Found by
  the final review; missed because every fixture was 2-D and the network test
  has never run.
  Guards: the `native_store_l2p` fixture (end-to-end build -> query), the
  `chunk_slice` trailing-axes tests and the negative `add_covers`/`read_chunks`
  tests.

#### Known gaps
- Reading lat/lon on their own chunk grid is not implemented: lat/lon must be
  co-chunked with the data array's trailing two axes (build fails fast,
  `read_chunks` refuses). If real granules are not co-chunked, `build` fails
  with a clear message; supporting them needs further work.

#### Notes
- Post-filter level is `max(pixel_level, region_level)` (the finer level);
  `min` would make the test a superset. The
  (region 12, pixel 10) test case guards it.

### Demo step 1

#### Added
- Demo step 1: `virtualizarr_dggs.demo.inputs` —
  `find_granules` (CMR), `probe` (credential-free DMR++ existence),
  `open_virtual` (earthaccess `virtualize`, indirect access), and
  `python -m virtualizarr_dggs.demo`. Finding: the MODIS_A-JPL-L2P-v2019.0
  sidecar exists in the protected bucket but is not listed in CMR; bytes
  require URS. Spec §5.1.

### Increment 2

#### Added
- `schemes`: `Scheme` protocol (`name`, `region_cover`, `cell_radius`) and
  `StareScheme` over `ruststare`; `schemes.get`/`scheme_name` resolve a
  `Scheme | str`.
- `hull`: dilated spherical convex hull per chunk (`unit_vectors`,
  `convex_hull_2d`, `disc_polygon`, `dilated_hull_ring`, `to_latlon`).
  Dilation places a regular 8-gon circumscribing the δ-disc about every
  planar-hull vertex and re-hulls the union, so one point, a line and a
  polygon take the same path; `HullError` only for hemisphere-sized chunks.
- `build`: samples a chunk's lat/lon border, projects to the unit sphere,
  takes the hull dilated by `δ = 2·cell_radius(dilation_level)`, and calls
  `scheme.region_cover` — exposed as `ChunkCovers.build`. `level` and
  `dilation_level` are validated before any chunk work. Assumes the
  geolocation map is locally injective on each chunk (no bow-tie fold-over).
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
- The package exports `HullError` and `schemes` beyond increment 1's names;
  the `build` and `hull` modules are not re-exported (`build` shadowed
  `ChunkCovers.build` in the namespace). Import them as submodules.

#### Fixed (defects found by the final whole-branch review)
- **Edge-offset ("miter") dilation broke on real scan lines.** A float32-
  rounded MODIS-like cross-track line (1354 px) gives an almost-collinear,
  jittered hull whose corners are nearly straight: `dilate` raised
  `HullError: dilation too large` / `ring has a straight corner`, and thin
  slivers got 32–72° longitude spikes from near-parallel offset edges; rows
  along a parallel came out with samples ~1.2e-7 rad short of δ inside.
  *Found by:* the final review, running `build` on realistic single-scan
  chunks. *Missed because:* task tests used fat, well-conditioned swaths and
  a hexagon fallback only for exact degeneracy. *Fix:* replaced by vertex
  8-gons circumscribing the δ-disc (radius `δ/cos(π/8)`), hull of the
  union; `dilate`/`hexagon` removed. New semantic tests: float32 scan lines,
  rows along parallels at 0.5–5°, one and two points; each asserts ≥ δ
  containment and extent ≤ samples' extent + 4δ.
- **`convex_hull_2d` collapsed to the wrong two points.** Its two-vertex
  fallback returned the lexicographically first/last points, not the
  line's extremes — wrong for a near-vertical line, where x-jitter decides
  the sort. Harmless while degenerate hulls became a centroid hexagon;
  load-bearing once dilation uses hull vertices. *Found by:* the existing
  collinear containment case failing under the new dilation. *Fix:*
  extremes along the line's direction.
- **δ was a circumradius bound, the property needs a diameter.** `build`
  used `δ = cell_radius(dilation_level)`, but a pixel's cell can reach a
  full cell diameter from the pixel centre. The reviewer measured uncovered
  `dilation_level` cells whenever `level > dilation_level` (e.g. (12, 10):
  14 on `mid`; (13, 9): 258). The STARE rationale ("each level halves the
  edge; circumradius below longest edge") was also wrong: the longest edge
  at level `L` is ≈ 1.56 × `(π/2)/2^L`, the circumradius ≈ 0.90×. *Found
  by:* the final review. *Missed because:* every task test used
  `(level, dilation_level) = (8, 11)`, where coarse level-8 cover cells
  dwarf the dilation and the property holds even with no dilation at all.
  *Fix:* `δ = 2·cell_radius`; tests at (12, 10) and (13, 9) and a 0.95·δ
  ring test at the README settings.
- **`convex_hull_2d`'s collapse post-pass compared an area.** It dropped a
  vertex when `cross(prev, v, next) <= rel_eps·scale²`; at the short end
  edges of a thin sliver the cross product is tiny even though the vertex
  is a genuine extreme, so the ends were eaten. *Found by:* the final
  review; it is also what drove the miter dilation's straight corners.
  *Missed because:* the property test's own inside-tolerance was the same
  area-like quantity, and no test used a thin jittered sliver. *Fix:* drop
  only when the height `cross/|next − prev| <= rel_eps·scale`; the
  property test's tolerance is now a distance too.
- **`build` failed at fine `dilation_level` (≥ 16).** `dilated_hull_ring`'s
  vertex 8-gons have edges ~4e-5 rad long at `dilation_level` 16 and
  shorter above it; `ruststare.convex_cover` raised `ValueError: polygon is
  not convex and counter-clockwise` for the `mid` swath and a 203×271
  MODIS-like chunk at dilation 16, 17, 18, and for every swath at 27.
  *Found by:* the final review probing fine dilation levels. *Missed
  because:* no `build`/`hull` test exercised `dilation_level` past the
  README's 9–13 range, where octagon edges are degrees wide, not
  microradians. *Fix:* RustSTARE's `stare-geometry::build_constraints`
  convexity check normalised the edge cross product before comparing
  against a fixed tolerance, amplifying rounding noise at short edge
  lengths into false rejections; it now tests the un-normalised triple
  product against a fixed absolute tolerance instead (see RustSTARE
  `CHANGELOG.md`). `tests/test_build.py` gains
  `test_build_succeeds_at_fine_dilation_levels`, parametrized over `mid`/
  `sparse` and `dilation_level` 16/18/20, which fails against the
  pre-fix `ruststare` build and passes against the fixed one.
  `dilated_hull_ring`'s docstring now states its containment bound as
  `delta - O(1e-9 * extent)`, not exactly `delta` (N3).

#### Fixed (defects found while implementing this increment)
- **`convex_hull_2d`'s monotone chain popped on `cross <= eps`**, which drops
  a genuine extreme vertex when near-collinear points sort out of geometric
  order. *Found by:* the hypothesis property test, on the counterexample
  `[(0, 1), (0, -1), (1, 0), (-1.58e-24, 0)]`. *Why earlier tests missed it:*
  earlier example-based tests never generated a point whose
  near-zero cross product put it on the wrong side of the `eps` threshold.
  *Fix:* the chain pops on exact `cross <= 0`, then an eps collapse post-pass
  removes near-collinear vertices until the ring is stable (now a height
  test; see the final-review entry above).
- *(The next two entries concern the miter `dilate` and hexagon fallback,
  since replaced; kept as history.)*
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
- **Dilation is load-bearing — but only tests with `level > dilation_level`
  show it.** Mutation (ring = undilated hull, i.e. δ = 0 guarded): the
  original (8, 11) containment cases on `mid`, `antimeridian`, `pole` and
  `ragged` still pass (only `sparse` fails, by `HullError` on a one-point
  hull); the (12, 10) and (13, 9) cases fail by containment with 334–600
  uncovered pixel cells per chunk, and the README-settings 0.95·δ ring test
  with 35 uncovered points. With δ = `cell_radius` (no doubling) three of
  the four new cases and the 0.95·δ test fail (4–40 uncovered).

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
