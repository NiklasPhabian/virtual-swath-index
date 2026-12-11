# Changelog

Newest first. Fixed defects record how they were found and why existing
tests missed them.

## Unreleased

### S2 backend

#### Added
- Experimental `s2` scheme over the optional `s2geometry` bindings (`pip install '.[s2]'`), with
  leaf-range spans, conservative `S2RegionCoverer` covers for convex and simple concave rings, and
  `--scheme {stare,s2}` on the demo `build`, `collection-build` and `query` commands. It never
  imports `ruststare`. The scheme-agnostic build properties and the threaded collection build run
  for both schemes. One experimental three-granule real-data query comparing STARE and S2 is
  documented in the README; equal level numbers are not equal resolutions.

### Collection build

#### Added
- `build_collection_store(..., workers=N)` and `--workers N` on `collection-build` and
  `measure`: up to `N` granules are opened, read and indexed concurrently on threads, each
  through its own scratch in-memory Icechunk store; writes to the destination stay serial and
  in granule order, so the store is byte-identical to a `workers=1` build (tested). A profile
  of one granule (`python -m virtual_swath_index.demo.profile_granule`) showed 21 s of the
  27.6 s per granule waiting on PO.DAAC and CMR, 6.3 s building covers and 0.2 s writing.
  Measured on 2024-06-15 granules 1 to 30: 239 s with 8 workers (8.0 s per granule) against
  27.6 s per granule serial, same query result (2 of 8 chunks, 9,980 observations). The
  remaining floor was the cover build; see the hull entry below.
- `virtual_swath_index.demo.profile_granule`: wall-clocks the build stages of one granule.

### Dissemination

#### Changed
- The headline query is now a non-convex coastline polygon with a daytime window that spans four
  granules: the collection index keeps 4 of 331 granules, the covers keep 5 of their 16 chunks,
  478,271 observations, 0 missed by the exact-polygon oracle, same four granules as CMR. The
  rectangle stays as the CMR cross-check and is described as checking the granule layer only.
  Every document (README, walkthrough, slides, Pages index, technical note, evidence record) names
  the three pruning layers and says the chunk layer is the new part.
- The cover figure draws stored intervals as the trixels they hold (levels 4 to 10 inside a chunk
  cover), via new `ruststare.sid_vertices` and `sid_levels`; it had painted a uniform level-10 mesh.
  New `showcase-coast.png` shows per-granule chunk selection in array coordinates beside the map.
- The notebook is restructured around three calls from the new `virtual_swath_index.demo.notebook`
  module (`open_day`, `query_region`, `show`), with the synthetic mechanism as Part 2, and is
  committed with outputs from a run against the 2026-12-10 collection.
- Documented the hemisphere limits where they belong: a query polygon must span less than 180
  degrees; the hull cover refuses a chunk wider than a hemisphere, so orbit-long chunks need a
  cell-based cover strategy that is not implemented.

### Hull covers

#### Fixed
- `convex_hull_2d` ran Andrew's monotone chain, a per-point Python loop, over every valid pixel
  of a chunk whenever one boundary pixel was fill, which is every edge chunk of a real MODIS
  granule: about 700,000 points and 6.4 s per granule, 9.3 s of a 9.5 s cover build in one
  profile. STARE's own cover call was 0.12 s. An Akl-Toussaint pre-filter now keeps only points
  outside the polygon of extremes in 32 directions (one matrix product), which cannot drop a hull
  vertex; the chain then runs on a few thousand candidates. `disc_polygon` and `_tangent_basis`
  are batched over hull vertices. Covers rebuilt for six random granules of the one-day
  collection are byte-identical to the stored ones; mean build 0.42 s per granule. With 16
  workers, 30 granules built in 53 s (1.8 s per granule) against 27.6 s per granule serial.
  Found by profiling a real granule after a synthetic one (clean boundary, no fill) had hidden
  the fallback path.

### Package

#### Changed
- Renamed the Python package from `virtualizarr_dggs` to `virtual_swath_index`
  (distribution `virtualizarr-dggs` to `virtual-swath-index`) to match the
  repository and to stop borrowing VirtualiZarr's name. Older changelog entries
  below keep the old module paths. `import virtualizarr_dggs` no longer works;
  there is no compatibility shim.

### Collection index

#### Fixed
- The opt-in validated-snapshot fast path (prototype) sliced
  `granule_spans` once per candidate granule, so granules sharing a physical
  Zarr chunk re-read and re-decompressed it. A local no-time-filter benchmark on
  a 1,331-granule collection measured 1,346 span reads and 291,991,418
  returned Zarr bytes against 16 reads and 3,444,274 bytes for the strict
  planner, and 6.45 s against 0.72 s. These are local Zarr-level figures, not
  remote results. Planning now keeps one physical span chunk at a time and
  loads each needed chunk once. The earlier selective-read test used one row
  per chunk, so no chunk was ever shared or crossed by a granule.
- The collection index reader coerced `granule_observation_time_bounds_ns` to
  int64 before checking it (bounds `[0.5, 1.5]` silently became `[0, 1]`),
  accepted two-dimensional `granule_id` and `group_path` columns, and did not
  reject inverted time intervals other than the empty-granule sentinel. Both
  the strict reader and `prepare_validated_snapshot` now require
  one-dimensional ID/path columns, raw int64 bounds, and no inverted interval
  except the sentinel. An independent code review found it; earlier tests
  checked granule spatial spans and offsets but not the time-bounds dtype,
  shape or inverted intervals.

### Query regions

#### Added
- Queries accept non-convex simple spherical polygons with great-circle edges,
  no holes, either orientation, and fitting in one hemisphere. Pixel matching
  remains conservative by STARE cell; chunk building still uses convex covers.

#### Fixed
- Non-convex query regions were rejected by the convex chunk-cover backend.
  This surfaced when an L-shaped query was attempted; earlier query tests
  used only convex regions and did not exercise concavities.

### Showcase

#### Added
- A non-convex Southern California Bight query and daytime SST figure.
  An independent polygon oracle found zero missed observations in its three
  candidate granules; the other granules were not independently checked.
- A full-day, space-only query on the 331-granule collection as the headline
  evidence: 3 of 331 granules and 3 of 1,324 chunks selected, 176,930
  observations returned, zero misses against an exact spherical-polygon
  oracle on the candidate granules, and the same three granules named by
  NASA CMR's polygon search. `docs/figures/gather.py` records it.
- Four figures drawn from the real stored covers and that query
  (`docs/figures/make_figures.py`, new `figures` extra): the day's granules,
  the chunk covers with their triangular cells, the selection, the returned
  SST, and what is read. The slide deck, README, walkthrough, technical note
  and presentation page are rebuilt around them, with a short account of the
  STARE sidecar and STARE-PODS lineage and of open questions.
- A test that every pixel of a simulated MODIS-like bow-tie swath lies in
  its chunk cover, for chunk boundaries that cut through scans.
- A GitHub Pages presentation site and a conceptual figure showing separate
  source swaths, their virtual collection, and region/time chunk selection.
  The README and standalone slide deck reuse the same figure.

#### Changed
- Added a strict `VDGGS_REQUIRE_RUSTSTARE=1` oracle-test mode, explicit
  `ChunkCoverMeta` unhashability, a `ChunkCovers.write` array/group collision
  guard, and two-commit multi-granule Icechunk round-trip coverage. The
  `intersecting` implementation-detail test was replaced by a brute-force
  behavioral comparison; no `chunk_slices` helper was added because no
  repeated call-site need exists.
- The README now names RustSTARE commit `ffebe13` or later as the minimum
  revision for the STARE backend.
- Collection query planning validates packed `sst_dtime` and chunk-cover
  metadata only for granules that remain candidates after time and region
  pruning. Granules pruned by the collection index are not opened or
  validated during planning.
- The notebook now has shared setup followed by separate, straight-line live
  MODIS and synthetic sections. Run the desired cells manually rather than
  choosing an execution mode or following conditional wrappers.

#### Fixed
- The showcase's original polygon oracle excluded one observation exactly on
  the western boundary because of floating-point rounding. A generalized,
  boundary-inclusive oracle exposed the discrepancy in cached results and a
  full-granule recheck confirmed it; earlier checks had no boundary case.
  The expected count is 174,429 rather than 174,428; returned observations
  and the zero-miss result are unchanged.
- Collection builds stopped on transient source-read failures, including an
  HTTP 403 that succeeded on a later restart. Found during a checkpointed
  large-collection build; earlier tests covered manual resume after failure
  but did not exercise automatic recovery. Source reads now retry recognized
  transient failures with bounded, jittered backoff; persistent failures still
  propagate without publishing a partial collection.
- The showcase query did not demonstrate spatial selection: its two-minute
  window alone excluded all but two of 331 granules, so "2 of 331" was the
  time filter's doing. Found in an independent review that asked what each
  filter contributed; the evidence checks were about correctness of the
  returned observations, not about which predicate did the pruning. The
  windowed query is kept as a secondary example and labelled as such.
- The README told users of bow-tie products to "pass all pixels", an option
  `build` does not have, while the demo product (MODIS) is itself a bow-tie
  product. Found by reading the claim against the API and the demo; no test
  covered whisk-broom geometry. The statement now describes the actual
  condition and a simulated bow-tie swath is tested.
- Query regions must be convex and counter-clockwise (anything else is
  refused), but the user-facing documents did not say so. Found by trying an
  L-shaped region. Now stated in the README, walkthrough and slides.
- The slide deck embedded its figures as base64, which made it a 1.3 MB file
  that could not be reviewed in a diff. It now loads figures from
  `docs/images/`, and the Pages workflow publishes that directory's figures.
- The rebuilt showcase called a per-pixel index "the obvious next step" for
  the geolocation bytes. An earlier experiment in this project had already
  measured one STARE identifier per pixel as larger than the coordinates.
  Found when the claim was questioned and checked against that record; the
  text was written from the dissertation's sidecar idea without rereading
  the experiment. The documents now report the measurement.
- Slide documentation links now use public GitHub URLs. Preparing the hosted
  deck exposed that relative links would point to files absent from the
  presentation site; earlier checks covered the repository copy, not a
  separately deployed page.
- The slide deck did not distinguish explicit indexed `subset` from ordinary
  xarray selection or explain its `matches` mask. A review against the
  technical note found the omission; existing interface tests exercise
  behavior but do not check presentation wording. The deck now states both
  distinctions and describes pruning as using index metadata.

### Public convention reference

#### Fixed
- The `spec_url` written to every store's root `zarr_conventions` pointed at
  an unavailable design document. The
  release review found it; existing tests read the root entry and checked its
  name but never validated `spec_url`, so the link was never checked. The URL now targets
  the README's `Chunk-cover convention` section, which links the new
  `docs/dggs-chunk-cover.md`, and a test checks both locally.

### Restartable scale measurement

#### Fixed
- A network interruption during the 1,331-granule build discarded hours of
  unpublished work, and the measurement command gave no granule-level
  progress. The failed real run exposed this operational gap; earlier
  failure tests checked cleanup but did not require a restart. Optional
  batched checkpoints now preserve committed progress, reject incompatible
  resumes and concurrent writers, and report processed and saved counts.
  Complete collections are still published atomically.

### Lazy xarray collection interface

#### Fixed
- Eager collection queries joined per-granule quality arrays with
  `np.concatenate`, promoting mixed int64 and float32 granules to float64 and
  rounding integers above 2**53, while the lazy xarray view kept source
  values. Final review of the lazy interface found the divergence; earlier
  tests compared only same-dtype or small-integer quality. Eager results now
  keep the dtype when promotion is exact and otherwise use object-backed
  native scalars.

### Scaling measurement

#### Fixed
- The initial measurement cache inherited a Zarr size check that read the
  whole source chunk, causing extra fetches while counting bytes. A real
  timing comparison exposed the discrepancy; the first cache test checked
  replay but not size accounting. Size checks now delegate to Icechunk's
  metadata-based implementation.

#### Measured
- A 331-granule real collection built and reopened with all 331 groups;
  build time was 8,852.29 monotonic seconds and whole-process wall elapsed
  was 7h 22m 58s. The corrected query selected 2 granules and 2 of their 8
  chunks, returning 9,980 observations. Reproduction, per-array bytes,
  layout counts and timing caveats are in `docs/modis-query-evidence.md`. A
  1,331-granule attempt failed after a network interruption; staging was
  cleaned, so that measurement remains outstanding.

### Collection notebook

#### Fixed
- The notebook repeated chunk-pruning logic and showed the superseded planar
  oracle result. Project review found the stale evidence and duplicated
  selection; earlier notebook checks only executed the offline illustration.
  Query results now expose the masks actually used, and the notebook presents
  the corrected spherical-oracle and source-byte measurements.
- Duplicate granule IDs in a malformed index could overwrite returned
  per-granule masks. Adding those masks exposed the ambiguity; existing index
  fixtures contained only unique IDs. Collection queries now reject duplicates.

### Collection query refactoring

#### Fixed
- Collection query code in the core package depended on the SST demo, while
  aliases and duplicated fill handling exposed inconsistent interfaces.
  Project review traced these dependencies; earlier tests exercised the
  demo entry point but did not check a standalone core import. The collection
  query now lives in core, uses one public name per operation, and shares
  geolocation fill handling with the builder.
- Collection reports omitted selected stored bytes per source array. Review
  found that SST-only accounting hid geolocation I/O; previous tests checked
  observation counts rather than byte breakdowns. Reports now include each
  selected array and decoded/kept over-fetch across all arrays.
- Vectorized observation-time conversion could cast a float rounded to
  2**63 nanoseconds instead of reporting an out-of-range value. Boundary
  inspection during this refactor exposed the rounding; existing tests
  exercised time addition but not float-to-int conversion at the upper limit.
  The conversion now rejects that value and overflowing float operations
  explicitly before casting.

### Collection format

#### Fixed
- Collection indexes omitted cover-level provenance and readers ignored a
  mismatched position encoding. Project review found the missing format
  contract; earlier fixtures only checked the scheme name. New builds record
  cover and dilation levels, and readers reject incompatible encodings and
  level metadata. The optional chunk-time companion now has documented shape,
  dtype and empty-sentinel rules, enforced by the cover reader.

### Collection build scaling

#### Fixed
- A mid-build failure left an incomplete repository at the requested path,
  and opening every dataset before writing made memory scale with collection
  size. Project review traced the all-at-once builder; earlier tests
  exercised admission failures but not a failure after writing began. Builds
  now process and close one dataset at a time in a private staging directory
  and publish only after committing all granules.
- Collection builds repeated a CMR search for each granule and suppressed all
  deprecation warnings. Review found both in the discovery path; previous
  tests checked virtualization options, not discovery reuse or unrelated
  warnings. Discovered records are reused and only the known VirtualiZarr
  registry warning is filtered.

#### Measured
- The real CLI build for 30 MODIS-A granules from 2024-06-15 00:00–02:30
  UTC completed in 15m 45.47s with peak RSS 372,424 KiB. The committed store
  reopened with all 30 granule groups and corresponding index entries. A
  fixed three-granule real build also completed.

### Collection query correctness

#### Fixed
- Mixed quality-column availability could produce misaligned results or
  silently skip a requested quality filter. Selected granules now reject
  incompatible quality availability and missing filtered columns. Project
  review found the mismatch; earlier fixtures lacked mixed-quality granules.
- Documented UTC `Z` timestamps and timezone-aware values raised warnings
  under strict warning handling. They now convert explicitly to UTC while
  retaining nanosecond precision. Review exercised the README example;
  earlier offline queries used integer or timezone-naive bounds.
- Removed unmeasured collection false-negative fields and the CLI exit branch
  that depended on their constant zero. Review traced the placeholder values;
  earlier tests checked result counts, not the misleading result fields.

### Packed observation times

#### Fixed
- Non-identity `sst_dtime` scale and offset metadata was ignored while
  deriving time bounds and filtering observations, potentially pruning valid
  data. Project review found this with a scaled synthetic granule; prior
  tests and the real MODIS sample used unpacked seconds. Build admission now
  rejects packed offsets before creating a repository, and queries reject
  them even in time-pruned granules.

### Collection pruning regression

#### Fixed
- Version-2 collection queries silently skipped granule-span pruning if its
  index arrays were absent and accepted malformed span offsets or unchecked
  spans in time-rejected granules. Readers now require and validate both
  arrays before pruning. Mutation review found that disabling any
  of the three pruning stages left the offline tests passing: hand-built
  fixtures omitted spans and did not assert pruning counts. A builder-backed
  three-granule spherical-oracle regression now detects each disabled stage.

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

#### Fixed
- Replaced the planar latitude/longitude ray-cast used as the collection's
  "exact polygon" oracle. The query ring is bounded by great-circle arcs; the
  earlier test only happened to report zero misses because its land-heavy
  region contained no valid observations in the edge mismatch. Found during
  review by probing 4,000 points near the north edge: the STARE
  query rejected 1,950 points just 0.001 degrees inside the planar edge.
  Synthetic and network tests now recompute spherical convex-polygon
  membership from unit vectors and great-circle edge normals, independent of
  library code. The synthetic test failed under a deliberate all-chunks-pruned
  mutation, then passed after restoration.

#### Verified
- The corrected open-ocean-side query (`2024-06-15T00:04:00Z` through
  `00:06:00Z`, latitude `[-38, -38, -34, -34]`, longitude
  `[12.5, 13.5, 13.5, 12.5]`) returned data from both consecutive granules
  while the time window rejected the third. The independent oracle expected
  9,571 observations (1,223 and 8,348 from the first two granules); the query
  returned 9,980, with zero false negatives and 409 conservative STARE-cell
  extras. It considered/selected 2 granules and selected 2 of 8 physical
  chunks. The three-granule build remained 101.29 seconds, 356,388 KB peak RSS,
  and a 393,216-byte local snapshot.
- The previous query's 24.06-second latency and 9,162,715-byte estimate were
  for its different land-heavy ring and are not measurements of the corrected
  query. Corrected-query per-array byte and latency measurements are recorded
  in a later measurement. CMR discovery found 331 granules for one day and 1,331 for
  four days; these inventories were not built, and broader layout and network
  scaling remain unverified.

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

### Demo query and store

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

### Demo inputs

#### Added
- `virtualizarr_dggs.demo.inputs` —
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
