# virtual-swath-index

Satellite swath data is stored as granules, each with its own latitude and
longitude per pixel, so "this place, this time" does not map to a rectangular
grid or to a few files. `virtual-swath-index` adds a spatial and temporal
index to stores built with
[VirtualiZarr](https://github.com/zarr-developers/VirtualiZarr) / Icechunk
over such data without rewriting the archive. It is an independent project,
not affiliated with VirtualiZarr. The Python package is
`virtual_swath_index` (distribution `virtual-swath-index`). Each zarr chunk
carries a sorted set of `[lo, hi]` intervals on a Discrete Global Grid System
(DGGS) curve, plus observation-time bounds; a region-and-time query intersects
these and reads only the source chunks that can contain matches.

A query prunes in three layers: a collection index drops granules, per-chunk
STARE covers drop chunks inside the granules that survive, and STARE cells
drop pixels inside the chunks that were read. Pixel selection by STARE cell
is not new; the middle layer, a cover on each physical chunk of an unchanged
archive, is what this prototype adds.

![World map of one day of MODIS-Aqua swath granules. For a small region off California the spatial index keeps 3 of 331 granules and 3 of their 12 chunks.](docs/images/showcase-selection.png)

*One day of MODIS-Aqua sea surface temperature: 331 granules, 1,324 chunks,
6.8 GB. For a rectangle off Santa Barbara, with no time filter, the index keeps
3 granules and 3 of their 12 chunks (14.6 MB) using metadata alone. An
independent exact-polygon check finds no missed observation, and NASA CMR's
polygon search names the same three granules. Outlines are the real stored
covers.*

![Sea surface temperature observations returned for the region from two satellite passes.](docs/images/showcase-result.png)

A query across granules is where the per-chunk covers earn their place. For
a coastline polygon from Baja California to Vancouver Island and a daytime
window, the collection index keeps 4 of 331 granules by time and spatial
summary, and the covers then keep 5 of those granules' 16 chunks. 478,271
observations come back; an exact-polygon check over the four granules found
zero misses.

![Per-granule chunk selection in array coordinates beside the observations on a map.](docs/images/showcase-coast.png)

A non-convex Southern California Bight query inside one swath returned 63,023
observations; an independent check on its three candidate granules found zero
misses.

![Daytime sea surface temperature in a non-convex region off Southern California.](docs/images/showcase-coastline.png)

The idea in four pictures: [the problem](docs/images/showcase-one-day.png),
[the index](docs/images/showcase-chunk-covers.png),
[the selection](docs/images/showcase-selection.png) and
[the result](docs/images/showcase-result.png), plus
[what is read](docs/images/showcase-payoff.png).

**[View the slides](https://niklasphabian.github.io/virtual-swath-index/slides.html)**
or open the **[presentation page](https://niklasphabian.github.io/virtual-swath-index/)**.

Start here:

- [Virtual swath walkthrough](docs/virtual-swath-walkthrough.md): the problem
  and mechanism, with a figure.
- [Technical note](docs/virtual-swath-technical-note.md): design choices,
  measured results, and open integration questions.
- [Slide deck](https://niklasphabian.github.io/virtual-swath-index/slides.html):
  the same story as browser-ready slides
  ([HTML source](docs/virtual-swath-slides.html); it loads its figures from
  `docs/images/`).
- [MODIS query evidence](docs/modis-query-evidence.md): the recorded real
  queries, including the [STARE/S2 comparison](docs/modis-query-evidence.md#stare-and-s2-one-three-granule-comparison),
  reproduction commands and limitations.
- [Chunk-covers notebook](notebooks/chunk-covers.ipynb): runs the real query
  against a built store, or a synthetic offline walkthrough.

## Status

This is research code, not a released or general-purpose package.

- Implemented: the STARE backend (`StareScheme` over `ruststare`) and an
  experimental S2 backend (`S2Scheme` over optional `s2geometry`), both using
  the `Scheme` protocol; per-chunk covers (`ChunkCovers.build`, a dilated spherical
  convex hull per chunk), block extents for concatenated granules, a
  multi-granule collection with a versioned index, region-and-time collection
  queries (CLI and Python), and an optional lazy xarray interface.
- Demonstrated on one product: GHRSST MODIS-Aqua L2P SST. Three recorded
  queries over one day (331 granules), each checked by an exact-polygon
  oracle over its candidate granules with zero misses: a coastline polygon
  with a daytime window kept 4 granules and 5 of their 16 chunks (478,271
  observations); a rectangle with no time filter kept 3 granules and 3 of
  their 12 chunks (176,930 observations; NASA CMR names the same three
  granules); a non-convex bay inside one swath kept the same chunks (63,023
  observations). See the evidence record. Whether the approach holds for
  other products, layouts or at larger scale is unverified.
- Build cost: 1.8 s per granule with `--workers 16` (about 10 minutes for a
  day), 23.6 s serially; see the evidence record's build-time section.
- The hull cover assumes each chunk is a compact patch of swath and refuses a
  chunk whose pixels span a hemisphere. Products that store an orbit or a long
  track in one chunk (along-track lidar and radar, full-orbit files) need a
  cell-based cover strategy that is not implemented.
- Query regions may be non-convex: they must be simple spherical polygons
  with great-circle edges, no holes, and fit in one hemisphere. Either
  orientation is accepted.
- Current layout: only the MODIS SST collection layout is supported.
- The experimental `s2` backend (`pip install -e '.[s2]'`, selected with
  `--scheme s2` on the demo commands) needs the `s2geometry` bindings and does
  not import `ruststare`. A query must use the scheme the store was built
  with, otherwise it is refused. Equal STARE and S2 level numbers are not
  equal cell sizes, so the comparison below is not a like-for-like
  resolution comparison.
  - Experimental result, one comparison only: the three demo granules, source
    level 10, dilation level 13, region level 12, pixel level 13, the ring
    `-38,12.5,-38,13.5,-34,13.5,-34,12.5` and
    `2024-06-15T00:04:00Z` to `2024-06-15T00:06:00Z`. STARE and S2 selected the
    same 2 of 8 candidate chunks (the third granule is excluded by its time
    bounds), the same 10,348,445 stored bytes (chunk lengths, not network
    traffic; 41,433,774 for all 8 candidate chunks, same five arrays), and returned 9,980 (STARE)
    and 10,746 (S2) observations. A separate brute-force spherical
    point-in-polygon check (edges and vertices count as inside) found 9,571
    pixel centres in the region and time window; neither scheme missed one of
    those pixel centres or their chunks. The
    returned excess is cell-edge over-fetch. Cover rows: 5,224 (STARE) and
    2,139 (S2). Median query time over five runs, including reading the
    selected chunks and the per-pixel cell test: 21.3 s (STARE, range 20.1-22.5) and
    41.7 s (S2, range 40.0-52.6); the cause of the difference was not profiled.
  - Limits: one region, three granules, one product; build time was only
    measured end to end (about 80 s STARE and 78 s S2 including network reads
    of the source files); no remote-index benchmark.
- Not implemented: automatic indexed selection through
  xarray. In xarray, use `open_collection(...).subset(...)` explicitly;
  ordinary `.sel()` and `.where()` never consult the index.
- Covers are intended to be conservative under the builder's assumptions:
  extra chunks and cell-edge pixels are over-fetch, not exact-polygon
  membership.

```python
import icechunk
import zarr
from virtual_swath_index import ChunkCovers

repo = icechunk.Repository.open(icechunk.local_filesystem_storage("path/to/repo"))
session = repo.readonly_session("main")
root = zarr.open_group(session.store, mode="r")
covers = ChunkCovers.open(root, "sea_surface_temperature")
# region_spans: canonical (n, 2) uint64 spans in the store's DGGS position space,
# e.g. ruststare.polygon_cover(lat, lon, level) for a STARE store.
mask = covers.intersecting(region_spans, "stare")   # bool over the chunk grid
```

Building covers for a new granule:

```python
from virtual_swath_index import ChunkCovers, schemes

stare = schemes.get("stare")
covers = ChunkCovers.build(lat, lon, chunk_shape=(203, 271), scheme=stare, level=10,
                           dilation_level=13, arrays=("sea_surface_temperature",))
covers.write(session.store, "dggs_chunk_covers/g0")
```

`build` covers each chunk from its boundary pixels, dilated by a margin. That
is safe when no interior pixel lies further outside the hull of the chunk's
boundary than the margin. The test suite checks this on a simulated
MODIS-like whisk-broom swath whose scans overlap at the swath edge (the
bow-tie), and the recorded MODIS queries found no misses. Geolocation that
folds more strongly than that is not guaranteed to be covered.

## Chunk-cover convention

Covers are stored as companion arrays under the `dggs_chunk_cover`
convention, version 0.2. The metadata, array layouts, validation rules and
current limitations are specified in
[docs/dggs-chunk-cover.md](docs/dggs-chunk-cover.md).

## Development

### License

This project's independently authored Python code is MIT-licensed; see
[LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The STARE backend requires the separately licensed
[RustSTARE](https://github.com/SpatioTemporal/RustSTARE) bindings
(`GPL-2.0-only`). The MIT license does not relicense those bindings or remove
GPL obligations that may apply to an integrated distribution.
Use RustSTARE commit
[`d9abd73`](https://github.com/SpatioTemporal/RustSTARE/commit/d9abd73) or later (the figure script needs its `sid_vertices`)
for non-convex polygon covers and their validation.

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test]" maturin
# With a sibling RustSTARE checkout, build its Python bindings into this venv:
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release -m ../RustSTARE/crates/stare-py/Cargo.toml
.venv/bin/pytest -q
```

## Demo: verify MODIS-Aqua L2P inputs

```bash
.venv/bin/pip install -e ".[demo]"
.venv/bin/python -m virtual_swath_index.demo            # CMR + HEAD, no login needed
```

The DMR++ sidecar is not advertised in CMR; the tool derives
`<data URL>.dmrpp` and probes it with an unauthenticated `HEAD`. Reading
bytes (`open_virtual`) needs an Earthdata Login in `~/.netrc`
(`machine urs.earthdata.nasa.gov`) or `EARTHDATA_USERNAME`/
`EARTHDATA_PASSWORD`; with credentials present the `network` test runs too.

## Demo (MODIS-Aqua L2P SST)

```bash
python -m virtual_swath_index.demo inputs                 # step 1: granule, DMR++, byte reach
python -m virtual_swath_index.demo build --repo ./sst-repo  # step 2: virtual manifest + covers (needs URS creds)
python -m virtual_swath_index.demo query --repo ./sst-repo  # step 3: region query; exit 1 on any false negative
```

`build` writes the DMR++ manifest with `vds.vz.to_icechunk` and the
`dggs_chunk_cover` companions into a local icechunk repo whose config
registers the PO.DAAC HTTPS container without credentials; `query` opens it
with the URS bearer token in an open-time config only (never persisted).
Over-fetch is decoded bytes of the selected chunks / decoded bytes kept (both
pixels x itemsize, so it is independent of compression and always >= 1).
Stored bytes fetched (data + lat + lon chunks, via `store.getsize`) are
reported separately and are not part of that ratio.

## Build the initial multi-granule collection

```bash
.venv/bin/python -m virtual_swath_index.demo collection-build --repo ./sst-collection --level 10 --dilation-level 13
```

This builds the fixed 2024-06-15 00:00, 00:05, and 00:10 UTC MODIS-Aqua
granules into one Icechunk repo, with each granule's original arrays and
virtual source references under `granules/<producer_granule_id>`. Each group
gets its own STARE covers at `dggs_chunk_covers/g0`, aligned to its original
physical chunks, with per-chunk observation-time bounds derived from
`time + sst_dtime`. The versioned collection index records granule paths,
conservative time bounds, and flattened spatial summaries; it does not
duplicate source byte references. The granules, covers, and index are
published in one Icechunk commit. Collection queries are described below.
NASA source access needs Earthdata Login as described above.
Time offsets must be in seconds and have no non-identity `scale_factor` or
`add_offset`; packed offsets are rejected at build and query time.

To try the same three granules with both schemes, install the S2 extra and
build two separate stores:

```bash
.venv/bin/pip install -e ".[demo,s2,notebook]"
.venv/bin/python -m virtual_swath_index.demo collection-build --repo ./sst-three-stare --scheme stare
.venv/bin/python -m virtual_swath_index.demo collection-build --repo ./sst-three-s2 --scheme s2
```

The [notebook](notebooks/chunk-covers.ipynb) can query both live when the
stores and Earthdata credentials are available; otherwise it skips that
comparison. Credentials are not stored in either repository. Both commands
use level 10 and dilation level 13 by default. STARE remains the default
scheme, and a query must name the scheme used to build its store. The
[comparison evidence](docs/modis-query-evidence.md#stare-and-s2-one-three-granule-comparison)
explains why equal level numbers do not give equal resolutions.

For a larger time window, specify all three selection options, and use
`--workers` to read and index several granules at once:

```bash
.venv/bin/python -m virtual_swath_index.demo collection-build --repo ./sst-day --workers 16 \
  --start 2024-06-15T00:00:00Z --end 2024-06-16T00:00:00Z --limit 331
```

With 16 workers a granule takes about 1.8 s and the day about 10 minutes;
serially it is about 24 s per granule, almost all of it waiting on NASA's
servers. Workers read and index granules on threads; writes to the
destination stay serial and in granule order, so the store is identical to a
serial build. If any granule is inadmissible or a build fails, the entire
build fails and no destination is published; existing destinations are never
overwritten. For an interruptible build use `measure` with `--checkpoint`
(below).

## Query the collection

```bash
.venv/bin/python -m virtual_swath_index.demo query \
  --repo ./sst-collection \
  --region lat1,lon1,lat2,lon2,lat3,lon3,lat4,lon4 \
  --start 2024-06-15T00:00:00Z \
  --end 2024-06-15T00:10:30Z \
  --region-level 12 --pixel-level 13
```

The collection query first rejects granules outside the inclusive UTC interval
and spatial index, then rejects source chunks outside both predicates, reads
the selected physical chunks, and locally filters fills and observation times.
Spatial membership uses the selected STARE pixel-footprint level, so it is an
DGGS-cell approximation to the polygon rather than exact polygon membership.
It returns a flat table with producer granule ID,
source row/column, coordinates, observation time, raw SST, and optional quality
information. This API currently queries SST only, not an arbitrary list of
source variables. SST remains raw by default; `--decode` applies scale_factor and
add_offset, and `--filter-valid-range` excludes values outside valid_range.
Selected granules must agree on quality-column availability; a quality filter
requires the column on every selected granule. Collection queries do not
independently measure false negatives. The result's `chunk_masks` maps each
candidate granule ID to the chunk-grid mask actually used by the query.

### Reusing a validated snapshot (provisional)

By default `run_collection_query` is strict: every call reads and validates
the granule ID, path and time-bound columns and all granule spans (not every
index array), and rejects malformed metadata (for example non-integer or
inverted time bounds, or multi-dimensional ID/path columns) instead of
repairing it. Repeated queries against one immutable snapshot can opt into
validating once:

```python
from virtual_swath_index.collection import run_collection_query
from virtual_swath_index._validated_snapshot import prepare_validated_snapshot

handle = prepare_validated_snapshot(
    repo, snapshot_id, scheme=scheme, trust_immutable=True
)
result = run_collection_query(
    handle.root, region_lat, region_lon, start=start, end=end,
    scheme=scheme, region_level=region_level, pixel_level=pixel_level,
    validated_snapshot=handle,
)
```

- The `_validated_snapshot` module is underscore-prefixed and **provisional**;
  its interface may change.
- Strict mode stays the default. Without `validated_snapshot=...`, queries
  continue to use strict validation.
- `prepare_validated_snapshot` pays the first validation cost: it reads and
  validates all collection spans once.
- The handle owns a read-only session pinned to one snapshot. Pass the
  handle's own `handle.root` and the same scheme; a different root, session or
  scheme is refused.
- `trust_immutable=True` is required and explicit. It asserts that the backing
  storage is immutable. Out-of-band mutation or corruption of data that has
  not been read cannot be detected.
- Later queries read and validate only the span slices of granules whose time
  bounds are candidates; candidate covers keep the existing validation.
- No remote-storage speedup has been demonstrated.

The query reports selected stored bytes per source array and decoded/kept
over-fetch across all selected arrays. To reproduce a build and query
measurement, run:

```bash
.venv/bin/python -m virtual_swath_index.demo.measure --repo ./sst-measure
```

Use `--existing` to measure an existing repository, or provide
`--build-start`, `--build-end`, and `--limit` to select a larger collection.
The JSON report includes build, open and query durations, process peak RSS
through the build and through the full run, snapshot size, stored index-array
chunk bytes (excluding metadata), and per-array selected bytes. It times
source chunk fetches at the
storage interface, then reruns the query using cached compressed source chunks
to measure local decoding and filtering. Fetch time includes storage backend
overhead, not just network latency; the cached run includes local metadata I/O.
The cache and replay increase the measurement process's peak memory and work.

For an interruptible long build, use a checkpoint on the same filesystem as
the destination:

```bash
.venv/bin/python -m virtual_swath_index.demo.measure --repo ./sst-day \
  --checkpoint ./sst-day-checkpoint --checkpoint-every 10 \
  --build-start 2024-06-15T00:00:00Z --build-end 2024-06-15T23:59:59Z --limit 331
```

Progress is printed to stderr after each granule, showing processed and
durably checkpointed counts. If interrupted, rerun the same command: it
continues from the last checkpoint, rebuilding up to nine completed but
uncommitted granules plus any interrupted granule with the default batch
size. Retries are manual. The checkpoint
must match the source inventory, cover settings, build code and dependency
versions; mismatches are rejected rather than mixed. A lock prevents
simultaneous writers. Publication is atomic and refuses an existing
destination. This checkpoint path currently requires Linux `renameat2` and a
local filesystem; a sibling `.lock` file remains after publication.

The JSON build time and peak RSS describe the current process attempt, not
earlier attempts. Checkpointed repositories retain Icechunk snapshot history,
so their repository size is not directly comparable to a one-commit build.
If the build was published but the subsequent query was interrupted, use
`--existing` to measure the published repository.

## Lazy xarray selection (optional)

```bash
.venv/bin/pip install -e ".[demo,xarray]"
```

The region is a simple spherical polygon with great-circle edges, no holes,
and must fit in one hemisphere; either orientation is accepted. Matching is
conservative by STARE cell, so it can return observations outside the exact
polygon. The example region and
interval are the South Atlantic ring and 00:04-00:06
UTC window documented in
[MODIS query evidence](docs/modis-query-evidence.md) for the fixed
three-granule collection built above; use a region and time inside your own
collection's coverage, or the result is empty.

`virtual_swath_index.xarray` plans the same collection query as above but
returns an `xarray.Dataset` backed by Dask. It is an explicit method, not
xarray's `.sel()`/`.where()`: ordinary xarray selection never consults the
DGGS index.

```python
import zarr
from virtual_swath_index import schemes
from virtual_swath_index.demo.cli import edl_token   # Earthdata token from env/~/.netrc, or None
from virtual_swath_index.demo.store import open_repo
from virtual_swath_index.xarray import open_collection

repo = open_repo("./sst-collection", token=edl_token())   # token only in the open-time config
session = repo.readonly_session("main")
root = zarr.open_group(session.store, mode="r")

collection = open_collection(root, scheme=schemes.get("stare"))
subset = collection.subset(
    [-38, -38, -34, -34], [12.5, 13.5, 13.5, 12.5],   # region lat, lon vertices (South Atlantic)
    start="2024-06-15T00:04:00", end="2024-06-15T00:06:00",
    region_level=12, pixel_level=13,
)                                      # metadata read and chunks planned; no source reads
result = subset.compute()              # reads the selected source chunks
hits = result.isel(observation=result["matches"].values)   # keep matching samples only
```

`subset` accepts the same `decode`, `filter_valid_range` and `quality_filter`
options as the query above, with the same defaults.

- **Eager planning, deferred reads.** `open_collection(...).subset(...)` reads
  collection index and cover metadata and chooses chunks immediately, so
  metadata errors surface there. Source observation chunks are read only by
  `.compute()` (or any other Dask evaluation); source errors surface then.
  Results are not cached between computations.
- **Selected chunks, not matches.** The dataset has one `observation`
  dimension holding every position of every selected chunk (granule, chunk,
  then within-chunk order), not only matching samples. `matches` combines the
  spatial, time, fill, valid-range and quality predicates. Samples where
  `matches` is false keep their coordinates (`lat`, `lon`, `observation_time`,
  `producer_granule_id`, `source_i`, `source_j`) but
  `sea_surface_temperature` (and `quality_level`, when present) is NaN. Select
  matches after computing, as above. `result.where(...)` can also be used, but
  its result dtypes depend on the variable.
- **Conservative spatial result.** Membership uses the STARE pixel-footprint
  level, a DGGS-cell approximation of the polygon. Some samples just outside
  the polygon can match; avoiding misses depends on the cover-building
  assumptions described above.
- **Lifetime and credentials.** The `root`, its open Icechunk `session`, and any
  source credentials must stay valid until the result is computed. The handle
  does not store or persist credentials. Source files are read
  from their original archive via the virtual references; nothing is rewritten.
- **Current limits.** Only the existing MODIS SST collection layout is
  supported (`sea_surface_temperature`, `sst_dtime`, `lat`, `lon`, optional
  `quality_level`); not arbitrary variables or layouts. Empty selections give a
  zero-length dataset.

## Regenerate the figures

```bash
.venv/bin/pip install -e ".[demo,figures]"
.venv/bin/python docs/figures/gather.py --repo ./sst-day --cache ./figure-cache        # needs Earthdata Login
.venv/bin/python docs/figures/make_figures.py --repo ./sst-day --cache ./figure-cache  # local only
```

`gather.py` runs the full-day query on a one-day collection (built with
`collection-build ... --limit 331` above), the exact-polygon oracle on the
candidate granules and the CMR cross-check, and writes a summary.
`make_figures.py` draws the figures from the stored covers and that summary.

## Walk through the spatial index

Install `.venv/bin/pip install -e ".[demo,xarray,notebook]"` and the RustSTARE
bindings (see Development), then start `.venv/bin/jupyter notebook` and open
`notebooks/chunk-covers.ipynb`. It has two parts and "Run All" works in both
cases:

- **Part 1, a real query in three calls:** `open_day('../sst-day')`,
  `query_region(day, lat, lon, start=..., end=...)` and `show(report)`, from
  `virtual_swath_index.demo.notebook`. It runs the coastline query against a
  one-day collection built as above and prints the three pruning layers
  (granules by the collection index, chunks by the covers, observations) with
  the bytes read. If `../sst-day` is absent, Part 1 is skipped. Reading the
  NASA data needs Earthdata credentials (`~/.netrc` or
  `EARTHDATA_USERNAME`/`EARTHDATA_PASSWORD`) set outside the notebook.
- **Part 2, the mechanism on synthetic data:** what a cover is, why a chunk
  is not a rectangle on the map, and what smaller chunks buy. No network, no
  credentials.

The notebook is committed with the outputs of a run against the 2026-12-10
collection.
