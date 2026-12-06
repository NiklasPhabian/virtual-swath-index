# virtual-swath-index

Satellite swath data is stored as granules, each with its own latitude and
longitude per pixel, so "this place, this time" does not map to a rectangular
grid or to a few files. `virtual-swath-index` is an independent project, not
a fork of or affiliated with VirtualiZarr. It adds a spatial and temporal
index to stores built with
[VirtualiZarr](https://github.com/zarr-developers/VirtualiZarr) / Icechunk
over such data without rewriting the archive. Its current Python package is
`virtualizarr_dggs` (distribution `virtualizarr-dggs`). Each zarr chunk
carries a sorted set of `[lo, hi]` intervals on a Discrete Global Grid System
(DGGS) curve, plus observation-time bounds; a region-and-time query intersects
these and reads only the source chunks that can contain matches.

![Overlapping swath granules remain separate archival files. A virtual collection stores references and chunk covers; a region and time query selects whole chunks before filtering observations.](docs/images/virtual-swath-overview.svg)

*One queryable collection, not a stitched or regridded mosaic. The geography
and selection are schematic; covers are conservative under the builder's
documented assumptions.*

**[View the slides](https://niklasphabian.github.io/virtual-swath-index/slides.html)**
or open the **[presentation page](https://niklasphabian.github.io/virtual-swath-index/)**.

Start here:

- [Virtual swath walkthrough](docs/virtual-swath-walkthrough.md): the problem
  and mechanism, with a figure.
- [Technical note](docs/virtual-swath-technical-note.md): design choices,
  measured results, and open integration questions.
- [Slide deck](https://niklasphabian.github.io/virtual-swath-index/slides.html):
  the same story as browser-ready slides
  ([downloadable HTML source](docs/virtual-swath-slides.html)).
- [MODIS query evidence](docs/modis-query-evidence.md): the recorded real
  query, reproduction commands and limitations.
- [Chunk-covers notebook](notebooks/chunk-covers.ipynb): runs the real query
  against a built store, or a synthetic offline walkthrough.

## Status

This is research code, not a released or general-purpose package.

- Implemented: the STARE backend (`Scheme` protocol, `StareScheme` over
  `ruststare`), per-chunk covers (`ChunkCovers.build`, a dilated spherical
  convex hull per chunk), block extents for concatenated granules, a
  multi-granule collection with a versioned index, region-and-time collection
  queries (CLI and Python), and an optional lazy xarray interface.
- Demonstrated on one product: GHRSST MODIS-Aqua L2P SST. A recorded query over
  three granules selected 2 of 8 candidate chunks and returned 9,980
  observations with zero misses against an independent oracle on those three
  granules (see the evidence record). Whether the approach holds for other
  products, layouts or at larger scale is unverified.
- Current layout: only the MODIS SST collection layout is supported.
- Not implemented: the S2 backend and automatic indexed selection through
  xarray. In xarray, use `open_collection(...).subset(...)` explicitly;
  ordinary `.sel()` and `.where()` never consult the index.
- Covers are intended to be conservative under the builder's assumptions:
  extra chunks and cell-edge pixels are over-fetch, not exact-polygon
  membership.

```python
import icechunk
import zarr
from virtualizarr_dggs import ChunkCovers

repo = icechunk.Repository.open(icechunk.local_filesystem_storage("path/to/repo"))
session = repo.readonly_session("main")
root = zarr.open_group(session.store, mode="r")
covers = ChunkCovers.open(root, "sea_surface_temperature")
# region_spans: canonical (n, 2) uint64 spans in the store's DGGS position space,
# e.g. ruststare.convex_cover(lat, lon, level) for a STARE store.
mask = covers.intersecting(region_spans, "stare")   # bool over the chunk grid
```

Building covers for a new granule:

```python
from virtualizarr_dggs import ChunkCovers, schemes

stare = schemes.get("stare")
covers = ChunkCovers.build(lat, lon, chunk_shape=(203, 271), scheme=stare, level=10,
                           dilation_level=13, arrays=("sea_surface_temperature",))
covers.write(session.store, "dggs_chunk_covers/g0")
```

`build` assumes the geolocation map is locally injective on each chunk (no
fold-over): for bow-tie products, pass all pixels or pre-split chunks.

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

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test]" maturin
# With a sibling RustSTARE checkout, build its Python bindings into this venv:
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release -m ../RustSTARE/crates/stare-py/Cargo.toml
.venv/bin/pytest -q
```

## Demo: verify MODIS-Aqua L2P inputs

```bash
.venv/bin/pip install -e ".[demo]"
.venv/bin/python -m virtualizarr_dggs.demo            # CMR + HEAD, no login needed
```

The DMR++ sidecar is not advertised in CMR; the tool derives
`<data URL>.dmrpp` and probes it with an unauthenticated `HEAD`. Reading
bytes (`open_virtual`) needs an Earthdata Login in `~/.netrc`
(`machine urs.earthdata.nasa.gov`) or `EARTHDATA_USERNAME`/
`EARTHDATA_PASSWORD`; with credentials present the `network` test runs too.

## Demo (MODIS-Aqua L2P SST)

```bash
python -m virtualizarr_dggs.demo inputs                 # step 1: granule, DMR++, byte reach
python -m virtualizarr_dggs.demo build --repo ./sst-repo  # step 2: virtual manifest + covers (needs URS creds)
python -m virtualizarr_dggs.demo query --repo ./sst-repo  # step 3: region query; exit 1 on any false negative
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
.venv/bin/python -m virtualizarr_dggs.demo collection-build --repo ./sst-collection --level 10 --dilation-level 13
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

For a larger time window, specify all three selection options:

```bash
.venv/bin/python -m virtualizarr_dggs.demo collection-build --repo ./sst-day \
  --start 2024-06-15T00:00:00Z --end 2024-06-16T00:00:00Z --limit 331
```

Granules are opened and closed individually. If any granule is inadmissible
or a build fails, the entire build fails and no destination is published;
existing destinations are never overwritten.

## Query the collection

```bash
.venv/bin/python -m virtualizarr_dggs.demo query \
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

The query reports selected stored bytes per source array and decoded/kept
over-fetch across all selected arrays. To reproduce a build and query
measurement, run:

```bash
.venv/bin/python -m virtualizarr_dggs.demo.measure --repo ./sst-measure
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
.venv/bin/python -m virtualizarr_dggs.demo.measure --repo ./sst-day \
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

The example region and interval are the South Atlantic ring and 00:04-00:06
UTC window documented in
[MODIS query evidence](docs/modis-query-evidence.md) for the fixed
three-granule collection built above; use a region and time inside your own
collection's coverage, or the result is empty.

`virtualizarr_dggs.xarray` plans the same collection query as above but
returns an `xarray.Dataset` backed by Dask. It is an explicit method, not
xarray's `.sel()`/`.where()`: ordinary xarray selection never consults the
DGGS index.

```python
import zarr
from virtualizarr_dggs import schemes
from virtualizarr_dggs.demo.cli import edl_token   # Earthdata token from env/~/.netrc, or None
from virtualizarr_dggs.demo.store import open_repo
from virtualizarr_dggs.xarray import open_collection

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

## Walk through the spatial index

Install `.venv/bin/pip install -e ".[demo,xarray,notebook]"` and the RustSTARE
bindings (see Development), then start `.venv/bin/jupyter notebook` and open
`notebooks/chunk-covers.ipynb`. Run the shared setup cell, then choose one
section; there are no mode switches or hidden execution paths:

- **Live MODIS query:** reruns the collection query against an Icechunk store
  built with `collection-build` above. Edit `collection_path` in the live
  section (default `../sst-collection`, relative to the notebook's directory).
  Reading the NASA data needs Earthdata credentials (`~/.netrc` or
  `EARTHDATA_USERNAME`/`EARTHDATA_PASSWORD`) set outside the notebook. The
  notebook figure shows the 9,980 observations of the recorded query: SST
  decoded to kelvin, with pixels outside the product's valid range drawn grey
  and no quality screening.
- **Synthetic walkthrough:** a synthetic swath with local stores, no network
  and no credentials. Skip the live cells and run this section directly.

Run the cells you want manually; "Run All" is not expected to work without the
live prerequisites. The notebook is stored without outputs; the figure is
a static image from the recorded run.
