# virtualizarr-dggs

Spatial chunk covers for [VirtualiZarr](https://github.com/zarr-developers/VirtualiZarr)
stores over satellite swath data, using a Discrete Global Grid System (DGGS)
such as STARE or S2 as the index. Each zarr chunk carries a sorted set of
`[lo, hi]` intervals on the DGGS curve; a region query intersects intervals
and fetches only the chunks that can contain data for the region.

Design: `https://github.com/NiklasPhabian/virtual-swath-index#chunk-cover-convention`.

## Status

Increment 2 done: `schemes` (`Scheme` protocol, `StareScheme` over `ruststare`),
block extents (`ChunkCovers.concat` for granules concatenated along axis 0),
scheme-checked `intersecting(region, scheme)`, and `ChunkCovers.build` — the
`hull` strategy (dilated spherical convex hull per chunk → `region_cover`).
The MODIS demo now writes independently covered granules through
VirtualiZarr/Icechunk; collection queries and the S2 backend remain future work.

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

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test]" maturin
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
information. SST remains raw by default; `--decode` applies scale_factor and
add_offset, and `--filter-valid-range` excludes values outside valid_range.

## Walk through the spatial index

Install the notebook dependencies with `.venv/bin/pip install -e ".[notebook]"`,
then start `.venv/bin/jupyter notebook` and open
`notebooks/chunk-covers.ipynb`. The notebook runs offline on a synthetic swath
and optionally opens an existing real-data demo store. It shows where covers
live, how queries select chunks, and what smaller physical chunks can change.
For the real-data section, install `.[demo]` too and set
`MODIS_ICECHUNK_REPO` to the path of a previously built demo store before
starting Jupyter. Reading the referenced NASA data requires Earthdata login.
