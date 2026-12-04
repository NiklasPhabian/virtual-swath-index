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
No xarray/VirtualiZarr wiring or S2 backend yet.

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
