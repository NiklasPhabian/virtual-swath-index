# virtualizarr-dggs

Spatial chunk covers for [VirtualiZarr](https://github.com/zarr-developers/VirtualiZarr)
stores over satellite swath data, using a Discrete Global Grid System (DGGS)
such as STARE or S2 as the index. Each zarr chunk carries a sorted set of
`[lo, hi]` intervals on the DGGS curve; a region query intersects intervals
and fetches only the chunks that can contain data for the region.

Design: `https://github.com/NiklasPhabian/virtual-swath-index#chunk-cover-convention`.

## Status

Increment 1 done: `spans` (numpy interval algebra, oracle-tested against
`ruststare`), `ChunkCoverMeta`, `ChunkCovers` (CSR companion arrays,
icechunk write/open). No scheme backend or builder yet.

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
mask = covers.intersecting(region_spans)   # bool over the chunk grid
```

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test]" maturin
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release -m ../RustSTARE/crates/stare-py/Cargo.toml
.venv/bin/pytest -q
```
