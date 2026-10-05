# virtualizarr-dggs

Spatial chunk covers for [VirtualiZarr](https://github.com/zarr-developers/VirtualiZarr)
stores over satellite swath data, using a Discrete Global Grid System (DGGS)
such as STARE or S2 as the index. Each zarr chunk carries a sorted set of
`[lo, hi]` intervals on the DGGS curve; a region query intersects intervals
and fetches only the chunks that can contain data for the region.

Design: `https://github.com/NiklasPhabian/virtual-swath-index#chunk-cover-convention`.
Status: design agreed, implementation not started.
