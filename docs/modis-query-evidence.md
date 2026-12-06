# MODIS query evidence record

This is the evidence record behind the numbers in the
[virtual swath walkthrough](virtual-swath-walkthrough.md) and the
[chunk-covers notebook](../notebooks/chunk-covers.ipynb). It summarises two
verification runs made on 2026-12-05 and states what each does and does not
show. Figures are historical single measurements, not a benchmark.

## Data

GHRSST MODIS-Aqua L2P SST, short name `MODIS_A-JPL-L2P-v2019.0`, version
`2019.0`, discovered through NASA CMR. Earthdata Login credentials and access
to CMR and the source files are required to reproduce. NASA catalog holdings
can change, so the granules are fixed by identifier in
`virtualizarr_dggs/demo/inputs.py` (`DEMO_GRANULE_NAMES`): the 2024-06-15
granules starting 00:00:00, 00:05:00 and 00:10:00 UTC.

Dataset citation: JPL/OBPG/RSMAS, GHRSST Level 2P Global Sea Surface Skin
Temperature from MODIS on the NASA Aqua satellite (GDS2), version 2019.0,
Jet Propulsion Laboratory, 2020. Accessed through NASA PO.DAAC on 2026-12-05.
[doi:10.5067/GHMDA-2PJ19](https://doi.org/10.5067/GHMDA-2PJ19).

## The query

| Parameter | Value |
| --- | --- |
| Observation-time window (inclusive, UTC) | `2024-06-15T00:04:00Z` through `2024-06-15T00:06:00Z` |
| Region ring (latitude, longitude pairs) | (-38, 12.5), (-38, 13.5), (-34, 13.5), (-34, 12.5) |
| Edges | great circles (spherical polygon), open-ocean side |
| Cover level of source chunks | 10, with dilation level 13 |
| Region level / pixel level | 12 / 13 |

## Reproduction

Build the three fixed granules (about two minutes in the recorded run):

```bash
python -m virtualizarr_dggs.demo collection-build \
  --repo ./sst-collection --level 10 --dilation-level 13
```

Run the query. The command reports matches and over-fetch; it does not
independently check for false negatives:

```bash
python -m virtualizarr_dggs.demo query \
  --repo ./sst-collection \
  --region=-38,12.5,-38,13.5,-34,13.5,-34,12.5 \
  --start 2024-06-15T00:04:00Z --end 2024-06-15T00:06:00Z \
  --region-level 12 --pixel-level 13
```

Per-array stored bytes and timings were measured with the measurement tool
against an existing collection:

```bash
python -m virtualizarr_dggs.demo.measure --existing --repo ./sst-collection
```

Its defaults are the region, window and levels above. The recorded timing run
used a separately built 30-granule collection, so the timing numbers are not
expected to be reproduced exactly by the three-granule repository. The
331-granule build below was produced with a new repository path:

```bash
python -m virtualizarr_dggs.demo.measure --repo ./sst-331 \
  --build-start 2024-06-15T00:00:00Z --build-end 2024-06-15T23:59:59Z \
  --limit 331 --level 10 --dilation-level 13
```

Use the project's virtual environment for these commands, with the `demo`
extra installed (`pip install -e ".[demo]"`).

## Correctness result (three-granule build)

An independent oracle read every latitude, longitude, SST and observation-time
pixel of the three granules, applied the inclusive UTC window, excluded
declared fill values, and tested spherical point-in-polygon membership using
great-circle edge normals. It does not use STARE.

| Result | Recorded |
| --- | ---: |
| Granules considered / selected | 2 / 2 (the third is outside the time window) |
| Exact-polygon observations in first / second granule | 1,223 / 8,348 |
| Exact-polygon observations expected | 9,571 |
| Observations returned | 9,980 |
| Exact-polygon false negatives | 0 |
| Extra observations from conservative cell coverage | 409 |
| Source chunks selected / candidates | 2 / 8 |

The 409 extras are over-fetch, not errors: spatial membership uses DGGS cell
footprints, a conservative superset of the polygon.

An earlier ring in a land-heavy area was tested against a planar
latitude/longitude oracle, which disagrees with great-circle edges; its
result was discarded and is not evidence. The numbers above come from the
corrected spherical oracle.

A later live check at the same region and time window, using the lazy xarray
interface, returned the same 9,980 hits as the eager query, matching on
granule provenance, source indices, coordinates, times, raw SST and quality
values. That compares two paths through the same index; it is not an independent
polygon oracle and not a new timing measurement.

## Scale and timing (single runs)

| Item | Recorded |
| --- | --- |
| Three-granule build | 101.29 s, 356,388 KB peak RSS, 393,216 bytes Icechunk snapshot |
| 331-granule build (one UTC day, one run) | 8,852.29 s measured by monotonic clock; 7 h 22 m 58 s whole-process wall time (difference not diagnosed) |
| 331-granule reopened index | 331 unique granules, 331 matching groups; 298 arrays of shape (1, 2030, 1354) with chunks (1, 1015, 677) and 33 of shape (1, 2040, 1354) with chunks (1, 1020, 677) |
| 331-granule query | 2 of 331 granules and 2 of 8 candidate chunks selected; 9,980 observations returned; 25.14 s total |

Selected stored chunk sizes for this query (the 30-granule timing run and the
331-granule run record the same values):

| Array | Stored bytes |
| --- | ---: |
| SST | 1,507,654 |
| Observation-time offset (`sst_dtime`) | 3,156 |
| Latitude | 4,151,286 |
| Longitude | 4,604,577 |
| Quality level | 81,772 |

In the 331-granule run, source-chunk fetching accounted for 18.56 s of the
query; a separate replay with cached compressed chunks took 8.47 s. The
30-granule run recorded 18.26 s fetching and 6.09 s for the separate replay,
with a 24.57 s query. Decoded/kept over-fetch across all arrays was 137.71 in
both.

## Limitations

- The zero-false-negative oracle was run on the three-granule build only. The
  331-granule run reproduced the same 9,980-observation result and checked
  that cached replay returned identical observations and chunk masks, but did
  not recompute the oracle across all 331 sources.
- Chunk sizes are stored-byte lengths of selected chunks, not measured network
  transfer. Fetch time includes storage-backend overhead; replay includes
  decoding, filtering and local metadata I/O but not source fetches. Caching
  raises peak memory. Other work was running during the 30-granule timing
  measurement.
- Each timing is one run on one machine, without a distribution; do not
  compare it with other systems.
- A four-day build of 1,331 granules failed after a network interruption and
  produced no index, query or size measurement. Month-scale builds, other
  source layouts, thousands-granule metadata costs and network throughput are
  unverified.
- The query interface reads SST only, and results were recorded with raw (not
  decoded) values and default filter options.
