# MODIS query evidence record

This is the evidence record behind the numbers in the
[virtual swath walkthrough](virtual-swath-walkthrough.md), the slides and the
[chunk-covers notebook](../notebooks/chunk-covers.ipynb). It summarises
verification runs made on 2026-12-05 and 2026-12-10 and states what each does
and does not show. It also records one later STARE/S2 comparison. Figures are
case-specific measurements, not a general benchmark.

The headline result is the
[multi-granule coast query](#multi-granule-coast-query-four-granules-five-chunks),
because it is the one that shows chunk pruning inside granules that survive.
The [rectangle query](#full-day-space-only-query-331-granules) is kept as the
CMR cross-check, the [Bight query](#non-convex-southern-california-bight-query)
as the non-convex single-swath case, and the three-granule query because the
oracle and the lazy interface were first checked on it.

All three region queries were rerun on 2026-12-10 against a collection built
that day from the same 331 granules (serial build, 7,804 s; see
[Build time](#build-time)). Observation counts, oracle counts and selected
bytes matched the 2026-12-05 runs exactly. Query times below are from the
2026-12-10 runs where the two differ.

## Data

GHRSST MODIS-Aqua L2P SST, short name `MODIS_A-JPL-L2P-v2019.0`, version
`2019.0`, discovered through NASA CMR. Earthdata Login credentials and access
to CMR and the source files are required to reproduce. NASA catalog holdings
can change, so the granules are fixed by identifier in
`virtual_swath_index/demo/inputs.py` (`DEMO_GRANULE_NAMES`): the 2024-06-15
granules starting 00:00:00, 00:05:00 and 00:10:00 UTC.

Dataset citation: JPL/OBPG/RSMAS, GHRSST Level 2P Global Sea Surface Skin
Temperature from MODIS on the NASA Aqua satellite (GDS2), version 2019.0,
Jet Propulsion Laboratory, 2020. Accessed through NASA PO.DAAC on 2026-12-05.
[doi:10.5067/GHMDA-2PJ19](https://doi.org/10.5067/GHMDA-2PJ19).

## Multi-granule coast query (four granules, five chunks)

A non-convex polygon along the west coast of North America from Baja
California to Vancouver Island, about 300 km wide, with a notch cut into its
offshore edge off Oregon, queried with a daytime window so that the selection
spans more than one granule. The ring has 24 vertices (`COAST_LAT`,
`COAST_LON` in `docs/figures/gather.py`).

| Parameter | Value |
| --- | --- |
| Region | 24-vertex simple polygon, counter-clockwise, not convex |
| Edges | great circles (spherical polygon) |
| Observation-time window | 2024-06-15 19:00:00 to 23:30:00 UTC |
| Cover level of source chunks | 10, with dilation level 13 |
| Region level / pixel level | 12 / 13 |

| Result | One run |
| --- | ---: |
| Granules kept by the collection index (time bounds and spatial summary) | 4 of 331 |
| Chunks in those four granules | 16 |
| Chunks kept by the chunk covers | 5 of 16 (one each in three granules, two in the 22:15 UTC granule) |
| Observations returned | 478,271 |
| Exact-polygon observations in the four candidate granules | 473,817 |
| Exact-polygon false negatives | 0 |
| Extra observations from conservative cell coverage | 4,454 |
| Stored bytes of the selected chunks | 24.44 MB of 6,762 MB (0.4%) |
| of which latitude + longitude | 86% |
| Decoded/kept over-fetch | 7.18 |
| Planning (metadata only) / whole query | 0.22 s / 55.7 s, one run |

The four candidate granules start at 20:35, 22:10, 22:15 and 22:20 UTC. The
20:35 granule is on the previous orbit; its chunk 1 has a cover that touches
the polygon, so the chunk was read, but none of its pixels lie inside the
polygon (0 expected, 0 returned). That is conservative over-selection working
as specified. Every returned observation comes from the three consecutive
granules of the 22:10 to 22:21 UTC pass, so the sea surface temperature field
in the figure is continuous. A wider window would admit the night passes at
09:35, 11:10 and 11:15 UTC, and the field would then show the skin-temperature
difference between passes hours apart along the boundaries between swaths.
That difference is a property of the observations, not of the index.

NASA CMR's polygon search for the same ring and window returns the same four
granules (checked 2026-12-10). The oracle read every pixel of the four
granules; it did not read the other 327.

![Chunk selection per candidate granule in array coordinates, and the observations on the map](images/showcase-coast.png)

## Full-day, space-only query (331 granules)

A region with no time filter, against the one-day collection (331 granules,
1,324 chunks, 6.76 GB of stored chunks across the five arrays).

| Parameter | Value |
| --- | --- |
| Region ring (latitude, longitude pairs) | (32, -124), (32, -119), (36, -119), (36, -124), off Santa Barbara, California |
| Edges | great circles (spherical polygon) |
| Observation-time window | none (whole collection, 2024-06-15) |
| Cover level of source chunks | 10, with dilation level 13 |
| Region level / pixel level | 12 / 13 |

| Result | Recorded |
| --- | ---: |
| Granules kept by the spatial index | 3 of 331 |
| Chunks selected | 3 of 1,324 |
| Granules named by NASA CMR's polygon search for the same ring and day | the same 3 |
| Exact-polygon observations in the three granules (148 + 64,864 + 109,417) | 174,429 |
| Observations returned | 176,930 |
| Exact-polygon false negatives | 0 |
| Extra observations from conservative cell coverage | 2,501 |
| Stored bytes of the selected chunks | 14.57 MB of 6,762 MB (0.2%) |
| of which latitude + longitude | 12.59 MB (86%) |
| Decoded/kept over-fetch | 11.65 |
| Planning (metadata only) / whole query | 0.22 s / 32.9 s (2026-12-10); 3.9 s / 43.8 s (2026-12-05) |

What this does and does not show:

- A full-granule recheck with a boundary-inclusive polygon oracle corrected
  the original count of 174,428: it had excluded one observation exactly on
  the western edge because of floating-point rounding. The query result
  itself is unchanged.
- The oracle read every pixel of the three candidate granules and tested
  spherical point-in-polygon membership on a gnomonic plane, without STARE.
  It checks chunk selection and pixel filtering inside those granules.
- The oracle did not read the other 328 granules. That the index was right
  to reject them is supported by an independent source, NASA CMR's own
  polygon search, which returns exactly the same three granules, not by a
  pixel-level recomputation.
- Latitude and longitude make up 86% of the bytes read. They are fetched to
  filter pixels and to place the observations.
- Timings are one run on one machine.

Reproduce with `docs/figures/gather.py` (see the README); it writes the
numbers above to a JSON summary, and `docs/figures/make_figures.py` draws the
figures from it.

![Chunk covers of one granule and a zoom on the cover cells](images/showcase-chunk-covers.png)

The cover figure draws each stored interval as the STARE trixels it holds.
A chunk cover in this collection holds trixels from level 4 to level 10, the
region cover from level 6 to level 12; adjacent trixels are stored as one
merged interval. An earlier version of the figure rasterised a uniform
level-10 mesh over the covers, which misrepresented them as thousands of
fine cells.

## Non-convex Southern California Bight query

The same one-day collection was queried with a hand-drawn, 14-vertex simple
polygon following the ocean side of the Southern California coast, with a
notch in its offshore edge. Edges are great circles; the region and pixel
levels are 12 and 13, with no time filter. The exact coordinates are in
`docs/figures/gather.py`.

| Result | One run |
| --- | ---: |
| Granules selected | 3 of 331 |
| Chunks selected | 3 of 1,324 |
| Observations returned | 63,023 |
| Exact-polygon observations in candidate granules | 61,435 |
| Exact-polygon false negatives in candidate granules | 0 |
| Stored bytes selected | 14,574,280 |

The independent boundary-inclusive gnomonic polygon oracle read all pixels
of the three candidate granules. It did not read the other 328 granules, and
the CMR cross-check was skipped for this non-convex polygon. Thus the
zero-miss result does not independently verify granule pruning. The
daytime pass at 22:15 UTC contributed 38,310 returned observations.

![Daytime SST in the non-convex Southern California Bight query](images/showcase-coastline.png)

Run `docs/figures/gather.py` with `--region bight` to write the separate
`summary-bight.json` and `observations-bight.npz` files. Draw the figure with
`docs/figures/make_figures.py --only coastline` using that cache.

## The three-granule query

| Parameter | Value |
| --- | --- |
| Observation-time window (inclusive, UTC) | `2024-06-15T00:04:00Z` through `2024-06-15T00:06:00Z` |
| Region ring (latitude, longitude pairs) | (-38, 12.5), (-38, 13.5), (-34, 13.5), (-34, 12.5) |
| Edges | great circles (spherical polygon), open-ocean side |
| Cover level of source chunks | 10, with dilation level 13 |
| Region level / pixel level | 12 / 13 |

## STARE and S2: one three-granule comparison

The fixed three-granule query above was built and run separately with STARE
and S2 using the same numeric levels and input data. The third granule was
excluded by its time bounds. The table covers the remaining eight chunks and
the same five arrays: sea-surface temperature, time offset, latitude,
longitude and quality level.

| Result | STARE | S2 |
| --- | ---: | ---: |
| Time-eligible chunks selected | 2 of 8 | 2 of 8 |
| Selected stored chunk lengths | 10,348,445 bytes | 10,348,445 bytes |
| All eight chunks' stored lengths | 41,433,774 bytes | 41,433,774 bytes |
| Observations returned | 9,980 | 10,746 |
| Extra returned observations beyond the oracle | 409 | 1,175 |
| Cover interval rows, all three granules | 5,224 | 2,139 |
| Median query time, five runs | 21.3 s (20.1–22.5) | 41.7 s (40.0–52.6) |

An independent spherical-polygon oracle projected every granule's pixel
centres onto a gnomonic plane, used a boundary-inclusive polygon test, and
filtered fill values and the inclusive time window. It found **9,571** valid
centres in two chunks: 1,223 in the first granule, 8,348 in the second and
none in the third. Neither scheme missed a centre or its chunk. The oracle
tests pixel centres, not whether an entire pixel footprint touches the
polygon; the third granule had no in-polygon centres at any time, so this
oracle did not independently exercise time-bound exclusion.

Stored lengths are source chunk sizes from references, **not** measured
network traffic. Query times include source reads; the timing difference was
not profiled. The builds took about 80 s for STARE and 78 s for S2, measured
end to end including network reads. Equal numeric levels do **not** imply
equal cell sizes between schemes, and one region and one product cannot
establish a general performance ranking.

To repeat the two scheme queries, install the demo and S2 extras and configure
Earthdata Login as described above. Use new repository paths:

```bash
python -m pip install -e '.[demo,s2]'
python -m virtual_swath_index.demo collection-build --repo ./sst-three-stare --scheme stare
python -m virtual_swath_index.demo collection-build --repo ./sst-three-s2 --scheme s2
python -m virtual_swath_index.demo query --repo ./sst-three-stare --scheme stare \
  --region=-38,12.5,-38,13.5,-34,13.5,-34,12.5 \
  --start 2024-06-15T00:04:00Z --end 2024-06-15T00:06:00Z \
  --region-level 12 --pixel-level 13
python -m virtual_swath_index.demo query --repo ./sst-three-s2 --scheme s2 \
  --region=-38,12.5,-38,13.5,-34,13.5,-34,12.5 \
  --start 2024-06-15T00:04:00Z --end 2024-06-15T00:06:00Z \
  --region-level 12 --pixel-level 13
```

The default build levels are 10 and 13. These commands and the optional live
[notebook](../notebooks/chunk-covers.ipynb) run the two indexed queries; they
do not rerun the independent oracle.

## Reproduction

Build the three fixed granules (about two minutes in the recorded run):

```bash
python -m virtual_swath_index.demo collection-build \
  --repo ./sst-collection --level 10 --dilation-level 13
```

Run the query. The command reports matches and over-fetch; it does not
independently check for false negatives:

```bash
python -m virtual_swath_index.demo query \
  --repo ./sst-collection \
  --region=-38,12.5,-38,13.5,-34,13.5,-34,12.5 \
  --start 2024-06-15T00:04:00Z --end 2024-06-15T00:06:00Z \
  --region-level 12 --pixel-level 13
```

Per-array stored bytes and timings were measured with the measurement tool
against an existing collection:

```bash
python -m virtual_swath_index.demo.measure --existing --repo ./sst-collection
```

Its defaults are the region, window and levels above. The recorded timing run
used a separately built 30-granule collection, so the timing numbers are not
expected to be reproduced exactly by the three-granule repository. The
331-granule build below was produced with a new repository path:

```bash
python -m virtual_swath_index.demo.measure --repo ./sst-331 \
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

## Build time

The collection build reads each granule's DMR++, latitude, longitude and
observation-time offsets from PO.DAAC and computes hull covers for its
chunks. Measured on 2026-12-09 and 2026-12-10, one run each, on one machine
with a shared network:

| Build | Per granule | Note |
| --- | ---: | --- |
| 331 granules, serial (`--workers 1`), 2026-12-09 | 23.6 s (7,804 s total) | matches the 2026-12-05 run (8,852 s) |
| One granule, stage profile (`profile_granule`) | 27.6 s | 8.5 s open (CMR, login, DMR++), 5.3 s latitude and longitude, 7.3 s time offsets, 6.3 s covers, 0.2 s writes |
| 30 granules, 8 workers, before the hull fix | 8.0 s | network reads overlap; cover build serialises on the interpreter |
| Cover build after the hull pre-filter, 6 random granules | 0.42 s | covers byte-identical to the stored ones |
| 30 granules, 16 workers, after the hull fix | 1.8 s (53 s total) | same query result (2 of 8 chunks, 9,980 observations) |

The 6.3 s cover build was the convex hull running over every valid pixel of
a chunk whenever one boundary pixel was fill, which is most chunks of a real
granule; an Akl-Toussaint pre-filter reduced it to 0.4 s without changing a
single stored span. At 1.8 s per granule a one-day collection builds in about
10 minutes and a month in about 5 hours, where the serial build needed about
2.2 hours per day. Nothing here measures PO.DAAC's side of the connection.

## Scale and timing (single runs)

| Item | Recorded |
| --- | --- |
| Three-granule build | 101.29 s, 356,388 KB peak RSS, 393,216 bytes Icechunk snapshot |
| 331-granule build (one UTC day, one run) | 8,852.29 s measured by monotonic clock; 7 h 22 m 58 s whole-process wall time (difference not diagnosed) |
| 331-granule reopened index | 331 unique granules, 331 matching groups; 298 arrays of shape (1, 2030, 1354) with chunks (1, 1015, 677) and 33 of shape (1, 2040, 1354) with chunks (1, 1020, 677) |
| 331-granule query | 2 of 331 granules and 2 of 8 candidate chunks selected; 9,980 observations returned; 25.14 s total |
| 1,331-granule build (four UTC days, checkpointed) | All 1,331 selected sources admitted; the final resumed attempt took 10,028.57 s from its 900-granule checkpoint, not the total build time |
| 1,331-granule reopened index | 1,331 unique IDs and matching groups; stored index-array chunks: 3,474,250 bytes |
| 1,331-granule repository | 213,047,911 logical bytes; 327,553,024 allocated bytes, including retained checkpoint snapshot history |
| 1,331-granule final attempt | 1,374,376 KiB peak RSS; repository and root open 0.147 s; query 28.86 s, including 19.21 s source fetch |
| 1,331-granule query | 2 of 1,331 granules and 2 of 8 candidate chunks selected; 9,980 observations returned |

The four-day collection had 1,196 SST arrays of shape `(1, 2030, 1354)`
and chunks `(1, 1015, 677)`, 133 of shape `(1, 2040, 1354)` and chunks
`(1, 1020, 677)`, and 2 of shape `(1, 2010, 1354)` and chunks
`(1, 1005, 677)`. No selected granule was rejected; the run did not evaluate
granules outside its discovery limit.

Selected stored chunk sizes for this query (the 30-granule timing run and the
331-granule run record the same values):

| Array | Stored bytes |
| --- | ---: |
| SST | 1,507,654 |
| Observation-time offset (`sst_dtime`) | 3,156 |
| Latitude | 4,151,286 |
| Longitude | 4,604,577 |
| Quality level | 81,772 |

In the 1,331-granule run, the selected per-array stored bytes were the same
as in the table above. A separate replay of 10 cached source chunks took
9.41 s and reproduced the observations and chunk masks. In the 331-granule
run, source-chunk fetching accounted for 18.56 s of the
query; a separate replay with cached compressed chunks took 8.47 s. The
30-granule run recorded 18.26 s fetching and 6.09 s for the separate replay,
with a 24.57 s query. Decoded/kept over-fetch across all arrays was 137.71 in
both.

## Limitations

- The hull cover strategy projects each chunk's pixels onto a tangent plane
  and refuses a chunk whose pixels span a hemisphere or more. That is fine for
  5-minute swath granules such as MODIS L2P, where a chunk is a few thousand
  kilometres across. Products that store an orbit or a long track segment in
  one chunk (along-track lidar and radar such as ICESat-2, CALIPSO or GEDI,
  full-orbit files) would be refused, and for a thin track the convex hull is
  the wrong shape in any case. A cell-based strategy (the STARE cells of the
  valid pixels, dilated and coalesced) has no hemisphere limit and follows a
  track; the convention reserves `cover.strategy` for it, but it is not
  implemented.

- The zero-false-negative oracle has been run on the candidate granules of
  each region query (three for the rectangle and the Bight, four for the
  coast) and on the three-granule build. It has not been run over all 331
  granules of a day; granule-level rejection is cross-checked against NASA
  CMR's polygon search for the rectangle and the coast, not recomputed.
- Chunk sizes are stored-byte lengths of selected chunks, not measured network
  transfer. Fetch time includes storage-backend overhead; replay includes
  decoding, filtering and local metadata I/O but not source fetches. Caching
  raises peak memory. Other work was running during the 30-granule timing
  measurement.
- Each timing is one run on one machine, without a distribution; do not
  compare it with other systems.
- The four-day build required several restarts after network failures. Its
  reported build time and peak RSS describe only the final attempt, not the
  whole interrupted build; retained snapshots make repository size unsuitable
  for direct comparison with the single-commit run. Month-scale builds,
  other products and remote-index costs remain unverified.
- The query interface reads SST only, and results were recorded with raw (not
  decoded) values and default filter options.
