# Querying virtual satellite swaths by chunk

**A research prototype for finding observations by place and time without
rewriting the source archive.**

Satellite swaths are commonly stored as separate granules, with latitude,
longitude and observation time varying across their pixels. A region of
interest therefore does not generally correspond to a rectangular array
slice. A reader needs to discover which granules and physical chunks might
contain observations before fetching and filtering them.

This project adds a spatial and temporal index to an Icechunk-backed virtual
collection. Virtual references describe **where the source bytes are**;
companion covers describe **where observations in a chunk may be**. The
original files remain in place. The result is a way to plan an explicit
region-and-time query before reading observation chunks, while retaining a
familiar xarray interface for the selected data.

## Design

The prototype uses [VirtualiZarr](https://virtualizarr.readthedocs.io/en/latest/)
to build virtual references to the original files and Icechunk to store those
references alongside the index. Each granule keeps its own arrays and chunk
grid rather than being forced into a single rectangular data cube. A
collection index summarizes the granules; chunk covers and observation-time
bounds provide finer selection.

The default spatial backend, [STARE](https://github.com/SpatioTemporal/STARE),
divides the sphere into a hierarchy of triangular cells; RustSTARE supplies
its cell and region operations. The experimental S2 backend uses the optional
`s2geometry` bindings and a hierarchy of S2 cells without importing RustSTARE.
Both implement the same scheme interface, but their position spaces differ.
A STARE cell is stored as an inclusive spatial span; an S2 cell is stored as
the inclusive range of its leaf-cell IDs. The shared NumPy interval algebra
compares sorted spans, not file offsets. A store records its scheme and
position encoding, and readers reject a query using a different scheme.
The [chunk-cover convention](dggs-chunk-cover.md) specifies how covers map
back to chunks and how readers validate them.

A query proceeds in two stages:

1. Compare the requested time window and region cover with granule and chunk
   summaries. Reject chunks that cannot intersect.
2. Read the remaining physical chunks through their virtual references.
   Filter observations by time, validity and the chosen scheme's cell overlap with the
   region, retaining source granule and pixel provenance.

Covers deliberately over-approximate. Selecting a chunk does not mean every
pixel matches, and a matching cell can extend beyond the exact query
polygon. Conversely, a missed relevant chunk is a correctness defect.
Conservativeness depends on the builder's documented assumptions, including
no geolocation fold-over within a chunk.

The optional xarray interface makes this split visible:
`open_collection(...).subset(...)` reads index metadata and plans chunks
eagerly; the returned Dask-backed dataset reads source observations when
computed. It contains positions from selected chunks and a `matches` mask,
not just matching observations. Ordinary xarray `.sel()` and `.where()`
do not use this index. The [README example](../README.md#lazy-xarray-selection-optional)
shows the complete setup and how to select matches.

## What was measured

The headline measurement is a space-only query over one day of MODIS-Aqua
sea surface temperature: 331 granules, 1,324 chunks, 6.8 GB of stored chunks.

The query that shows the chunk layer is a non-convex coastline polygon from
Baja California to Vancouver Island with a daytime window (19:00 to 23:30
UTC). The collection index kept **4 granules** of 331 by their time bounds and
spatial summaries; the chunk covers then kept **5 of those granules' 16
chunks**, one each in three granules and two in the fourth. The query returned
**478,271** observations. An independent spherical-polygon oracle read the
four candidate granules in full and expected **473,817**, with **zero
misses**; NASA CMR's polygon search names the same four granules. The selected
chunks hold **24.4 MB**, 0.4% of the day, 86% of it latitude and longitude.
Every returned observation comes from one pass (22:10 to 22:21 UTC); a wider
window would admit the night passes and show the skin-temperature difference
between passes hours apart where swaths meet, which is a property of the
observations that a per-observation query exposes rather than averages away.

![Per-granule chunk selection in array coordinates beside the observations on a map](images/showcase-coast.png)

The granule layer is cross-checked by a second query: a convex rectangle off
Santa Barbara, California, with no time filter. The index kept **3 granules
and 3 of their 12 chunks**, and the query returned **176,930** observations;
the oracle on the three candidate granules expected **174,429** with **zero
misses**. NASA CMR's polygon search names the same three granules. That
agreement checks granule-level rejection; it says nothing about the chunk
layer, which a granule catalog does not have. The selected chunks hold
**14.6 MB**, 0.2% of the day.

![The three kept granules and chunks on a world map of the day's granule covers](images/showcase-selection.png)

Building the index took 23.6 s per granule serially, 21 s of it reading from
NASA's servers and 6 s computing the convex hull of each chunk's pixels.
Reading granules on 16 threads and pre-filtering the hull candidates brought
it to **1.8 s per granule**, about 10 minutes for a day, with byte-identical
covers.

An earlier, smaller measurement follows. For one MODIS-Aqua sea-surface-temperature query, a three-granule collection
was queried for an ocean region and a two-minute observation-time window.
The time window excluded one granule; the query selected **2 of 8** candidate
chunks from the other two. It returned **9,980** observations.

An independent spherical-polygon oracle read the full three-granule data and
found **9,571** exact-polygon observations, with **zero misses** in this case.
The other 409 results are extras admitted by the conservative cell
approximation. A subsequent live xarray query agreed with the eager query; it
was not a second independent oracle.

In a separate 331-granule collection, the same query selected two granules and
two of their eight candidate chunks, returning the same 9,980 observations.
The independent oracle was **not** rerun across all 331 sources. Selected
stored chunk lengths across SST, time offset, latitude, longitude and quality
were approximately **10.3 MB**; this is not measured network transfer.
Timings are individual runs, not a comparative benchmark. See the
[evidence record](modis-query-evidence.md) for the dataset citation,
parameters, reproduction commands and full qualifications.

The same fixed three granules and two-minute query were also run with STARE
and S2. Both selected **2 of 8** time-eligible chunks, with **10,348,445**
stored bytes selected out of **41,433,774** across the same five arrays.
An independent boundary-inclusive spherical-polygon check found **9,571**
valid pixel centres in the region and window; neither scheme missed a
centre or its chunk. STARE returned **9,980** observations and S2
**10,746**, including conservative extras. Median query times over five runs
were **21.3 s** and **41.7 s**, respectively, including source reads; the
cause of the timing difference was not profiled. Numeric levels do not
represent equal resolution across the two schemes, so this single query
does not establish a general performance ranking. The
[comparison evidence](modis-query-evidence.md#stare-and-s2-one-three-granule-comparison)
records the parameters, limitations and commands.

## Connections and next questions

This work continues two earlier STARE ideas: sidecar files holding a STARE
index per pixel, and STARE-PODS, which re-partitioned observations into
shards named after STARE cells. It keeps the hierarchical cover as the common
spatial language but attaches it to physical chunks of the unchanged archive
instead of rewriting or duplicating it.

Queries accept simple spherical polygons with great-circle edges, no holes,
either orientation, spanning less than 180 degrees. Matching is conservative
by the selected scheme's cells. The hull cover strategy assumes each chunk is a compact patch
of swath and refuses a chunk whose pixels span a hemisphere; products that
store an orbit or a long track in one chunk (along-track lidar and radar,
full-orbit files) need a cell-based cover with no such limit, which the
convention allows but the builder does not implement. Open questions that follow directly from the measurement:
query planning still opens every granule's metadata before pruning, and most
bytes read are geolocation. Storing one STARE
identifier per pixel instead was tried and was not smaller than the
coordinates; a more compact geolocation encoding is untested.

[Icechest](https://github.com/developmentseed/icechest/tree/d8a1d162ca9a2ed489001cf5ebdcd7afce690020)
explores a related collection problem using Icechunk for arrays and Iceberg
for tabular metadata, with a snapshot tying the two versions together. This
prototype instead keeps its present collection index and chunk covers in
Icechunk companion arrays. The approaches could be complementary, but no
Icechest integration or performance comparison has been demonstrated.

The current MODIS demo uses DMR++ sidecars to help construct virtual
references. A possible future direction is to publish version-bound chunk
covers alongside DMR++ and allow a service such as Hyrax to use them before
serving data. That would need agreement on chunk identity, geometry,
versioning and authentication. It is an integration idea, not an implemented
Hyrax endpoint or a result of the present measurement.

The prototype currently supports the MODIS SST collection layout, STARE and
experimental S2; general-purpose xarray indexed selection is not implemented.
Other products and layouts, larger-scale costs, and resolution-matched
comparisons between indexing schemes remain open. The
[walkthrough](virtual-swath-walkthrough.md) and
[notebook](../notebooks/chunk-covers.ipynb) provide the visual explanation and
demonstration.
