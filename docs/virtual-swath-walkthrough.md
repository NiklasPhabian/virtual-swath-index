# Virtual swath walkthrough

How a region-and-time query over satellite swath files reads only the source
chunks that can contain matches, without rewriting the archive.

![World map of one day of MODIS-Aqua swath granules with a small query region off California](images/showcase-one-day.png)

*The problem. One day of one instrument is 331 granules; each has its own
latitude and longitude for every pixel. Which chunks hold observations of the
marked region?*

The answer comes in three layers, and the point of this prototype is the
middle one. A collection index drops granules whose time bounds or spatial
summary miss the query. Per-chunk covers then drop chunks inside the granules
that survive. STARE cells finally drop pixels inside the chunks that were
read. Pixel-level selection by STARE cell is not new (STAREPandas and the
STARE sidecar files do it); what is new is attaching a cover to each physical
chunk of an unchanged archive so that the middle layer exists at all.

## 1. The swath and granule problem

Swath data is stored as granules: files, each a few minutes of satellite
passes with its own latitude and longitude for every pixel. Array indices are
only storage addresses; granules do not share a rectangular grid, and equal
array shapes would not make two granules share a coordinate system. A
scientist asks for a place and a time, not for row 1,015 of file 17.

Answering that naively means opening many large files. Rewriting them into a
gridded or re-chunked copy duplicates the archive and defeats the point of
leaving it in place.

## 2. STARE in a minute

[STARE](https://github.com/SpatioTemporal/STARE) is a way to index locations
on Earth. Its spatial index divides the sphere into a hierarchy of
triangular cells, often called *trixels*. Each cell can be refined into
smaller cells: a higher level describes a finer area. A spatial identifier
(*SID*) identifies a location at a chosen level; it is not a file name or
byte address.

A *cover* describes an area using cells. For this project, RustSTARE's Python
bindings produce STARE covers, and the covers are represented as sorted,
inclusive ranges in an ordered **spatial position space**. Those range
endpoints are not file offsets. The query compares the region's ranges with
each chunk's ranges; a chunk with no spatial overlap can be skipped.

For example, imagine these made-up position ranges. They illustrate inclusive
interval comparisons, not actual STARE identifiers or a real query:

| Cover | Illustrative range | Compared with region |
| --- | --- | --- |
| Requested region | `[18, 25]` | — |
| Chunk A | `[10, 20]` | Overlaps at `[18, 20]`: keep as a candidate |
| Chunk B | `[30, 40]` | No overlap: reject spatially |

![Chunk covers of one granule, and a zoom showing the triangular cells of two chunk covers and of the region cover](images/showcase-chunk-covers.png)

*Real covers. Left: one granule and the covers of its four chunks. Right: the
cells of two chunk covers and of the region cover. The lower chunk's cover
overlaps the region's and is read; the upper chunk's cover stops short and is
skipped.*

An overlap does **not** mean every observation in the chunk is inside the
region. A cover deliberately includes extra space, and even a finer cover
cannot make part of a compressed physical chunk independently readable.
Finer cells can reduce spatial over-fetch but may require more cover
metadata. The builder's assumptions, including no fold-over inside a chunk,
matter when assessing whether a cover is conservative.

STARE also has a temporal index, but this demonstration uses STARE for
**space** and separate UTC time bounds for time selection. For more on STARE
cells and covers, see the [PySTARE spatial reference](https://pystare.readthedocs.io/en/latest/reference/spatial.html);
this project uses RustSTARE rather than PySTARE. Its backend and interval
operations are in [`stare.py`](../virtual_swath_index/schemes/stare.py) and
[`spans.py`](../virtual_swath_index/spans.py).

### The same mechanism with S2

STARE is the default and is used in the figures above. The experimental S2
backend uses a different hierarchy of spherical cells through the optional
`s2geometry` bindings. It maps each S2 cell to the inclusive range of its
leaf-cell IDs; the same interval comparison then selects candidate chunks.
The two schemes' IDs and ranges are not interchangeable. The store records
which scheme it uses, and a query with the other scheme is refused. S2 does
not import RustSTARE.

On one fixed three-granule MODIS query, both schemes kept the same 2 of 8
time-eligible chunks. A separate spherical-polygon check found 9,571 valid
pixel centres inside or on the boundary and neither scheme missed one.
STARE returned 9,980 observations and S2 10,746; extras are conservative
cell-edge matches. This is one query, not a ranking: equal level numbers
do not mean equal cell sizes. The
[evidence record](modis-query-evidence.md#stare-and-s2-one-three-granule-comparison)
gives timings, stored-byte counts, setup and limitations; the
[notebook](../notebooks/chunk-covers.ipynb) can repeat the comparison live.

## 3. Virtual references and companion covers

A virtual store keeps the archive unchanged. Its *virtual references* record,
for each chunk of each source array, which file and byte range to read. They
say **where the bytes are**; they carry no spatial meaning.

This project adds a separate *companion cover* per chunk: a sorted list of
spans of discrete global grid cells (STARE) that the chunk's pixels may touch,
plus conservative observation-time bounds. Covers say **where data may be**.
The covers are intended to be conservative: under the builder's assumptions,
including no fold-over inside a chunk, chunks with relevant observations should
not be left out. Extra chunks are over-fetch. Per-granule covers, references
and a collection index are published in one Icechunk commit. Readers refuse on
any metadata mismatch instead of repairing it.

## 4. Pruning and observation filtering

![Flow from source granules through virtual references and companion covers, region and time selection and pruning, to chosen chunks and filtered observations](images/virtual-swath-flow.svg)

*Schematic, not to scale. The chunk counts mirror the three-granule example
in section 5.*

A query supplies a simple spherical polygon with great-circle edges, no
holes, spanning less than 180 degrees (a continent is fine; STARE's cover
routine refuses a wider polygon). Either ring orientation is accepted.
It can also supply an inclusive UTC window. The query then:

1. rejects granules whose time bounds miss the window;
2. rejects chunks whose time bounds miss the window or whose covers share no
   cell span with the region;
3. fetches each surviving chunk whole from its original file;
4. filters pixels locally: drops fills, then keeps observations whose STARE
   cells overlap the region cover and whose own times fall in the window.

Steps 1 and 2 use only the small covers, never the data. Because chunks are
read whole, the result of step 3 includes extra pixels; step 4 removes them.
The remaining extras are those the DGGS cell footprint admits beyond the exact
polygon.

## 5. The measured MODIS examples

**A coastline across several granules, daytime only.** The one-day collection
(331 granules, 1,324 chunks, 6.8 GB of stored chunks) was queried for a
non-convex polygon along the west coast of North America from Baja California
to Vancouver Island, about 300 km wide with a notch in its offshore edge,
between 19:00 and 23:30 UTC.

![Per-granule chunk selection in array coordinates beside the returned observations on a map](images/showcase-coast.png)

- The collection index kept 4 of 331 granules by their time bounds and
  spatial summaries: the daytime passes at 20:35, 22:10, 22:15 and 22:20 UTC.
  NASA CMR's polygon search for the same ring and window names the same four.
- The chunk covers then kept 5 of those granules' 16 chunks: one chunk in
  each of three granules and two in the 22:15 granule. This is the layer a
  granule catalog cannot provide. The chunk read from the 20:35 granule
  contained no pixel inside the polygon; its cover touched the polygon, so it
  was read, which is conservative over-selection working as specified.
- The query returned 478,271 observations. An independent exact
  spherical-polygon oracle on the four candidate granules expected 473,817
  and found **zero misses**; 4,454 extras come from conservative cell
  coverage.
- The selected chunks are 24.4 MB of stored bytes, 0.4% of the day. 86% of
  that is latitude and longitude.
- All returned observations come from three consecutive granules of one
  pass (22:10 to 22:21 UTC), so the sea surface temperature field is
  continuous. A window that admitted the night passes as well would show the
  skin-temperature difference between passes hours apart where swaths meet.
  That difference belongs to the observations, not to the index; a query that
  returns each observation with its own time makes it visible rather than
  averaging it away.

**One rectangle, space only: the CMR cross-check.** The same collection was
queried for a rectangle off Santa Barbara, California (lat 32 to 36,
lon -124 to -119) with no time filter.

![The same world map with the three kept granules and their three kept chunks highlighted](images/showcase-selection.png)

- The spatial index kept 3 of 331 granules and 3 of their 12 chunks, from
  metadata alone. NASA CMR's polygon search names the same three granules, so
  at granule level the index and the catalog agree.
- The query returned 176,930 observations. The oracle on the three candidate
  granules expected 174,429 and found **zero misses**; 2,501 extras come from
  conservative cell coverage.
- The selected chunks are 14.6 MB of stored bytes, 0.2% of the day.

![Sea surface temperature of the returned observations for two passes](images/showcase-result.png)

![Bars comparing granules, chunks and bytes read with the day's total, and the composition of the bytes read](images/showcase-payoff.png)

**A non-convex bay in one swath.** A 14-vertex polygon along the Southern
California Bight with a notch in its offshore edge, no time filter, kept the
same 3 granules and 3 chunks as the rectangle and returned 63,023
observations, 61,435 expected by the oracle, zero missed. The polygon buys
nothing at chunk level here, because each granule has only four large chunks;
it shows the pixel layer following a coastline.

![Daytime sea surface temperature in the non-convex Bight polygon](images/showcase-coastline.png)

**Three granules, with a time window.** Three MODIS-Aqua L2P SST granules (00:00, 00:05 and 00:10 UTC, 2024-06-15)
were built into one store and queried for a small ocean region
(lat -38 to -34, lon 12.5 to 13.5) between 00:04 and 00:06 UTC.

- The time window excluded the third granule. In the two others, 2 of 8
  candidate chunks were selected.
- An independent exact spherical-polygon oracle found 9,571 observations and
  **zero misses**. The query returned 9,980, including 409 extras from
  conservative cell coverage.
- The selected stored chunks were about 10.3 MB across SST, time offset,
  latitude, longitude and quality arrays (stored lengths, not measured network
  transfer).

A separate 331-granule build of the full day reproduced the same selection
and returned 9,980 observations, choosing 2 of 331 granules. Its oracle was
**not** recomputed across all 331 sources. A later live xarray query at the
same region and time returned the same 9,980 hits as the eager query; that
checks two paths through the same index, not the polygon.

**Building the index.** The serial build took 23.6 s per granule, about 2.2
hours for the day, of which 21 s was waiting on NASA's servers and 6 s was
the convex hull of a chunk's pixels. Reading granules on 16 threads and
pre-filtering the hull candidates brought that to 1.8 s per granule, about
10 minutes for the day, with byte-identical covers. Details in the evidence
record's [build-time section](modis-query-evidence.md#build-time).

Timings are single, loosely controlled runs and say nothing about speed in
general. Exact query, reproduction commands, tables and limitations are in the
[MODIS query evidence record](modis-query-evidence.md). The
[chunk-covers notebook](../notebooks/chunk-covers.ipynb) walks through the
mechanism.

## 6. Where this comes from

Earlier STARE work answered the same question in two ways. *STARE sidecar
files* stored a STARE index for every pixel of a granule next to the granule,
together with a cover of the whole granule. *STARE-PODS* went further and
re-partitioned the observations themselves into shards named after STARE
cells, so that data from different instruments over the same place ended up
together. Both work, but the first needs a full-resolution companion file per
granule and the second needs a rewritten copy of the archive.

This prototype keeps the central idea, a hierarchical cover as the common
spatial language, and moves it to where virtual stores already operate: one
small cover per physical chunk, stored next to the byte references. Nothing
is copied. The price is coarser selection, a whole chunk at a time, and
latitude and longitude still have to be read to filter pixels (86% of the
bytes in the examples above). The hull cover also assumes a chunk is a
compact patch of swath: it refuses a chunk whose pixels span a hemisphere,
which rules out products that store an orbit or a long track in one chunk
(along-track lidar and radar, full-orbit files) until a cell-based cover
strategy exists. A first experiment that stored one STARE
identifier per pixel instead was not smaller than the coordinates (59.0 MB
against 52.7 MB for three granules), so that alone does not help. A more
compact encoding of the geolocation, such as tie points, is untested.

## 7. Future sketch: Hyrax and DMR++ (not implemented)

This section is a sketch, not a feature. NASA hosts DMR++ sidecars that
describe byte ranges inside granules; the demo reads these to build its
virtual references. One possible direction is for a data provider to publish
covers alongside such sidecars, so a service like Hyrax could prune chunks
before serving them. Whether a production service exposes suitable spatial
functions, and whether sidecars with covers would be accepted, is unverified.
No part of the measured example depends on it.
