# Virtual swath walkthrough

How a region-and-time query over satellite swath files reads only the source
chunks that can contain matches, without rewriting the archive.

![World map of one day of MODIS-Aqua swath granules with a small query region off California](images/showcase-one-day.png)

*The problem. One day of one instrument is 331 granules; each has its own
latitude and longitude for every pixel. Which chunks hold observations of the
marked region?*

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
holes, and fitting in one hemisphere. Either ring orientation is accepted.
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

**One day, space only.** A one-day collection (331 granules, 1,324 chunks,
6.8 GB of stored chunks) was queried for a region off Santa Barbara,
California (lat 32 to 36, lon -124 to -119) with no time filter.

![The same world map with the three kept granules and their three kept chunks highlighted](images/showcase-selection.png)

- The spatial index kept 3 of 331 granules and 3 of 1,324 chunks, from
  metadata alone. NASA CMR's polygon search names the same three granules.
- The query returned 176,930 observations. An independent exact
  spherical-polygon oracle on the three candidate granules expected 174,429
  and found **zero misses**; 2,501 extras come from conservative cell
  coverage.
- The selected chunks are 14.6 MB of stored bytes, 0.2% of the day. 86% of
  that is latitude and longitude.

![Sea surface temperature of the returned observations for two passes](images/showcase-result.png)

![Bars comparing granules, chunks and bytes read with the day's total, and the composition of the bytes read](images/showcase-payoff.png)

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
**not** recomputed across all 331 sources, and the build took about 2.5 hours
by monotonic clock. A later live xarray query at the same region and time
returned the same 9,980 hits as the eager query; that checks two paths through
the same index, not the polygon.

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
bytes in the example above). A first experiment that stored one STARE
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
