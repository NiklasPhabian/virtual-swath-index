# The `dggs_chunk_cover` convention (version 0.2)

`dggs_chunk_cover` describes per-chunk spatial covers stored as companion
arrays inside a Zarr hierarchy (in practice an Icechunk repository). A cover
is a sorted set of inclusive intervals on a Discrete Global Grid System
(DGGS) position curve that is intended to contain every position observed in
a chunk. A reader intersects a query region, expressed in the same position
space, with the covers and fetches only chunks that can match. The data
arrays are never rewritten.

This document describes what the code in this repository writes and
validates. Where it says "refuses", the reader raises `ConventionError`;
readers never repair metadata.

## Layout

For each indexed data array, the array carries an attribute
`dggs_chunk_cover` whose value is the path of a *cover group*. The cover
group carries a `dggs_chunk_cover` attribute object (metadata below) and the
companion arrays. The Zarr root lists the convention in `zarr_conventions`
with `name: "dggs_chunk_cover"` and a `spec_url`; the entry is added once.

The data array's `shape` and `chunks` must equal `chunk_grid.shape` and
`chunk_grid.chunk_shape`, and the array's name must appear in the metadata's
`arrays` list; otherwise a reader refuses. Writing refuses before writing
anything if a listed array is missing, is not an array, or has a different
shape or chunking.

## Metadata

The cover group attribute `dggs_chunk_cover` has exactly these keys:

| key | meaning |
| --- | --- |
| `version` | the string `"0.2"`; any other value is refused |
| `dggs` | object with `name`, `refinement_level`, `position_encoding` |
| `chunk_grid` | `{"shape": [...], "chunk_shape": [...]}` of the data arrays |
| `geolocation` | exactly `{"lat": <name>, "lon": <name>}`, strings naming the coordinate arrays |
| `cover` | object with a string `strategy`; optional integer `level` and `dilation_level` |
| `arrays` | non-empty list of the data array names covered |

`dggs.refinement_level` must be `null`: covers are multi-resolution, so no
single refinement level applies. `dggs` and `cover` may carry extra keys; the top-level
object and `chunk_grid` reject unknown keys, and `geolocation` must name
exactly `lat` and `lon`. Shapes and chunk shapes are positive integers
of equal rank.

The only cover strategy the builder produces is `hull` (see
[Conservative covers](#conservative-covers)); readers do not interpret
`strategy` beyond requiring a string.

## Positions and spans

A cover is an `(n, 2)` `uint64` array of inclusive `[lo, hi]` position
spans. A *canonical* span set satisfies `lo <= hi`, is sorted by `lo`, and is
disjoint and non-adjacent (`lo[i] > hi[i-1] + 1`). Adjacent or overlapping
input is merged by the builder; stored arrays that are not canonical are
refused. A chunk with no valid samples has an empty `(0, 2)` cover.

Two span sets intersect when any span of one shares at least one position
with a span of the other; inclusivity means `[3, 5]` and `[5, 9]`
intersect.

## Companion arrays

All arrays live in the cover group with the dtypes below; a different stored
dtype is refused rather than coerced.

| array | dtype / shape | content |
| --- | --- | --- |
| `offsets` | `int64`, `(n_chunks + 1,)` | CSR row pointer into `ranges` |
| `ranges` | `uint64`, `(m, 2)` | concatenated canonical per-chunk covers |
| `extent` | `uint64`, `(e, 2)` | canonical union of every chunk cover |
| `block_offsets` | `int64`, `(n_blocks + 1,)` | chunk index where each block starts |
| `block_extent_offsets` | `int64`, `(n_blocks + 1,)` | CSR row pointer into `block_extents` |
| `block_extents` | `uint64`, `(b, 2)` | concatenated canonical union of each block |
| `time_bounds_ns` | `int64`, `(n_chunks, 2)` | optional per-chunk time bounds |

### Chunk mapping

Chunks are numbered in C order over the chunk grid, whose size along each
axis is `ceil(shape / chunk_shape)`. Chunk `k` is row `k` of the CSR
structure: its cover is `ranges[offsets[k]:offsets[k+1]]`. The last chunk
along an axis may be ragged and is clipped to the array bounds.

The pixel-slice mapping of a chunk index is defined for data whose
latitude and longitude are the trailing two axes, and whose leading axes (if
any) all have size 1 and chunk size 1. Other layouts are refused when
mapping a chunk to pixels.

### CSR offsets

`offsets` must have `n_chunks + 1` entries, start at 0, end at
`len(ranges)`, and be non-decreasing. Every per-chunk slice must itself be a
canonical span set.

### Block extents

A *block* is a run of consecutive chunks, for example all chunks of one
source granule when granules are concatenated along axis 0. `block_offsets`
is strictly increasing from 0 to `n_chunks`. Each block's extent
`block_extents[block_extent_offsets[b]:block_extent_offsets[b+1]]` must
equal the canonical union of the covers of its chunks, and `extent` must
equal the union of all block extents. When no explicit block arrays are supplied, the
builder defaults to a single block spanning all chunks; this is a default,
not a rule readers enforce or a record of provenance. A query first tests `extent`, then each block's
extent, and only then the covers of the chunks in blocks that survive; this
changes cost, not the result.

Concatenation along axis 0 requires parts with equal scheme, chunk shape,
trailing array shape, geolocation names, cover object and array list, and
only the last part may have a ragged leading chunk.

### Optional time bounds

`time_bounds_ns` gives, per chunk in C order, an inclusive
`[earliest, latest]` UTC observation time in nanoseconds since
1970-01-01T00:00:00Z. A chunk with no valid observations is the sentinel
`[int64 max, int64 min]`. When present, a reader requires `int64` dtype,
shape `(n_chunks, 2)`, and no inverted interval other than the sentinel.
Arrays written by the demo builder also record `units`, `source` and
`no_observations` attributes; readers do not require them. The array is not
part of the spatial cover and does not affect `extent`.

## Position encodings

`dggs.name` selects the scheme and fixes `dggs.position_encoding`; a
mismatch is refused.

| `dggs.name` | `position_encoding` | positions |
| --- | --- | --- |
| `stare` | `sid_span_v1` | STARE spatial index values, spans taken over the curve |
| `s2` | `leaf_range_v1` | S2 leaf-cell id ranges |

A region query must be in the same scheme as the covers; otherwise
`intersecting` refuses.

## Reader validation

On open, a reader refuses when: the array has no pointer, or the pointer is
dangling or not a group; the group lacks the attribute; the metadata is
malformed, of another version, or does not list the array; shape or chunks
differ from the data array; a companion array is missing, is a group, or has
the wrong dtype, rank or shape; offsets are not a valid row pointer; spans
are not canonical; block structure or extents do not match the chunk covers;
`extent` is not the union of block extents; or `time_bounds_ns` is invalid.

## Conservative covers

The convention is intended to produce a *superset*: a chunk containing a
sample inside the query region must be selected. Extra chunks are
over-fetch; a missed chunk is a defect. The guarantee holds only under the
builder's assumptions, which are not checked by the reader.

The `hull` strategy takes, per chunk, the boundary samples (or all valid
samples when any boundary sample is invalid), forms their spherical convex
hull on a tangent plane, dilates it by twice the circumradius bound of a
cell at `dilation_level`, and covers the ring at `level`. It assumes that
the chunk's geolocation is a continuous image of its pixel rectangle, that
its samples fit in one hemisphere (otherwise the build refuses), and that a
pixel's footprint extends no further than the dilation from its centre.
Observations whose true footprint exceeds that margin are not guaranteed to
be covered. Boundary sampling is exact only when the chunk interior lies
inside the hull of its boundary. Whisk-broom sensors such as MODIS break
strict continuity where scans overlap at the swath edge; the test suite
checks that every pixel of such a simulated swath stays inside its chunk
cover, but stronger fold-over than the dilation margin is not guaranteed.

## Current limitations

- Only the `stare` backend is implemented, and it requires the `ruststare`
  bindings. The `s2` name and its encoding are reserved by this convention;
  there is no S2 backend yet.
- `refinement_level` must be `null`.
- Only the `hull` strategy is produced by the builder.
- Per-chunk pixel mapping requires latitude and longitude as the trailing two
  axes with singleton leading axes.
- Time bounds are written by the MODIS-Aqua L2P collection builder only;
  the generic writer does not create them.
- The convention indexes where and when chunks have observations. It does
  not describe exact-polygon membership of individual pixels.
