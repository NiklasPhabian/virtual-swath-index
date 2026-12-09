"""Demo step 3: region query with over-fetch measurement and a brute-force zero-false-negative check."""

from __future__ import annotations

import math
import time
import numbers
import datetime as dt
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import zarr

from .convention import POSITION_ENCODINGS, ChunkCoverMeta, ConventionError, validate_chunk_time_bounds
from .covers import ChunkCovers
from .query import fetched_bytes, fill_values, pixels_in_region, read_geolocation
from .schemes import Scheme
from ._time import validate_unpacked_time_offsets


_NO_OBSERVATIONS = (np.iinfo(np.int64).max, np.iinfo(np.int64).min)
ARR = "sea_surface_temperature"


@dataclass(frozen=True)
class CollectionQueryResult:
    """Flat observations selected from a virtual collection snapshot."""

    producer_granule_id: np.ndarray
    source_i: np.ndarray
    source_j: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    observation_time_ns: np.ndarray
    sea_surface_temperature: np.ndarray
    sst_raw: np.ndarray
    sst_dtime_ns: np.ndarray
    quality_level: np.ndarray | None
    granule_ids: tuple[str, ...]
    n_granules_considered: int
    n_chunks_total: int
    n_chunks_selected: int
    stored_bytes_by_array: dict[str, int]
    decoded_overfetch: float
    query_seconds: float
    chunk_masks: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_observations(self) -> int:
        return int(self.sea_surface_temperature.size)

    @property
    def n_granules_selected(self) -> int:
        return len(self.granule_ids)

    @property
    def observations(self) -> dict[str, np.ndarray]:
        result = {
            "producer_granule_id": self.producer_granule_id,
            "source_i": self.source_i,
            "source_j": self.source_j,
            "lat": self.lat,
            "lon": self.lon,
            "observation_time_ns": self.observation_time_ns,
            "sea_surface_temperature": self.sea_surface_temperature,
            "sst_raw": self.sst_raw,
            "sst_dtime_ns": self.sst_dtime_ns,
        }
        if self.quality_level is not None:
            result["quality_level"] = self.quality_level
        return result

def _time_ns(value: object) -> int:
    if value is None:
        raise ConventionError("time bound cannot be None")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, str):
        fraction = re.search(r"[T ]\d{2}:\d{2}:\d{2}[.,](\d+)", value)
        extra_ns = int((fraction.group(1)[6:9] if fraction else "").ljust(3, "0"))
        try:
            value = dt.datetime.fromisoformat(value)
        except ValueError as exc:
            raise ConventionError(f"invalid ISO time bound {value!r}") from exc
    else:
        extra_ns = 0
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(dt.timezone.utc).replace(tzinfo=None)
        delta = value - dt.datetime(1970, 1, 1)
        result = ((delta.days * 86400 + delta.seconds) * 1_000_000_000
                  + delta.microseconds * 1000 + extra_ns)
        limits = np.iinfo(np.int64)
        if result <= limits.min or result > limits.max:
            raise ConventionError("time bound exceeds nanosecond range")
        return result
    if isinstance(value, dt.date):
        value = np.datetime64(value)
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ConventionError("time bound is missing")
        ns = value.astype("datetime64[ns]")
        return int(ns.astype(np.int64))
    raise ConventionError(f"time bound {value!r} must be a datetime, ISO string or integer nanoseconds")


def _validate_collection_layout(group: zarr.Group, granule_id: str, array_name: str) -> tuple[zarr.Array, zarr.Array, zarr.Array, zarr.Array]:
    names = (array_name, "sst_dtime", "lat", "lon")
    missing = [name for name in names if name not in group]
    if missing:
        raise ConventionError(
            f"collection granule {granule_id!r} is missing required query arrays: {', '.join(missing)}"
        )
    data = group[array_name]
    dtime = group["sst_dtime"]
    lat = group["lat"]
    lon = group["lon"]
    if data.ndim != 3 or data.shape[0] != 1:
        raise ConventionError(
            f"collection granule {granule_id!r} array {array_name!r} must have one leading time axis"
        )
    spatial_shape = data.shape[-2:]
    spatial_chunks = data.chunks[-2:]
    if dtime.shape != data.shape or dtime.chunks != data.chunks:
        raise ConventionError(
            f"collection granule {granule_id!r} sst_dtime shape/chunks differ from {array_name!r}"
        )
    for name, coordinate in (("lat", lat), ("lon", lon)):
        if coordinate.shape != spatial_shape or coordinate.chunks != spatial_chunks:
            raise ConventionError(
                f"collection granule {granule_id!r} {name} shape/chunks differ from the SST spatial grid"
            )
    if "quality_level" in group:
        quality = group["quality_level"]
        if quality.shape != data.shape or quality.chunks != data.chunks:
            raise ConventionError(
                f"collection granule {granule_id!r} quality_level shape/chunks differ from {array_name!r}"
            )
    return data, dtime, lat, lon


def _offsets_to_ns(raw: np.ndarray) -> np.ndarray:
    values = np.asarray(raw)
    if values.dtype.kind not in "iuf":
        raise ConventionError("observation-time offsets must be numeric")
    with np.errstate(over="ignore"):
        converted = np.rint(values.astype(np.float64) * 1_000_000_000)
    limits = np.iinfo(np.int64)
    if not np.isfinite(converted).all():
        raise ConventionError("observation-time offsets contain invalid nanosecond values")
    if np.any(converted < limits.min) or np.any(converted >= 2**63):
        raise ConventionError("observation-time offsets exceed nanosecond range")
    return converted.astype(np.int64)


def _observation_times_ns(reference_ns: int, offsets_ns: np.ndarray) -> np.ndarray:
    limits = np.iinfo(np.int64)
    values = np.asarray(offsets_ns, dtype=np.int64)
    if (reference_ns < limits.min or reference_ns > limits.max
            or (reference_ns >= 0 and np.any(values > limits.max - reference_ns))
            or (reference_ns < 0 and np.any(values < limits.min - reference_ns))):
        raise ConventionError("observation times exceed nanosecond range")
    return values + np.int64(reference_ns)


def _decode_sst(array: zarr.Array, raw: np.ndarray) -> np.ndarray:
    out = raw.astype(np.float64, copy=True)
    scale = array.attrs.get("scale_factor", 1.0)
    offset = array.attrs.get("add_offset", 0.0)
    if not isinstance(scale, numbers.Real) or isinstance(scale, bool):
        raise ConventionError(f"{array.path!r} scale_factor must be numeric")
    if not isinstance(offset, numbers.Real) or isinstance(offset, bool):
        raise ConventionError(f"{array.path!r} add_offset must be numeric")
    return out * float(scale) + float(offset)


def _valid_range(array: zarr.Array) -> tuple[float, float] | None:
    if "valid_range" not in array.attrs:
        return None
    values = np.asarray(array.attrs["valid_range"])
    if values.shape != (2,) or values.dtype.kind not in "iuf":
        raise ConventionError(f"{array.path!r} valid_range must contain two numeric values")
    return float(values[0]), float(values[1])


def _closed_interval_overlaps(low: int, high: int, start_ns: int | None, end_ns: int | None) -> bool:
    if low > high:
        return False
    if start_ns is not None and high < start_ns:
        return False
    if end_ns is not None and low > end_ns:
        return False
    return True


@dataclass(frozen=True)
class QueryChunk:
    """One selected source chunk; `size` is its flattened sample count."""

    granule_id: str
    group_path: str
    chunk_index: int
    full_slice: tuple[slice, ...]
    spatial_slice: tuple[slice, slice]
    size: int
    reference_ns: int


@dataclass(frozen=True)
class QueryPlan:
    """Metadata-only chunk selection shared by the eager and lazy collection queries."""

    region: np.ndarray
    region_level: int
    start_ns: int | None
    end_ns: int | None
    array: str
    chunks: tuple[QueryChunk, ...]
    chunk_masks: dict[str, np.ndarray]
    has_quality: bool | None
    n_granules_considered: int
    n_chunks_total: int


@dataclass(frozen=True)
class ChunkData:
    """Same-shaped arrays for one source chunk; `matches` is the shared query predicate."""

    granule_id: np.ndarray
    source_i: np.ndarray
    source_j: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    observation_time_ns: np.ndarray
    observation_time: np.ndarray
    sst_raw: np.ndarray
    sst: np.ndarray
    sst_dtime_ns: np.ndarray
    quality_level: np.ndarray | None
    matches: np.ndarray


def _open_collection_index(root: zarr.Group, scheme: Scheme):
    """Validate the collection index group's version and spatial summary."""
    if not isinstance(root, zarr.Group):
        raise ConventionError("collection root must be a zarr group")
    try:
        index = root["collection/index"]
    except KeyError as exc:
        raise ConventionError("collection index not found") from exc
    if index.attrs.get("version") != "2":
        raise ConventionError("collection index version must be '2'")
    spatial = index.attrs.get("spatial_summary")
    if not isinstance(spatial, dict) or spatial.get("scheme") != scheme.name:
        raise ConventionError("collection spatial scheme differs from the requested scheme")
    if spatial.get("position_encoding") != POSITION_ENCODINGS.get(scheme.name):
        raise ConventionError("collection spatial position_encoding differs from the requested scheme")
    for key in ("level", "dilation_level"):
        if key in spatial and (not isinstance(spatial[key], int) or isinstance(spatial[key], bool)
                               or not 0 <= spatial[key] <= scheme.max_level):
            raise ConventionError(f"collection spatial {key} is invalid")
    return index


def _read_index_columns(index):
    ids = np.asarray(index["granule_id"][:]).astype(str)
    paths = np.asarray(index["group_path"][:]).astype(str)
    bounds = np.asarray(index["granule_observation_time_bounds_ns"][:])
    if ids.ndim != 1 or paths.ndim != 1:
        raise ConventionError("collection index granule_id and group_path must be one-dimensional")
    if ids.shape != paths.shape or bounds.shape != (ids.size, 2):
        raise ConventionError("collection index granule columns have inconsistent shapes")
    try:
        validate_chunk_time_bounds(bounds, ids.size)
    except ConventionError as exc:
        raise ConventionError(f"collection index granule_observation_time_bounds_ns is invalid: {exc}") from exc
    if np.unique(ids).size != ids.size:
        raise ConventionError("collection index contains duplicate granule IDs")
    for name in ("granule_spans", "granule_span_offsets"):
        if name not in index:
            raise ConventionError(f"collection index {name} is missing")
    return ids, paths, bounds


def _check_span_layout(flat_spans, offsets, n_granules: int) -> None:
    """Check shape, dtype and offsets of the span arrays; `flat_spans` may be any array-like with those attributes."""
    if flat_spans.dtype != np.uint64 or flat_spans.ndim != 2 or flat_spans.shape[1] != 2:
        raise ConventionError("collection index granule_spans is invalid")
    if (offsets.dtype != np.int64 or offsets.shape != (n_granules + 1,)
            or offsets[0] != 0 or offsets[-1] != flat_spans.shape[0]
            or np.any(offsets[1:] < offsets[:-1])):
        raise ConventionError("collection index granule_span_offsets is invalid")


class _SpanRowReader:
    """Reads span rows through a cache of one physical chunk, so ascending requests load each chunk once."""

    def __init__(self, array):
        self._array = array
        self._rows_per_chunk = array.chunks[0]
        self._cached_index = None
        self._cached = None

    def rows(self, start: int, stop: int) -> np.ndarray:
        if stop <= start:
            return np.empty((0, 2), dtype=np.uint64)
        size = self._rows_per_chunk
        parts = []
        for chunk in range(start // size, (stop - 1) // size + 1):
            if chunk != self._cached_index:
                self._cached = np.asarray(self._array[chunk * size:(chunk + 1) * size])
                self._cached_index = chunk
            low = max(start, chunk * size) - chunk * size
            high = min(stop, (chunk + 1) * size) - chunk * size
            parts.append(self._cached[low:high])
        return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _read_collection_index(index):
    """Strictly validate and fully read the columns and spans of an index group from `_open_collection_index`."""
    ids, paths, bounds = _read_index_columns(index)
    from . import spans

    flat_spans = np.asarray(index["granule_spans"][:])
    offsets = np.asarray(index["granule_span_offsets"][:])
    _check_span_layout(flat_spans, offsets, ids.size)
    for i in range(ids.size):
        try:
            spans.validate(flat_spans[offsets[i]:offsets[i + 1]])
        except spans.SpansError as exc:
            raise ConventionError(f"collection index granule_spans is invalid for granule {i}") from exc
    return index, ids, paths, bounds, flat_spans, offsets


def _plan_collection_query(
    root: zarr.Group,
    region_lat,
    region_lon,
    *,
    start=None,
    end=None,
    scheme: Scheme,
    region_level: int,
    array: str = ARR,
    quality_filter: object | None = None,  # only its presence is checked against quality availability
    validated_snapshot=None,
) -> QueryPlan:
    """Validate collection metadata and select chunks without reading source observations.

    A `validated_snapshot` handle (see `_validated_snapshot`) opts into reading only the span slices of
    time-candidate granules; the caller thereby trusts the snapshot's storage to be immutable.
    """
    if validated_snapshot is not None:
        from ._validated_snapshot import require_validated_snapshot

        require_validated_snapshot(validated_snapshot, root, scheme)
    index = _open_collection_index(root, scheme)
    spatial = index.attrs["spatial_summary"]

    start_ns = _time_ns(start) if start is not None else None
    end_ns = _time_ns(end) if end is not None else None
    if start_ns is not None and end_ns is not None and start_ns > end_ns:
        raise ConventionError("query start is after query end")
    region = scheme.query_cover(
        np.asarray(region_lat, dtype=np.float64),
        np.asarray(region_lon, dtype=np.float64),
        region_level,
    )
    from . import spans

    if validated_snapshot is None:
        _, ids, paths, bounds, flat_spans, offsets = _read_collection_index(index)
        granule_span_rows = lambda i: flat_spans[offsets[i]:offsets[i + 1]]  # noqa: E731
    else:
        ids, paths, bounds = _read_index_columns(index)
        span_array = index["granule_spans"]
        span_reader = _SpanRowReader(span_array)
        offsets = np.asarray(index["granule_span_offsets"][:])
        _check_span_layout(span_array, offsets, ids.size)

        def granule_span_rows(i):
            rows = span_reader.rows(int(offsets[i]), int(offsets[i + 1]))
            try:
                spans.validate(rows)
            except spans.SpansError as exc:
                raise ConventionError(f"collection index granule_spans is invalid for granule {i}") from exc
            return rows

    candidate = np.zeros(ids.size, dtype=bool)
    for i, (low, high) in enumerate(bounds):
        candidate[i] = _closed_interval_overlaps(int(low), int(high), start_ns, end_ns)

    for i in np.flatnonzero(candidate):
        granule_spans = granule_span_rows(i)
        if granule_spans.size and not spans.intersects_canonical(granule_spans, region):
            candidate[i] = False

    for i in np.flatnonzero(candidate):
        path = paths[i]
        try:
            group = root[str(path)]
            dtime = group["sst_dtime"]
        except KeyError as exc:
            raise ConventionError(f"collection granule {str(path)!r} is missing sst_dtime") from exc
        validate_unpacked_time_offsets(dtime.attrs)
        if "level" in spatial or "dilation_level" in spatial:
            try:
                cover_path = group[array].attrs["dggs_chunk_cover"]
                meta = ChunkCoverMeta.from_attrs(group[cover_path].attrs["dggs_chunk_cover"])
            except KeyError as exc:
                raise ConventionError(f"collection granule {str(path)!r} has missing cover metadata") from exc
            for key in ("level", "dilation_level"):
                if key in spatial and meta.cover.get(key) != spatial[key]:
                    raise ConventionError(f"collection spatial {key} differs from granule {str(path)!r}")

    considered = int(candidate.sum())
    chunks = []
    chunk_masks = {}
    chunk_total = 0
    quality_seen = None

    for granule_index in np.flatnonzero(candidate):
        granule_id = str(ids[granule_index])
        group_path = str(paths[granule_index])
        try:
            group = root[group_path]
        except KeyError as exc:
            raise ConventionError(f"collection granule group {group_path!r} is missing") from exc
        if array not in group:
            raise ConventionError(f"collection granule {granule_id!r} is missing array {array!r}")
        if "sst_dtime" not in group or "lat" not in group or "lon" not in group:
            raise ConventionError(f"collection granule {granule_id!r} is missing required query arrays")
        try:
            covers = ChunkCovers.open(group, array)
        except Exception as exc:
            raise ConventionError(f"collection granule {granule_id!r} has invalid chunk covers") from exc
        chunk_total += covers.meta.n_chunks()

        spatial_mask = covers.intersecting(region, scheme)
        try:
            time_bounds = np.asarray(group["dggs_chunk_covers/g0/time_bounds_ns"][:], dtype=np.int64)
        except KeyError as exc:
            raise ConventionError(
                f"collection granule {granule_id!r} is missing chunk observation-time bounds"
            ) from exc
        if time_bounds.shape != (covers.meta.n_chunks(), 2):
            raise ConventionError(f"collection granule {granule_id!r} chunk time bounds have an invalid shape")

        chunk_mask = spatial_mask.ravel().copy()
        for k in range(covers.meta.n_chunks()):
            chunk_mask[k] &= _closed_interval_overlaps(
                int(time_bounds[k, 0]), int(time_bounds[k, 1]), start_ns, end_ns
            )
        chunk_masks[granule_id] = chunk_mask.reshape(covers.meta.chunks_per_axis())
        if not chunk_mask.any():
            continue

        _validate_collection_layout(group, granule_id, array)
        reference_ns = int(group.attrs["reference_time_ns"])

        has_quality = "quality_level" in group
        if quality_filter is not None and not has_quality:
            raise ConventionError(f"collection granule {granule_id!r} lacks quality_level for the quality filter")
        if quality_seen is not None and quality_seen != has_quality:
            raise ConventionError("selected collection granules have inconsistent quality_level availability")
        quality_seen = has_quality

        for k in np.flatnonzero(chunk_mask):
            spatial_sl = covers.meta.chunk_slice(int(k))
            chunks.append(QueryChunk(
                granule_id=granule_id,
                group_path=group_path,
                chunk_index=int(k),
                full_slice=covers.meta.full_chunk_slice(int(k)),
                spatial_slice=spatial_sl,
                size=(spatial_sl[0].stop - spatial_sl[0].start) * (spatial_sl[1].stop - spatial_sl[1].start),
                reference_ns=reference_ns,
            ))

    return QueryPlan(
        region=region,
        region_level=region_level,
        start_ns=start_ns,
        end_ns=end_ns,
        array=array,
        chunks=tuple(chunks),
        chunk_masks=chunk_masks,
        has_quality=quality_seen,
        n_granules_considered=considered,
        n_chunks_total=chunk_total,
    )


def _read_query_chunk(
    root: zarr.Group,
    plan: QueryPlan,
    chunk: QueryChunk,
    *,
    scheme: Scheme,
    pixel_level: int,
    decode: bool = False,
    filter_valid_range: bool = False,
    quality_filter: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
) -> ChunkData:
    """Read one planned chunk and apply the query predicates to every position in it."""
    group = root[chunk.group_path]
    sst_arr, dtime_arr, lat_arr, lon_arr = _validate_collection_layout(group, chunk.granule_id, plan.array)
    valid_sst_range = _valid_range(sst_arr) if filter_valid_range else None
    sst_fill = set(fill_values(sst_arr))
    dtime_fill = set(fill_values(dtime_arr))
    quality_arr = group["quality_level"] if "quality_level" in group else None
    sl = chunk.full_slice
    spatial_sl = chunk.spatial_slice
    level = max(pixel_level, plan.region_level)

    lat = read_geolocation(lat_arr, spatial_sl)
    lon = read_geolocation(lon_arr, spatial_sl)
    raw = np.asarray(sst_arr[sl]).reshape(lat.shape)
    dtime_raw = np.asarray(dtime_arr[sl]).reshape(lat.shape)
    keep = pixels_in_region(lat, lon, plan.region, scheme=scheme, level=level)

    dtime_valid = np.isfinite(dtime_raw)
    for fill in dtime_fill:
        dtime_valid &= dtime_raw != fill
    time_valid = dtime_valid.copy()

    dtime_ns = np.zeros(dtime_raw.shape, dtype=np.int64)
    if dtime_valid.any():
        dtime_ns[dtime_valid] = _offsets_to_ns(dtime_raw[dtime_valid])
    observation_times = _observation_times_ns(chunk.reference_ns, dtime_ns)
    if plan.start_ns is not None:
        dtime_valid &= observation_times >= plan.start_ns
    if plan.end_ns is not None:
        dtime_valid &= observation_times <= plan.end_ns

    sst_valid = np.isfinite(raw)
    for fill in sst_fill:
        sst_valid &= raw != fill
    keep &= sst_valid & dtime_valid

    if valid_sst_range is not None:
        keep &= (raw >= valid_sst_range[0]) & (raw <= valid_sst_range[1])

    quality = None
    if quality_arr is not None:
        quality = np.asarray(quality_arr[sl]).reshape(lat.shape)
        if quality_filter is not None:
            if callable(quality_filter):
                quality_keep = np.asarray(quality_filter(quality), dtype=bool)
            elif isinstance(quality_filter, np.ndarray):
                quality_keep = np.isin(quality, quality_filter)
            else:
                quality_keep = quality == quality_filter
            keep &= quality_keep

    # Read-only broadcast views: provenance costs O(rows + cols), not O(samples).
    si = np.broadcast_to(np.arange(lat.shape[0], dtype=np.int64)[:, None] + spatial_sl[0].start, lat.shape)
    sj = np.broadcast_to(np.arange(lat.shape[1], dtype=np.int64)[None, :] + spatial_sl[1].start, lat.shape)
    raw_values = raw.astype(np.float64)
    sst = raw_values
    if keep.any():
        if (si[keep].min() < 0 or sj[keep].min() < 0
                or si[keep].max() >= lat_arr.shape[0] or sj[keep].max() >= lon_arr.shape[1]):
            raise ConventionError(f"collection granule {chunk.granule_id!r} has inconsistent source pixel indices")
        # Decoding is skipped for chunks without matches, as in the eager query.
        if decode:
            sst = _decode_sst(sst_arr, raw_values)
    observation_time = observation_times.astype("datetime64[ns]")
    observation_time[~time_valid] = np.datetime64("NaT", "ns")
    return ChunkData(
        granule_id=np.broadcast_to(np.asarray(chunk.granule_id), lat.shape),
        source_i=si,
        source_j=sj,
        lat=lat,
        lon=lon,
        observation_time_ns=observation_times,
        observation_time=observation_time,
        sst_raw=raw_values,
        sst=sst,
        sst_dtime_ns=dtime_ns,
        quality_level=quality,
        matches=keep,
    )


def _exactly_representable(source: np.dtype, target: np.dtype) -> bool:
    if source == target or target.kind == "O":
        return True
    if source.kind in "iu" and target.kind in "iu":
        source_info, target_info = np.iinfo(source), np.iinfo(target)
        return target_info.min <= source_info.min and source_info.max <= target_info.max
    if source.kind in "iu" and target.kind == "f":
        limit = 2 ** (np.finfo(target).nmant + 1)
        info = np.iinfo(source)
        return -limit <= info.min and info.max <= limit
    return source.kind == "f" and target.kind == "f" and np.finfo(source).nmant <= np.finfo(target).nmant


def _concat_quality(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate without value loss: object-backed native scalars when the common dtype is inexact."""
    common = np.result_type(*parts)
    if all(_exactly_representable(part.dtype, common) for part in parts):
        return np.concatenate(parts)
    return np.concatenate([part.astype(object) for part in parts])


def run_collection_query(
    root: zarr.Group,
    region_lat,
    region_lon,
    *,
    start=None,
    end=None,
    scheme: Scheme,
    region_level: int,
    pixel_level: int,
    array: str = ARR,
    decode: bool = False,
    filter_valid_range: bool = False,
    quality_filter: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
    validated_snapshot=None,
) -> CollectionQueryResult:
    """Query an indexed collection and return a flat provenance-preserving observation table."""
    t0 = time.perf_counter()
    plan = _plan_collection_query(
        root, region_lat, region_lon, start=start, end=end,
        scheme=scheme, region_level=region_level, array=array, quality_filter=quality_filter,
        validated_snapshot=validated_snapshot,
    )
    granule_ids = []
    parts = {name: [] for name in ("granule_id", "source_i", "source_j", "lat", "lon", "time", "sst", "sst_raw",
                                   "dtime", "quality")}
    stored_bytes_by_array = {array: 0, "sst_dtime": 0, "lat": 0, "lon": 0}
    decoded_bytes = 0
    kept_bytes = 0
    counted = set()
    for chunk in plan.chunks:
        group = root[chunk.group_path]
        read_arrays = {array: group[array], "sst_dtime": group["sst_dtime"], "lat": group["lat"], "lon": group["lon"]}
        if "quality_level" in group:
            read_arrays["quality_level"] = group["quality_level"]
        if chunk.granule_id not in counted:
            counted.add(chunk.granule_id)
            chunk_mask = plan.chunk_masks[chunk.granule_id].ravel()
            for name, source in read_arrays.items():
                mask = chunk_mask.reshape(source.cdata_shape)
                stored_bytes_by_array[name] = stored_bytes_by_array.get(name, 0) + fetched_bytes(source, mask)
        bytes_per_pixel = sum(source.dtype.itemsize for source in read_arrays.values())
        data = _read_query_chunk(
            root, plan, chunk, scheme=scheme, pixel_level=pixel_level, decode=decode,
            filter_valid_range=filter_valid_range, quality_filter=quality_filter,
        )
        decoded_bytes += chunk.size * bytes_per_pixel
        keep = data.matches
        if not keep.any():
            continue
        kept_bytes += int(keep.sum()) * bytes_per_pixel
        parts["granule_id"].append(data.granule_id[keep])
        parts["source_i"].append(data.source_i[keep])
        parts["source_j"].append(data.source_j[keep])
        parts["lat"].append(data.lat[keep])
        parts["lon"].append(data.lon[keep])
        parts["time"].append(data.observation_time_ns[keep])
        parts["sst_raw"].append(data.sst_raw[keep])
        parts["sst"].append(data.sst[keep])
        parts["dtime"].append(data.sst_dtime_ns[keep])
        if data.quality_level is not None:
            parts["quality"].append(data.quality_level[keep])
        granule_ids.append(chunk.granule_id)

    unique_ids = tuple(dict.fromkeys(granule_ids))
    seconds = time.perf_counter() - t0
    def combine(name, dtype):
        values = parts[name]
        return np.concatenate(values).astype(dtype, copy=False) if values else np.empty(0, dtype=dtype)

    quality = _concat_quality(parts["quality"]) if parts["quality"] else (np.empty(0) if plan.has_quality else None)
    return CollectionQueryResult(
        producer_granule_id=combine("granule_id", str),
        source_i=combine("source_i", np.int64),
        source_j=combine("source_j", np.int64),
        lat=combine("lat", np.float64),
        lon=combine("lon", np.float64),
        observation_time_ns=combine("time", np.int64),
        sea_surface_temperature=combine("sst", np.float64),
        sst_raw=combine("sst_raw", np.float64),
        sst_dtime_ns=combine("dtime", np.int64),
        quality_level=quality,
        granule_ids=unique_ids,
        n_granules_considered=plan.n_granules_considered,
        n_chunks_total=plan.n_chunks_total,
        n_chunks_selected=len(plan.chunks),
        stored_bytes_by_array=stored_bytes_by_array,
        decoded_overfetch=decoded_bytes / kept_bytes if kept_bytes else math.inf,
        query_seconds=seconds,
        chunk_masks=plan.chunk_masks,
    )
