"""Demo step 3: region query with over-fetch measurement and a brute-force zero-false-negative check."""

from __future__ import annotations

import math
import time
import numbers
import datetime as dt
import base64
import binascii
import struct
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import zarr

from ..convention import ConventionError
from ..covers import ChunkCovers
from ..query import fetched_bytes, pixels_in_region, read_chunks, read_geolocation
from ..schemes import Scheme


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
    false_negatives: int
    query_seconds: float
    false_negatives_verified: bool = False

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

    @property
    def sst_decoded(self) -> np.ndarray:
        return self.sea_surface_temperature

    def to_dict(self) -> dict[str, np.ndarray]:
        return dict(self.observations)


def _time_ns(value: object) -> int:
    if value is None:
        raise ConventionError("time bound cannot be None")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, (dt.datetime, dt.date)):
        value = np.datetime64(value)
    if isinstance(value, str):
        value = np.datetime64(value)
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ConventionError("time bound is missing")
        ns = value.astype("datetime64[ns]")
        return int(ns.astype(np.int64))
    raise ConventionError(f"time bound {value!r} must be a datetime, ISO string or integer nanoseconds")


def _fill_values(array: zarr.Array) -> list[object]:
    values = []
    for key in ("_FillValue", "missing_value"):
        if key not in array.attrs:
            continue
        fill = array.attrs[key]
        if isinstance(fill, str):
            try:
                fill = struct.unpack("<d", base64.b64decode(fill, validate=True))[0]
            except (binascii.Error, ValueError, struct.error) as exc:
                raise ConventionError(f"{array.path!r} has an invalid encoded {key}") from exc
        arr = np.asarray(fill)
        if arr.dtype.kind not in "iuf" or arr.dtype.kind == "b":
            raise ConventionError(f"{array.path!r} has a non-numeric {key}")
        values.extend(arr.ravel().tolist())
    return values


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


def _read_coordinate_chunk(array: zarr.Array, selection: tuple[slice, ...]) -> np.ndarray:
    values = np.asarray(array[selection], dtype=np.float64)
    valid = np.isfinite(values)
    for fill in _fill_values(array):
        valid &= values != fill
    values = values.copy()
    values[~valid] = np.nan
    return values


def _offsets_to_ns(raw: np.ndarray) -> np.ndarray:
    values = np.asarray(raw)
    if values.dtype.kind not in "iuf":
        raise ConventionError("observation-time offsets must be numeric")
    converted = np.rint(values.astype(np.float64) * 1_000_000_000)
    limits = np.iinfo(np.int64)
    if not np.isfinite(converted).all():
        raise ConventionError("observation-time offsets contain invalid nanosecond values")
    if np.any(converted < limits.min) or np.any(converted > limits.max):
        raise ConventionError("observation-time offsets exceed nanosecond range")
    return converted.astype(np.int64)


def _observation_times_ns(reference_ns: int, offsets_ns: np.ndarray) -> np.ndarray:
    limits = np.iinfo(np.int64)
    values = np.asarray(offsets_ns).ravel()
    converted = [reference_ns + int(value) for value in values]
    if any(value < limits.min or value > limits.max for value in converted):
        raise ConventionError("observation times exceed nanosecond range")
    result = np.asarray(converted, dtype=np.int64).reshape(offsets_ns.shape)
    return result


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


def run_collection_query(
    root: zarr.Group,
    region_lat,
    region_lon,
    *,
    start=None,
    end=None,
    start_ns=None,
    end_ns=None,
    scheme: Scheme,
    region_level: int,
    pixel_level: int,
    array: str = ARR,
    decode: bool = False,
    decode_sst: bool | None = None,
    filter_valid_range: bool = False,
    quality_filter: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
) -> CollectionQueryResult:
    """Query an indexed collection and return a flat provenance-preserving observation table."""
    t0 = time.perf_counter()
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

    if start_ns is None and start is not None:
        start_ns = _time_ns(start)
    elif start_ns is not None:
        start_ns = int(start_ns)
    if end_ns is None and end is not None:
        end_ns = _time_ns(end)
    elif end_ns is not None:
        end_ns = int(end_ns)
    if start_ns is not None and end_ns is not None and start_ns > end_ns:
        raise ConventionError("query start is after query end")
    if decode_sst is not None:
        decode = decode_sst

    region = scheme.region_cover(
        np.asarray(region_lat, dtype=np.float64),
        np.asarray(region_lon, dtype=np.float64),
        region_level,
    )
    ids = np.asarray(index["granule_id"][:]).astype(str)
    paths = np.asarray(index["group_path"][:]).astype(str)
    bounds = np.asarray(index["granule_observation_time_bounds_ns"][:], dtype=np.int64)
    if ids.shape != paths.shape or bounds.shape != (ids.size, 2):
        raise ConventionError("collection index granule columns have inconsistent shapes")

    candidate = np.zeros(ids.size, dtype=bool)
    for i, (low, high) in enumerate(bounds):
        candidate[i] = _closed_interval_overlaps(int(low), int(high), start_ns, end_ns)

    if "granule_spans" in index and "granule_span_offsets" in index:
        offsets = np.asarray(index["granule_span_offsets"][:], dtype=np.int64)
        if offsets.shape != (ids.size + 1,) or np.any(np.diff(offsets) < 0):
            raise ConventionError("collection index granule_span_offsets is invalid")
        for i in np.flatnonzero(candidate):
            granule_spans = np.asarray(index["granule_spans"][offsets[i]:offsets[i + 1]], dtype=np.uint64)
            if granule_spans.size:
                from .. import spans
                if not np.asarray(spans.intersects_canonical(spans.validate(granule_spans), region)).any():
                    candidate[i] = False

    considered = int(candidate.sum())
    granule_ids = []
    chunk_total = 0
    chunk_selected = 0
    false_negatives = 0
    out_producer = []
    out_i = []
    out_j = []
    out_lat = []
    out_lon = []
    out_time = []
    out_sst = []
    out_sst_raw = []
    out_dtime_ns = []
    out_quality = []
    quality_name = "quality_level"
    quality_is_present = False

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
        chunk_selected += int(chunk_mask.sum())
        if not chunk_mask.any():
            continue

        sst_arr, dtime_arr, lat_arr, lon_arr = _validate_collection_layout(group, granule_id, array)
        reference_ns = int(group.attrs["reference_time_ns"])

        valid_sst_range = _valid_range(sst_arr) if filter_valid_range else None
        sst_fill = set(_fill_values(sst_arr))
        dtime_fill = set(_fill_values(dtime_arr))
        has_quality = quality_name in group
        if has_quality:
            quality_is_present = True
        quality_arr = group[quality_name] if has_quality else None
        level = max(pixel_level, region_level)

        for k in np.flatnonzero(chunk_mask):
            sl = covers.meta.full_chunk_slice(int(k))
            spatial_sl = covers.meta.chunk_slice(int(k))
            lat = _read_coordinate_chunk(lat_arr, spatial_sl)
            lon = _read_coordinate_chunk(lon_arr, spatial_sl)
            raw = np.asarray(sst_arr[sl])
            dtime_raw = np.asarray(dtime_arr[sl])
            raw = raw.reshape(lat.shape)
            dtime_raw = dtime_raw.reshape(lat.shape)
            keep = pixels_in_region(lat, lon, region, scheme=scheme, level=level)

            dtime_valid = np.isfinite(dtime_raw)
            for fill in dtime_fill:
                dtime_valid &= dtime_raw != fill

            dtime_ns = np.zeros(dtime_raw.shape, dtype=np.int64)
            if dtime_valid.any():
                dtime_ns[dtime_valid] = _offsets_to_ns(dtime_raw[dtime_valid])
            if start_ns is not None:
                dtime_valid &= _observation_times_ns(reference_ns, dtime_ns) >= start_ns
            if end_ns is not None:
                dtime_valid &= _observation_times_ns(reference_ns, dtime_ns) <= end_ns

            sst_valid = np.isfinite(raw)
            for fill in sst_fill:
                sst_valid &= raw != fill
            keep &= sst_valid & dtime_valid

            if valid_sst_range is not None:
                keep &= (raw >= valid_sst_range[0]) & (raw <= valid_sst_range[1])

            quality = None
            if has_quality:
                quality = np.asarray(quality_arr[sl]).reshape(lat.shape)
                if quality_filter is not None:
                    if callable(quality_filter):
                        quality_keep = np.asarray(quality_filter(quality), dtype=bool)
                    elif isinstance(quality_filter, np.ndarray):
                        quality_keep = np.isin(quality, quality_filter)
                    else:
                        quality_keep = quality == quality_filter
                    keep &= quality_keep

            if not keep.any():
                continue

            ii, jj = np.where(keep)
            si = ii + spatial_sl[0].start
            sj = jj + spatial_sl[1].start
            if si.min() < 0 or sj.min() < 0 or si.max() >= lat_arr.shape[0] or sj.max() >= lon_arr.shape[1]:
                raise ConventionError(f"collection granule {granule_id!r} has inconsistent source pixel indices")
            raw_keep = raw[ii, jj].astype(np.float64)
            dtime_keep_ns = _observation_times_ns(reference_ns, dtime_ns[ii, jj])

            out_producer.extend([granule_id] * raw_keep.size)
            out_i.extend(si.tolist())
            out_j.extend(sj.tolist())
            out_lat.extend(lat[ii, jj].tolist())
            out_lon.extend(lon[ii, jj].tolist())
            out_time.extend(dtime_keep_ns.tolist())
            out_sst_raw.extend(raw_keep.tolist())
            decoded = _decode_sst(sst_arr, raw_keep) if decode else raw_keep
            out_sst.extend(decoded.tolist())
            dtime_keep_ns_only = dtime_ns[ii, jj]
            out_dtime_ns.extend(dtime_keep_ns_only.tolist())
            if has_quality:
                out_quality.extend(np.asarray(quality[ii, jj]).tolist())
            granule_ids.append(granule_id)

    unique_ids = tuple(dict.fromkeys(granule_ids))
    seconds = time.perf_counter() - t0
    n = len(out_sst)
    quality = np.asarray(out_quality) if quality_is_present else None
    return CollectionQueryResult(
        producer_granule_id=np.asarray(out_producer, dtype=str).reshape(n),
        source_i=np.asarray(out_i, dtype=np.int64),
        source_j=np.asarray(out_j, dtype=np.int64),
        lat=np.asarray(out_lat, dtype=np.float64),
        lon=np.asarray(out_lon, dtype=np.float64),
        observation_time_ns=np.asarray(out_time, dtype=np.int64),
        sea_surface_temperature=np.asarray(out_sst, dtype=np.float64).reshape(n),
        sst_raw=np.asarray(out_sst_raw, dtype=np.float64).reshape(n),
        sst_dtime_ns=np.asarray(out_dtime_ns, dtype=np.int64).reshape(n),
        quality_level=quality,
        granule_ids=unique_ids,
        n_granules_considered=considered,
        n_chunks_total=chunk_total,
        n_chunks_selected=chunk_selected,
        false_negatives=int(false_negatives),
        query_seconds=seconds,
    )


# Short, discoverable aliases for library callers.
query_collection = run_collection_query
CollectionQueryReport = CollectionQueryResult


@dataclass(frozen=True)
class QueryReport:
    n_chunks_total: int
    n_chunks_selected: int
    bytes_fetched: int
    bytes_kept: int
    bytes_decoded: int
    pixels_fetched: int
    pixels_kept: int
    false_negatives: int
    query_seconds: float

    @property
    def overfetch(self) -> float:
        """Decoded bytes of the selected data chunks over decoded bytes kept; stored bytes never enter the ratio."""
        return self.bytes_decoded / self.bytes_kept if self.bytes_kept else math.inf


def run_query(group: zarr.Group, array: str, region_lat, region_lon, *, scheme: Scheme, region_level: int,
              pixel_level: int) -> QueryReport:
    """Select chunks by cover, fetch only those, post-filter pixels; then check every in-region pixel was selected.

    The false-negative check reads the full geolocation (that is the brute force) and compares against the mask.
    """
    t0 = time.perf_counter()
    covers = ChunkCovers.open(group, array)
    meta = covers.meta
    region = scheme.region_cover(np.asarray(region_lat, dtype=np.float64), np.asarray(region_lon, dtype=np.float64),
                                 region_level)
    mask = covers.intersecting(region, scheme)
    lat_name, lon_name = meta.geolocation["lat"], meta.geolocation["lon"]
    data = read_chunks(group, meta, mask, (array, lat_name, lon_name))
    level = max(pixel_level, region_level)
    keep = pixels_in_region(data[lat_name], data[lon_name], region, scheme=scheme, level=level)
    fetched_px = sum(math.prod(sl.stop - sl.start for sl in meta.chunk_slice(int(k))) for k in np.flatnonzero(mask))
    itemsize = group[array].dtype.itemsize
    seconds = time.perf_counter() - t0

    lat_all = read_geolocation(group[lat_name])
    lon_all = read_geolocation(group[lon_name])
    in_region = pixels_in_region(lat_all, lon_all, region, scheme=scheme, level=level)
    chunk_selected = np.zeros(meta.array_shape[-2:], dtype=bool)  # lat/lon grid: the trailing two axes
    for k in np.flatnonzero(mask.ravel()):
        chunk_selected[meta.chunk_slice(int(k))] = True
    false_negatives = int(np.count_nonzero(in_region & ~chunk_selected))

    return QueryReport(
        n_chunks_total=meta.n_chunks(), n_chunks_selected=int(mask.sum()),
        bytes_fetched=sum(fetched_bytes(group[n], mask.reshape(group[n].cdata_shape))
                          for n in (array, lat_name, lon_name)),
        bytes_kept=int(keep.sum()) * itemsize, bytes_decoded=fetched_px * itemsize,
        pixels_fetched=fetched_px, pixels_kept=int(keep.sum()),
        false_negatives=false_negatives, query_seconds=seconds,
    )


def format_query_report(rep: QueryReport) -> list[str]:
    over = "inf" if math.isinf(rep.overfetch) else f"{rep.overfetch:.2f}"
    return [
        f"chunks selected: {rep.n_chunks_selected}/{rep.n_chunks_total}",
        f"bytes fetched (stored, data+lat+lon): {rep.bytes_fetched}",
        f"bytes decoded: {rep.bytes_decoded}  bytes kept: {rep.bytes_kept}  over-fetch: {over} (decoded/kept)",
        f"pixels fetched: {rep.pixels_fetched}  pixels kept: {rep.pixels_kept}",
        f"false negatives: {rep.false_negatives}",
        f"query seconds: {rep.query_seconds:.3f}",
    ]


def format_collection_query_report(rep: CollectionQueryResult) -> list[str]:
    lines = [
        f"granules selected: {rep.n_granules_selected}/{rep.n_granules_considered}",
        f"chunks selected: {rep.n_chunks_selected}/{rep.n_chunks_total}",
        f"observations: {rep.n_observations}",
        f"false negatives: {rep.false_negatives}",
        f"query seconds: {rep.query_seconds:.3f}",
    ]
    if not rep.false_negatives_verified:
        lines.insert(3, "false negatives: not independently verified")
        lines.remove(f"false negatives: {rep.false_negatives}")
    return lines
