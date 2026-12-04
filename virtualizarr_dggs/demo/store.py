"""Demo step 2: icechunk repo holding the virtual manifest plus dggs_chunk_cover companions."""

from __future__ import annotations

import time
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import icechunk
import numpy as np
import zarr

from ..convention import POSITION_ENCODINGS, ConventionError
from ..covers import ChunkCovers
from ..query import fetched_bytes, read_geolocation
from ..schemes import Scheme
from .inputs import GranuleRef, open_virtual

PODAAC_HTTPS = "https://archive.podaac.earthdata.nasa.gov/"
DEFAULT_COVER_GROUP = "dggs_chunk_covers/g0"
_TIME_WITHOUT_OBSERVATIONS = (np.iinfo(np.int64).max, np.iinfo(np.int64).min)


def _storage(path: str | Path) -> icechunk.Storage:
    return icechunk.local_filesystem_storage(str(path))


def _container(token: str | None) -> icechunk.VirtualChunkContainer:
    headers = {"Authorization": f"Bearer {token}"} if token else None
    return icechunk.VirtualChunkContainer(PODAAC_HTTPS, icechunk.http_store(headers=headers))


def create_repo(path: str | Path) -> icechunk.Repository:
    """New local repo whose persisted config knows the PO.DAAC HTTPS container without any credential."""
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(_container(None))
    return icechunk.Repository.create(_storage(path), config=config,
                                      authorize_virtual_chunk_access={PODAAC_HTTPS: icechunk.credentials.HttpAccess})


def declares_podaac_container(repo: icechunk.Repository) -> bool:
    return repo.config.get_virtual_chunk_container(PODAAC_HTTPS) is not None


def open_repo(path: str | Path, *, token: str | None = None) -> icechunk.Repository:
    """Open with the URS bearer token in an open-time config only; nothing here calls save_config."""
    plain = icechunk.Repository.open(_storage(path))
    if not declares_podaac_container(plain):
        if token is not None:
            raise ValueError(f"repo at {path} has no virtual chunk container for {PODAAC_HTTPS}")
        return plain
    if token is None:
        return plain
    config = plain.config
    config.set_virtual_chunk_container(_container(token))
    return icechunk.Repository.open(_storage(path), config=config,
                                    authorize_virtual_chunk_access={PODAAC_HTTPS: icechunk.credentials.HttpAccess})


def write_virtual(vds, session: icechunk.Session, *, group: str | None = None) -> None:
    """Write one dataset's virtual references to the root or a named group."""
    kwargs = {} if group is None else {"group": group}
    vds.vz.to_icechunk(session.store, **kwargs)


@dataclass(frozen=True)
class BuildReport:
    n_chunks: int
    n_intervals: int
    max_intervals: int
    build_seconds: float
    manifest_bytes: int


@dataclass(frozen=True)
class CollectionBuildReport:
    granule_ids: tuple[str, ...]
    group_paths: tuple[str, ...]
    reference_times_ns: tuple[int, ...]


def _chunk_shape(variable) -> tuple[int, ...] | None:
    data = variable.data
    metadata = getattr(data, "metadata", None)
    if metadata is not None:
        return tuple(metadata.chunks)
    chunks = getattr(data, "chunks", None)
    if chunks is None:
        return None
    return tuple(int(axis[0] if isinstance(axis, (tuple, list)) else axis) for axis in chunks)


def _validate_granule_id(ref: GranuleRef) -> None:
    if not ref.name or not re.fullmatch(r"[A-Za-z0-9._-]+", ref.name) or ref.name in {".", ".."}:
        raise ConventionError(f"granule ID {ref.name!r} is not path-safe")


def _validate_collection_dataset(ref: GranuleRef, vds) -> int:
    required = ("sea_surface_temperature", "sst_dtime", "lat", "lon", "time")
    missing = [name for name in required if name not in vds]
    if missing:
        raise ConventionError(f"granule {ref.name!r} is missing required variables: {', '.join(missing)}")

    sst = vds["sea_surface_temperature"]
    if sst.ndim != 3 or sst.dims[0] != "time" or vds.sizes.get("time") != 1:
        raise ConventionError(
            f"granule {ref.name!r} SST must have a singleton leading time dimension, "
            f"got dims={sst.dims} shape={sst.shape}"
        )
    spatial_dims = tuple(sst.dims[-2:])
    spatial_shape = tuple(sst.shape[-2:])

    dtime = vds["sst_dtime"]
    if dtime.dims != sst.dims or tuple(dtime.shape) != tuple(sst.shape):
        raise ConventionError(
            f"granule {ref.name!r} sst_dtime dims/shape {dtime.dims}/{dtime.shape} "
            f"differ from SST {sst.dims}/{sst.shape}"
        )
    if not np.issubdtype(dtime.dtype, np.number):
        raise ConventionError(f"granule {ref.name!r} sst_dtime must be numeric")
    units = dtime.attrs.get("units")
    if not isinstance(units, str) or units.strip().lower() not in {"s", "sec", "second", "seconds"}:
        raise ConventionError(f"granule {ref.name!r} sst_dtime units must be seconds, got {units!r}")
    for name in ("lat", "lon"):
        coordinate = vds[name]
        if coordinate.ndim != 2 or tuple(coordinate.dims) != spatial_dims or tuple(coordinate.shape) != spatial_shape:
            raise ConventionError(
                f"granule {ref.name!r} {name} dims/shape {coordinate.dims}/{coordinate.shape} "
                f"must match the trailing SST axes {spatial_dims}/{spatial_shape}"
            )

    chunk_shapes = {
        name: _chunk_shape(vds[name])
        for name in ("sea_surface_temperature", "sst_dtime", "lat", "lon")
    }
    if any(chunks is not None for chunks in chunk_shapes.values()):
        if any(chunks is None for chunks in chunk_shapes.values()):
            raise ConventionError(f"granule {ref.name!r} has incomplete source chunk metadata")
        sst_chunks = chunk_shapes["sea_surface_temperature"]
        if chunk_shapes["sst_dtime"] != sst_chunks:
            raise ConventionError(f"granule {ref.name!r} sst_dtime chunks differ from SST chunks")
        for name in ("lat", "lon"):
            if chunk_shapes[name] != sst_chunks[-2:]:
                raise ConventionError(f"granule {ref.name!r} {name} chunks differ from SST spatial chunks")

    time_values = np.asarray(vds["time"].values)
    if time_values.shape != (1,) or not np.issubdtype(time_values.dtype, np.datetime64):
        raise ConventionError(f"granule {ref.name!r} time must be one UTC datetime64 value")
    reference_time = time_values.astype("datetime64[ns]")
    if np.isnat(reference_time[0]):
        raise ConventionError(f"granule {ref.name!r} time is missing")
    return int(reference_time.astype(np.int64)[0])


def _chunk_time_bounds_ns(group: zarr.Group, covers: ChunkCovers, reference_time_ns: int) -> np.ndarray:
    """Derive UTC observation-time bounds from source time offsets in cover chunk order."""
    offsets = group["sst_dtime"]
    missing_values = []
    for key in ("_FillValue", "missing_value"):
        if key in offsets.attrs:
            values = np.asarray(offsets.attrs[key])
            if values.dtype.kind not in "iuf":
                raise ConventionError(f"{offsets.path!r} has a non-numeric {key}")
            missing_values.extend(values.ravel().tolist())

    bounds = np.tile(np.asarray(_TIME_WITHOUT_OBSERVATIONS, dtype=np.int64),
                     (covers.meta.n_chunks(), 1))
    for chunk_index in range(covers.meta.n_chunks()):
        raw = np.asarray(offsets[covers.meta.full_chunk_slice(chunk_index)])
        if raw.dtype.kind not in "iuf":
            raise ConventionError(f"{offsets.path!r} contains non-numeric observation-time offsets")
        valid = np.isfinite(raw)
        for value in missing_values:
            valid &= raw != value
        if not valid.any():
            continue

        delta_ns = np.rint(raw[valid].astype(np.float64) * 1_000_000_000)
        limits = np.iinfo(np.int64)
        if not np.isfinite(delta_ns).all() or np.any(delta_ns < limits.min) or np.any(delta_ns > limits.max):
            raise ConventionError(f"{offsets.path!r} observation-time offsets exceed nanosecond range")
        low = int(reference_time_ns) + int(delta_ns.min())
        high = int(reference_time_ns) + int(delta_ns.max())
        if low < limits.min or high > limits.max:
            raise ConventionError(f"{offsets.path!r} observation times exceed nanosecond range")
        bounds[chunk_index] = (low, high)
    return bounds


def _write_chunk_time_bounds(group: zarr.Group, bounds: np.ndarray) -> None:
    cover_group = group.require_group(DEFAULT_COVER_GROUP)
    chunks = (max(1, min(len(bounds), 1 << 16)), 2)
    array = cover_group.create_array("time_bounds_ns", data=bounds, chunks=chunks, overwrite=True)
    array.attrs.update(
        {
            "units": "nanoseconds since 1970-01-01T00:00:00Z",
            "source": "time + sst_dtime",
            "no_observations": list(_TIME_WITHOUT_OBSERVATIONS),
        }
    )


def build_collection_store(
    path: str | Path,
    granules: Sequence[GranuleRef],
    *,
    open_fn: Callable[[GranuleRef], object] = open_virtual,
    token: str | None = None,
    scheme: Scheme | None = None,
    level: int = 10,
    dilation_level: int = 13,
) -> CollectionBuildReport:
    """Write granules, per-chunk covers, and collection summaries in one Icechunk commit."""
    granules = tuple(granules)
    if not granules:
        raise ValueError("at least one granule is required")
    if scheme is None:
        from ..schemes.stare import StareScheme

        scheme = StareScheme()
    for name, value in (("level", level), ("dilation_level", dilation_level)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or not 0 <= value <= scheme.max_level:
            raise ConventionError(f"{name} must be an integer in [0, {scheme.max_level}], got {value!r}")
    ids = tuple(ref.name for ref in granules)
    if len(set(ids)) != len(ids):
        raise ConventionError("collection contains duplicate granule IDs")
    for ref in granules:
        _validate_granule_id(ref)

    prepared = []
    for ref in granules:
        dataset = open_fn(ref)
        reference_time_ns = _validate_collection_dataset(ref, dataset)
        prepared.append((ref, dataset, reference_time_ns))

    create_repo(path)
    repo = open_repo(path, token=token)
    session = repo.writable_session("main")
    group_paths = tuple(f"granules/{ref.name}" for ref, _, _ in prepared)
    granule_spans = []
    granule_time_bounds = []
    for (ref, dataset, reference_time_ns), group_path in zip(prepared, group_paths):
        write_virtual(dataset, session, group=group_path)
        root = zarr.open_group(session.store, mode="r+")
        group = root[group_path]
        group.attrs.update(
            {
                "producer_granule_id": ref.name,
                "source_url": ref.https_url,
                "reference_time_ns": reference_time_ns,
            }
        )
        covers, _ = add_covers(
            group,
            scheme=scheme,
            level=level,
            dilation_level=dilation_level,
            arrays=("sea_surface_temperature", "sst_dtime"),
        )
        chunk_time_bounds = _chunk_time_bounds_ns(group, covers, reference_time_ns)
        _write_chunk_time_bounds(group, chunk_time_bounds)
        valid_chunks = chunk_time_bounds[:, 0] <= chunk_time_bounds[:, 1]
        if valid_chunks.any():
            granule_time_bounds.append(
                np.asarray(
                    [chunk_time_bounds[valid_chunks, 0].min(), chunk_time_bounds[valid_chunks, 1].max()],
                    dtype=np.int64,
                )
            )
        else:
            granule_time_bounds.append(np.asarray(_TIME_WITHOUT_OBSERVATIONS, dtype=np.int64))
        granule_spans.append(covers.extent)

    root = zarr.open_group(session.store, mode="r+")
    index = root.create_group("collection").create_group("index")
    index.attrs["version"] = "2"
    index.attrs["spatial_summary"] = {
        "scheme": scheme.name,
        "position_encoding": POSITION_ENCODINGS[scheme.name],
    }
    index.attrs["time_summary"] = {
        "units": "nanoseconds since 1970-01-01T00:00:00Z",
        "source": "time + sst_dtime",
        "no_observations": list(_TIME_WITHOUT_OBSERVATIONS),
    }
    index.create_array("granule_id", data=np.asarray(ids, dtype=str), chunks=(len(ids),))
    index.create_array("group_path", data=np.asarray(group_paths, dtype=str), chunks=(len(ids),))
    reference_times_ns = tuple(item[2] for item in prepared)
    index.create_array(
        "reference_time_ns", data=np.asarray(reference_times_ns, dtype=np.int64), chunks=(len(ids),)
    )
    index.create_array(
        "granule_observation_time_bounds_ns",
        data=np.stack(granule_time_bounds),
        chunks=(len(ids), 2),
    )
    span_counts = np.asarray([len(spans_) for spans_ in granule_spans], dtype=np.int64)
    span_offsets = np.concatenate(([0], np.cumsum(span_counts))).astype(np.int64)
    flat_spans = np.ascontiguousarray(np.concatenate(granule_spans, axis=0), dtype=np.uint64).reshape(-1, 2)
    index.create_array("granule_span_offsets", data=span_offsets, chunks=(len(ids) + 1,))
    index.create_array("granule_span_count", data=span_counts, chunks=(len(ids),))
    span_chunks = (max(1, min(len(flat_spans), 1 << 16)), 2)
    index.create_array("granule_spans", data=flat_spans, chunks=span_chunks)
    session.commit(f"virtual collection ({len(ids)} granules)")
    return CollectionBuildReport(ids, group_paths, reference_times_ns)


def add_covers(group: zarr.Group, *, scheme: Scheme, level: int, dilation_level: int, arrays: Sequence[str],
               geolocation: tuple[str, str] = ("lat", "lon"),
               cover_group: str = DEFAULT_COVER_GROUP) -> tuple[ChunkCovers, BuildReport]:
    """Read geolocation, build hull covers for the listed arrays' shared chunk grid and write them."""
    arrays = tuple(arrays)
    first = group[arrays[0]]
    shape, chunks = tuple(first.shape), tuple(first.chunks)
    for name in arrays[1:]:
        a = group[name]
        if (tuple(a.shape), tuple(a.chunks)) != (shape, chunks):
            raise ConventionError(f"{name!r} shape/chunks {a.shape}/{a.chunks} differ from {arrays[0]!r} {shape}/{chunks}")
    if len(shape) < 2 or any(n != 1 or c != 1 for n, c in zip(shape[:-2], chunks[:-2])):
        raise ConventionError(
            f"{arrays[0]!r} shape/chunks {shape}/{chunks}: need rank >= 2 with every leading axis of size 1 and "
            f"chunk size 1 (the spatial axes are the trailing two)")
    spatial_shape, spatial_chunks = shape[-2:], chunks[-2:]
    geo = []
    for name in geolocation:
        if name not in group:
            raise ConventionError(f"geolocation array {name!r} not found")
        geo.append(group[name])
    lat_z, lon_z = geo
    for name, z in zip(geolocation, geo):
        if z.ndim != 2 or tuple(z.shape) != spatial_shape:
            raise ConventionError(f"geolocation {name!r} must be a 2-D array of shape {spatial_shape}, got {z.shape}")
        if tuple(z.chunks) != spatial_chunks:
            raise ConventionError(
                f"geolocation {name!r} chunks {z.chunks} differ from the data chunks {spatial_chunks}; "
                f"reading lat/lon on their own chunk grid is not supported")
    t0 = time.perf_counter()
    lat, lon = read_geolocation(lat_z), read_geolocation(lon_z)
    covers = ChunkCovers.build(lat, lon, chunks, scheme=scheme, level=level, dilation_level=dilation_level,
                               arrays=arrays, geolocation=geolocation)
    covers.write(group, cover_group)
    seconds = time.perf_counter() - t0
    n = covers.meta.n_chunks()
    all_chunks = np.ones(covers.meta.chunks_per_axis(), dtype=bool)
    manifest = sum(fetched_bytes(group[name], all_chunks) for name in arrays)
    per_chunk = np.diff(covers.offsets)
    return covers, BuildReport(n_chunks=n, n_intervals=int(covers.ranges.shape[0]),
                               max_intervals=int(per_chunk.max()) if n else 0,
                               build_seconds=seconds, manifest_bytes=int(manifest))


def build_store(path: str | Path, vds, *, scheme: Scheme, level: int, dilation_level: int,
                arrays: Sequence[str], token: str | None = None) -> BuildReport:
    """create_repo -> write_virtual -> add_covers -> commit."""
    create_repo(path)
    repo = open_repo(path, token=token)
    session = repo.writable_session("main")
    write_virtual(vds, session)
    group = zarr.open_group(session.store, mode="r+")
    _, report = add_covers(group, scheme=scheme, level=level, dilation_level=dilation_level, arrays=arrays)
    session.commit(f"virtual manifest + dggs_chunk_cover (level {level}, dilation {dilation_level})")
    return report
