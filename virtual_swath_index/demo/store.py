"""Demo step 2: icechunk repo holding the virtual manifest plus dggs_chunk_cover companions."""

from __future__ import annotations

import time
import re
import os
import tempfile
import ctypes
import errno
import hashlib
import inspect
import json
import logging
import random
import sys
from contextlib import contextmanager
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TypeVar

import icechunk
import numpy as np
import zarr

from ..convention import POSITION_ENCODINGS, TIME_WITHOUT_OBSERVATIONS, ConventionError
from ..covers import ChunkCovers
from ..query import fetched_bytes, read_geolocation
from ..schemes import Scheme
from .._time import validate_unpacked_time_offsets
from .inputs import GranuleRef, open_virtual

PODAAC_HTTPS = "https://archive.podaac.earthdata.nasa.gov/"
DEFAULT_COVER_GROUP = "dggs_chunk_covers/g0"
_TIME_WITHOUT_OBSERVATIONS = TIME_WITHOUT_OBSERVATIONS
_CHECKPOINT_ATTR = "_vdggs_build_checkpoint"
_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")


def _transient_source_error(error: Exception) -> bool:
    if isinstance(error, icechunk.StorageError):
        message = str(error)
        if not message.startswith("error fetching virtual reference:"):
            return False
        match = re.search(r"Server returned non-2xx status code: (\d{3})\b", message)
        if match:
            status = int(match.group(1))
            return status in (403, 429) or 500 <= status <= 599
        return "Generic HTTP error:" in message and any(
            phrase in message.lower() for phrase in
            ("connection reset", "connection aborted", "connection refused", "network is unreachable",
             "host is unreachable", "timed out")
        )
    return isinstance(error, TimeoutError) or (
        isinstance(error, OSError) and error.errno in {
            errno.ECONNRESET, errno.ECONNABORTED, errno.ECONNREFUSED, errno.ENETUNREACH,
            errno.EHOSTUNREACH, errno.ETIMEDOUT,
        }
    )


def _retry_source_read(read: Callable[[], _T], description: str) -> _T:
    for attempt in range(1, 3):
        try:
            return read()
        except (icechunk.StorageError, OSError) as exc:
            if not _transient_source_error(exc):
                raise
            delay = 2 ** (attempt - 1) * random.uniform(0.5, 1.5)
            _LOGGER.warning("Transient error reading %s; retrying after %.1f seconds (attempt %d/3)",
                            description, delay, attempt + 1)
            time.sleep(delay)
    return read()


def _publish_checkpoint(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        rename = libc.renameat2
    except AttributeError as e:
        raise RuntimeError("restartable publication requires renameat2 support") from e
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


@contextmanager
def _checkpoint_lock(path: Path):
    import fcntl

    lock_path = path.with_name(path.name + ".lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"checkpoint {path} is already in use") from e
        yield


def _checkpoint_identity(granules, scheme, level, dilation_level):
    package = Path(__file__).resolve().parent.parent
    files = [
        Path(__file__).resolve(), package / "build.py", package / "hull.py",
        package / "spans.py", package / "covers.py", package / "convention.py",
        package / "query.py", package / "_time.py", package / "demo" / "inputs.py",
        Path(inspect.getfile(type(scheme))).resolve(),
    ]
    code = hashlib.sha256()
    for path in files:
        code.update(path.read_bytes())
    installed = {dist.metadata["Name"].lower(): dist.version for dist in metadata.distributions()}
    versions = {name: installed.get(name) for name in
                ("numpy", "zarr", "icechunk", "virtualizarr", "earthaccess", "ruststare", "xarray")}
    identity = {
        "version": 1,
        "inputs": [(r.short_name, r.name, r.https_url, r.s3_url, r.size) for r in granules],
        "scheme": scheme.name,
        "level": int(level),
        "dilation_level": int(dilation_level),
        "code": code.hexdigest(),
        "python": list(sys.version_info[:3]),
        "dependencies": versions,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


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
    validate_unpacked_time_offsets(dtime.attrs, getattr(dtime, "encoding", None))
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

    time_values = _retry_source_read(lambda: np.asarray(vds["time"].values), "source reference time")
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
        raw = _retry_source_read(
            lambda: np.asarray(offsets[covers.meta.full_chunk_slice(chunk_index)]), "source time offsets"
        )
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
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 10,
    progress: Callable[[int, int, int, str | None], None] | None = None,
    workers: int = 1,
) -> CollectionBuildReport:
    """Write granules, per-chunk covers, and collection summaries in one Icechunk commit.

    ``workers`` > 1 reads and indexes that many granules concurrently on threads; writes to the
    destination stay serial and in granule order, so the result is identical to ``workers=1``.
    """
    granules = tuple(granules)
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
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

    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"collection destination already exists: {path}")
    if checkpoint_path is not None:
        checkpoint = Path(checkpoint_path)
        if checkpoint.is_symlink():
            raise ValueError(f"checkpoint must not be a symlink: {checkpoint}")
        if checkpoint.resolve() == path.resolve() or checkpoint.resolve() in path.resolve().parents:
            raise ValueError("checkpoint and destination must be separate paths")
        if path.resolve() in checkpoint.resolve().parents:
            raise ValueError("checkpoint and destination must be separate paths")
        if not isinstance(checkpoint_every, int) or isinstance(checkpoint_every, bool) or checkpoint_every < 1:
            raise ValueError("checkpoint_every must be a positive integer")
        with _checkpoint_lock(checkpoint):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"collection destination already exists: {path}")
            report = _build_collection_unpublished(
                checkpoint, granules, ids, open_fn=open_fn, token=token, scheme=scheme,
                level=level, dilation_level=dilation_level,
                checkpoint_identity=_checkpoint_identity(granules, scheme, level, dilation_level),
                checkpoint_every=checkpoint_every, progress=progress, workers=workers,
            )
            _publish_checkpoint(checkpoint, path)
            return report
    with tempfile.TemporaryDirectory(prefix=".vdggs-build-", dir=path.parent) as temp:
        staged = Path(temp) / "repo"
        report = _build_collection_unpublished(
            staged, granules, ids, open_fn=open_fn, token=token, scheme=scheme,
            level=level, dilation_level=dilation_level, workers=workers,
        )
        path.mkdir()
        try:
            os.replace(staged, path)
        except BaseException:
            path.rmdir()
            raise
    return report


@dataclass(frozen=True)
class _PreparedGranule:
    """Everything a granule contributes, computed without touching the destination session."""

    dataset: object
    reference_time_ns: int
    covers: ChunkCovers
    chunk_time_bounds: np.ndarray


def _prepare_granule(ref: GranuleRef, group_path: str, *, open_fn, token, scheme, level,
                     dilation_level) -> _PreparedGranule:
    """Open one granule and read its geolocation and time offsets through a scratch in-memory virtual store.

    The source reads (DMR++, latitude, longitude, ``sst_dtime``) and the cover build are the slow part of
    indexing a granule and share nothing with other granules, so this runs on a worker thread. The
    destination session is written by the caller, in granule order. The scratch group carries the same
    ``group_path`` as the destination so that array paths in errors and logs read the same either way.
    """
    dataset = open_fn(ref)
    try:
        reference_time_ns = _validate_collection_dataset(ref, dataset)
        config = icechunk.RepositoryConfig.default()
        config.set_virtual_chunk_container(_container(token))
        scratch = icechunk.Repository.create(
            icechunk.in_memory_storage(), config=config,
            authorize_virtual_chunk_access={PODAAC_HTTPS: icechunk.credentials.HttpAccess},
        )
        session = scratch.writable_session("main")
        write_virtual(dataset, session, group=group_path)
        group = zarr.open_group(session.store, mode="r+")[group_path]
        covers, _ = add_covers(group, scheme=scheme, level=level, dilation_level=dilation_level,
                               arrays=("sea_surface_temperature", "sst_dtime"))
        chunk_time_bounds = _chunk_time_bounds_ns(group, covers, reference_time_ns)
    except BaseException:
        close = getattr(dataset, "close", None)
        if close is not None:
            close()
        raise
    return _PreparedGranule(dataset, reference_time_ns, covers, chunk_time_bounds)


def _ordered_map(fn, items, workers: int):
    """Yield ``(item..., fn(item))`` in input order, running ``fn`` on up to ``workers`` threads ahead.

    At most ``2 * workers`` results are held before the consumer takes them, so memory stays bounded
    when the writer is slower than the workers. ``workers <= 1`` runs ``fn`` inline, unchanged.
    """
    items = list(items)
    if workers <= 1:
        for item in items:
            yield (*item, fn(item))
        return
    from concurrent.futures import ThreadPoolExecutor

    window = 2 * workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        next_index = 0
        while next_index < len(items) or futures:
            while next_index < len(items) and len(futures) < window:
                futures.append((items[next_index], pool.submit(fn, items[next_index])))
                next_index += 1
            item, future = futures.pop(0)
            try:
                result = future.result()
            except BaseException:
                for _, pending in futures:
                    pending.cancel()
                raise
            yield (*item, result)


def _build_collection_unpublished(path, granules, ids, *, open_fn, token, scheme, level, dilation_level,
                                  checkpoint_identity=None, checkpoint_every=10, progress=None, workers=1):
    session = None
    group_paths = tuple(f"granules/{ref.name}" for ref in granules)
    granule_spans = []
    granule_time_bounds = []
    reference_times = []
    completed = 0
    checkpoint_complete = False
    if checkpoint_identity is not None:
        if path.exists():
            repo = open_repo(path, token=token)
            session = repo.writable_session("main")
            root = zarr.open_group(session.store, mode="r+")
            state = root.attrs.get(_CHECKPOINT_ATTR)
            if not isinstance(state, dict) or state.get("identity") != checkpoint_identity:
                raise ConventionError("checkpoint does not match the requested inputs or build configuration")
            completed = state.get("completed")
            if not isinstance(completed, int) or isinstance(completed, bool) or not 0 <= completed <= len(ids):
                raise ConventionError("checkpoint has an invalid completed granule count")
            checkpoint_complete = state.get("complete")
            if not isinstance(checkpoint_complete, bool) or (checkpoint_complete and completed != len(ids)):
                raise ConventionError("checkpoint has an invalid completion state")
            for ref, group_path in zip(granules[:completed], group_paths[:completed]):
                group = root[group_path]
                if group.attrs.get("producer_granule_id") != ref.name or group.attrs.get("source_url") != ref.https_url:
                    raise ConventionError("checkpoint granule metadata does not match its inputs")
                reference_time_ns = group.attrs.get("reference_time_ns")
                if not isinstance(reference_time_ns, int) or isinstance(reference_time_ns, bool):
                    raise ConventionError("checkpoint has invalid reference time")
                covers = ChunkCovers.open(group, "sea_surface_temperature")
                bounds = np.asarray(group[f"{DEFAULT_COVER_GROUP}/time_bounds_ns"][:])
                valid = bounds[:, 0] <= bounds[:, 1]
                granule_time_bounds.append(
                    np.asarray([bounds[valid, 0].min(), bounds[valid, 1].max()], dtype=np.int64)
                    if valid.any() else np.asarray(_TIME_WITHOUT_OBSERVATIONS, dtype=np.int64)
                )
                granule_spans.append(covers.extent)
                reference_times.append(reference_time_ns)
        else:
            create_repo(path)
            repo = open_repo(path, token=token)
            session = repo.writable_session("main")
            root = zarr.group(store=session.store)
            root.attrs[_CHECKPOINT_ATTR] = {"identity": checkpoint_identity, "completed": 0, "complete": False}
            session.commit("initialize collection checkpoint")
            session = repo.writable_session("main")
        if progress is not None:
            progress(completed, len(ids), completed, None)
    def prepare(item: tuple[GranuleRef, str]) -> _PreparedGranule:
        ref, group_path = item
        return _prepare_granule(ref, group_path, open_fn=open_fn, token=token, scheme=scheme, level=level,
                                dilation_level=dilation_level)

    pending = zip(granules[completed:], group_paths[completed:])
    for i, (ref, group_path, prepared) in enumerate(_ordered_map(prepare, pending, workers), start=completed):
        try:
            reference_time_ns = prepared.reference_time_ns
            if session is None:
                create_repo(path)
                repo = open_repo(path, token=token)
                session = repo.writable_session("main")
            write_virtual(prepared.dataset, session, group=group_path)
            root = zarr.open_group(session.store, mode="r+")
            group = root[group_path]
            group.attrs.update(
                {
                    "producer_granule_id": ref.name,
                    "source_url": ref.https_url,
                    "reference_time_ns": reference_time_ns,
                }
            )
            covers = prepared.covers
            covers.write(group, DEFAULT_COVER_GROUP)
            chunk_time_bounds = prepared.chunk_time_bounds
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
            reference_times.append(reference_time_ns)
        finally:
            close = getattr(prepared.dataset, "close", None)
            if close is not None:
                close()
        done = i + 1
        if checkpoint_identity is not None and (done % checkpoint_every == 0 or done == len(ids)):
            root.attrs[_CHECKPOINT_ATTR] = {"identity": checkpoint_identity, "completed": done, "complete": False}
            session.commit(f"checkpoint {done}/{len(ids)} granules")
            completed = done
            session = repo.writable_session("main")
        if progress is not None:
            progress(done, len(ids), completed if checkpoint_identity is not None else 0, ref.name)

    root = zarr.open_group(session.store, mode="r+")
    if checkpoint_complete:
        return CollectionBuildReport(ids, group_paths, tuple(reference_times))
    index = root.create_group("collection").create_group("index")
    index.attrs["version"] = "2"
    index.attrs["spatial_summary"] = {
        "scheme": scheme.name,
        "position_encoding": POSITION_ENCODINGS[scheme.name],
        "level": int(level),
        "dilation_level": int(dilation_level),
    }
    index.attrs["time_summary"] = {
        "units": "nanoseconds since 1970-01-01T00:00:00Z",
        "source": "time + sst_dtime",
        "no_observations": list(_TIME_WITHOUT_OBSERVATIONS),
    }
    index.create_array("granule_id", data=np.asarray(ids, dtype=str), chunks=(len(ids),))
    index.create_array("group_path", data=np.asarray(group_paths, dtype=str), chunks=(len(ids),))
    reference_times_ns = tuple(reference_times)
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
    if checkpoint_identity is not None:
        root.attrs[_CHECKPOINT_ATTR] = {"identity": checkpoint_identity, "completed": len(ids), "complete": True}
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
    lat = _retry_source_read(lambda: read_geolocation(lat_z), "source latitude")
    lon = _retry_source_read(lambda: read_geolocation(lon_z), "source longitude")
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
