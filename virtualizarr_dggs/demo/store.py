"""Demo step 2: icechunk repo holding the virtual manifest plus dggs_chunk_cover companions."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import icechunk
import numpy as np
import zarr

from ..convention import ConventionError
from ..covers import ChunkCovers
from ..query import fetched_bytes
from ..schemes import Scheme

PODAAC_HTTPS = "https://archive.podaac.earthdata.nasa.gov/"
DEFAULT_COVER_GROUP = "dggs_chunk_covers/g0"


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


def write_virtual(vds, session: icechunk.Session) -> None:
    """`vds.vz.to_icechunk` -- the only VirtualiZarr-aware step of the pipeline."""
    vds.vz.to_icechunk(session.store)


@dataclass(frozen=True)
class BuildReport:
    n_chunks: int
    n_intervals: int
    max_intervals: int
    build_seconds: float
    manifest_bytes: int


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
    lat, lon = np.asarray(lat_z[:], dtype=np.float64), np.asarray(lon_z[:], dtype=np.float64)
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
