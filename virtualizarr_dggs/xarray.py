"""Lazy xarray view of an indexed virtual collection (optional: needs xarray and dask)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import dask
import dask.array as da
import numpy as np
import xarray as xr
import zarr

from .collection import ARR, QueryChunk, QueryPlan, _plan_collection_query, _read_query_chunk
from .convention import ConventionError
from .schemes import Scheme

__all__ = ["Collection", "open_collection"]


def _quality_dtype(dtypes) -> np.dtype:
    """float64 when it holds every selected quality dtype exactly; otherwise object (native scalars, NaN for misses)."""
    exact = all(d.kind in "iu" and d.itemsize <= 4 or d.kind == "f" and d.itemsize <= 8 for d in dtypes)
    return np.dtype(np.float64) if exact else np.dtype(object)


def _read_fields(root, plan, chunk, scheme, pixel_level, decode, filter_valid_range, quality_filter,
                 quality_dtype):
    data = _read_query_chunk(
        root, plan, chunk, scheme=scheme, pixel_level=pixel_level, decode=decode,
        filter_valid_range=filter_valid_range, quality_filter=quality_filter,
    )
    fields = {
        "source_i": data.source_i.ravel(),
        "source_j": data.source_j.ravel(),
        "lat": data.lat.ravel(),
        "lon": data.lon.ravel(),
        "observation_time": data.observation_time.ravel(),
        "sst": data.sst.ravel(),
        "matches": data.matches.ravel(),
    }
    if quality_dtype is not None:
        quality = data.quality_level.ravel()
        if quality_dtype == object:
            fields["quality"] = np.empty(quality.size, dtype=object)
            fields["quality"][:] = quality.tolist()
        else:
            fields["quality"] = quality.astype(quality_dtype)
    return fields


def _field(fields, name):
    return fields[name]


@dataclass(frozen=True)
class Collection:
    """Handle on an open collection root; credentials stay with the caller's session."""

    root: zarr.Group
    scheme: Scheme

    def subset(
        self,
        region_lat,
        region_lon,
        *,
        start=None,
        end=None,
        region_level: int,
        pixel_level: int,
        decode: bool = False,
        filter_valid_range: bool = False,
        quality_filter: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
    ) -> xr.Dataset:
        """Plan eagerly from metadata; read selected source chunks only when the result is computed."""
        plan = _plan_collection_query(
            self.root, region_lat, region_lon, start=start, end=end, scheme=self.scheme,
            region_level=region_level, array=ARR, quality_filter=quality_filter,
        )
        return _build_dataset(self.root, plan, self.scheme, pixel_level, decode, filter_valid_range,
                              quality_filter)


def open_collection(root: zarr.Group, *, scheme: Scheme) -> Collection:
    if not isinstance(root, zarr.Group):
        raise ConventionError("collection root must be a zarr group")
    return Collection(root, scheme)


def _build_dataset(root, plan: QueryPlan, scheme, pixel_level, decode, filter_valid_range, quality_filter):
    quality_dtype = None
    if plan.has_quality:
        dtypes = {np.dtype(root[c.group_path]["quality_level"].dtype) for c in plan.chunks}
        quality_dtype = _quality_dtype(dtypes)
    names = ["source_i", "source_j", "lat", "lon", "observation_time", "sst", "matches"]
    dtypes = {"source_i": np.int64, "source_j": np.int64, "lat": np.float64, "lon": np.float64,
              "observation_time": np.dtype("datetime64[ns]"), "sst": np.float64, "matches": np.bool_}
    if quality_dtype is not None:
        names.append("quality")
        dtypes["quality"] = quality_dtype

    columns: dict[str, list] = {name: [] for name in names}
    ids = []
    for chunk in plan.chunks:
        # One delayed task per chunk, shared by every field. Not pure: the source session is not hashable.
        task = dask.delayed(_read_fields, pure=False)(
            root, plan, chunk, scheme, pixel_level, decode, filter_valid_range, quality_filter, quality_dtype,
        )
        for name in names:
            columns[name].append(da.from_delayed(
                dask.delayed(_field)(task, name), shape=(chunk.size,), dtype=dtypes[name],
            ))
        # Object dtype keeps one shared string reference per sample instead of a fixed-width copy.
        ids.append(da.full((chunk.size,), chunk.granule_id, dtype=object, chunks=(chunk.size,)))

    def join(name):
        if columns[name]:
            return da.concatenate(columns[name])
        return da.zeros((0,), dtype=dtypes[name], chunks=(0,))

    data = {name: join(name) for name in names}
    ids_array = da.concatenate(ids) if ids else da.zeros((0,), dtype=object, chunks=(0,))
    matches = data["matches"]
    variables = {
        "matches": ("observation", matches),
        ARR: ("observation", da.where(matches, data["sst"], np.nan)),
    }
    if quality_dtype is not None:
        variables["quality_level"] = ("observation", da.where(matches, data["quality"], np.nan))
    coords = {
        "producer_granule_id": ("observation", ids_array),
        "source_i": ("observation", data["source_i"]),
        "source_j": ("observation", data["source_j"]),
        "lat": ("observation", data["lat"]),
        "lon": ("observation", data["lon"]),
        "observation_time": ("observation", data["observation_time"]),
    }
    return xr.Dataset(variables, coords=coords)
