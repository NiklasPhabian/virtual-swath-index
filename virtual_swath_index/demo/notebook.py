"""Three high-level calls for the chunk-covers notebook: open a collection, query a region, show the result.

Everything here wraps functions that exist elsewhere in the package; the notebook stays readable because
the plumbing (credentials, repo opening, scheme selection, decoding, plotting) lives in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import logging
import warnings

import numpy as np
import zarr

from .. import schemes
from ..collection import CollectionQueryResult, _plan_collection_query, run_collection_query
from ..covers import ChunkCovers
from .cli import edl_token
from .store import open_repo

REGION_LEVEL, PIXEL_LEVEL = 12, 13


def quiet() -> None:
    """Silence two warnings that are noise in a notebook: Icechunk's local-storage concurrency note (we only
    read) and tqdm's missing-ipywidgets note from earthaccess."""
    import icechunk

    icechunk.set_logs_filter("error")
    logging.getLogger("icechunk").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=".*IProgress not found.*")
    try:
        from tqdm import TqdmWarning

        warnings.filterwarnings("ignore", category=TqdmWarning)
    except ImportError:
        pass


@dataclass(frozen=True)
class Collection:
    """A read-only view of a built collection: its Zarr root and granule listing."""

    root: zarr.Group
    granule_ids: tuple[str, ...]
    n_chunks: int

    def __repr__(self) -> str:
        return f"<Collection: {len(self.granule_ids)} granules, {self.n_chunks} chunks>"


@dataclass(frozen=True)
class QueryReport:
    """What a region query selected and returned, with the per-granule chunk masks for drawing."""

    result: CollectionQueryResult
    region_lat: np.ndarray
    region_lon: np.ndarray
    window: tuple[str | None, str | None]
    chunk_masks: dict[str, np.ndarray]
    n_granules: int

    @property
    def n_granules_considered(self) -> int:
        return self.result.n_granules_considered

    @property
    def n_chunks_in_candidates(self) -> int:
        return int(sum(m.size for m in self.chunk_masks.values()))

    @property
    def n_chunks_selected(self) -> int:
        return self.result.n_chunks_selected

    @property
    def n_observations(self) -> int:
        return int(self.result.lat.size)

    @property
    def megabytes_read(self) -> float:
        return sum(self.result.stored_bytes_by_array.values()) / 1e6

    def summary(self) -> str:
        granules_hit = sorted(set(self.result.producer_granule_id.astype(str).tolist()))
        lines = [
            f"Granules kept by the collection index: {self.n_granules_considered} of {self.n_granules}",
            f"Chunks kept by the chunk covers:       {self.n_chunks_selected} of the {self.n_chunks_in_candidates} "
            f"chunks in those granules",
            f"Observations returned:                 {self.n_observations:,} from {len(granules_hit)} granules",
            f"Stored bytes read:                     {self.megabytes_read:.1f} MB",
            f"Query time:                            {self.result.query_seconds:.1f} s "
            f"(planning from metadata alone takes well under a second)",
        ]
        return "\n".join(lines)


def open_day(path: str | Path) -> Collection:
    """Open a built collection (for example `../sst-day`). Earthdata credentials come from ~/.netrc."""
    repo = open_repo(Path(path), token=edl_token())
    root = zarr.open_group(repo.readonly_session("main").store, mode="r")
    index = root["collection/index"]
    ids = tuple(str(v) for v in index["granule_id"][:])
    paths = [str(v) for v in index["group_path"][:]]
    n_chunks = sum(int(np.prod(root[p]["sea_surface_temperature"].cdata_shape)) for p in paths)
    return Collection(root, ids, n_chunks)


def query_region(collection: Collection, lat, lon, *, start: str | None = None, end: str | None = None,
                 quality_at_least: int | None = None) -> QueryReport:
    """Select chunks by cover and time bounds, read them, and keep the pixels inside the polygon.

    `lat`, `lon`: vertices of a simple spherical polygon (either orientation, no holes, under 180 degrees wide).
    `start`, `end`: optional ISO-8601 UTC observation-time window.
    `quality_at_least`: keep observations whose GHRSST quality level is at least this (None keeps all).
    """
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    scheme = schemes.get("stare")
    plan = _plan_collection_query(collection.root, lat, lon, scheme=scheme, region_level=REGION_LEVEL,
                                  start=start, end=end)
    quality_filter = None if quality_at_least is None else (lambda q: q >= quality_at_least)
    result = run_collection_query(collection.root, lat, lon, scheme=scheme, region_level=REGION_LEVEL,
                                  pixel_level=PIXEL_LEVEL, start=start, end=end, decode=True,
                                  quality_filter=quality_filter)
    return QueryReport(result, lat, lon, (start, end), plan.chunk_masks, len(collection.granule_ids))


def show(report: QueryReport, collection: Collection | None = None, *, title: str | None = None):
    """Two panels: which chunks of which granules were read (array coordinates), and the observations on a map."""
    import matplotlib.pyplot as plt

    r = report.result
    candidates = sorted(report.chunk_masks)
    fig = plt.figure(figsize=(13, 7), constrained_layout=False)
    fig.suptitle(title or f"{report.n_observations:,} observations from {report.n_chunks_selected} of "
                 f"{report.n_chunks_in_candidates} candidate chunks", fontsize=15, fontweight="bold")

    n = max(len(candidates), 1)
    panel_h = 0.78 / n
    for i, gid in enumerate(candidates):
        mask = report.chunk_masks[gid]
        rows, cols = mask.shape[-2:]
        mask2 = mask.reshape(rows, cols)
        ax = fig.add_axes([0.04, 0.86 - (i + 1) * panel_h + 0.015, 0.20, panel_h - 0.05])
        for rr in range(rows):
            for cc in range(cols):
                hit = bool(mask2[rr, cc])
                ax.add_patch(plt.Rectangle((cc, rows - 1 - rr), 1, 1, facecolor="#e4572e" if hit else "#dfe4ea",
                                           edgecolor="#1f2a37", linewidth=1))
                ax.text(cc + 0.5, rows - 1 - rr + 0.5, "read" if hit else "skip", ha="center", va="center",
                        fontsize=9, color="white" if hit else "#41566b")
        ax.set_xlim(0, cols)
        ax.set_ylim(0, rows)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{gid[8:10]}:{gid[10:12]} UTC: {int(mask2.sum())} of {mask2.size} chunks", fontsize=10,
                     loc="left")
    fig.text(0.14, 0.885, "Candidate granules, array coordinates", ha="center", fontsize=11, fontweight="bold")

    ax = fig.add_axes([0.27, 0.08, 0.66, 0.78])
    sst = r.sea_surface_temperature - 273.15
    if sst.size:
        lo, hi = np.percentile(sst, [2, 98])
        sc = ax.scatter(r.lon, r.lat, c=sst, s=1.5, cmap="turbo", vmin=lo, vmax=hi, rasterized=True, linewidths=0)
        fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02, label="sea surface temperature (°C)")
    ring_lat = np.r_[report.region_lat, report.region_lat[:1]]
    ring_lon = np.r_[report.region_lon, report.region_lon[:1]]
    ax.plot(ring_lon, ring_lat, color="#1f2a37", linewidth=2, label="query polygon")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_aspect(1.0 / np.cos(np.radians(np.mean(report.region_lat))), adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    window = report.window
    sub = "no time filter" if window == (None, None) else f"{window[0]} to {window[1]}"
    ax.set_title(sub, fontsize=10)
    return fig


def describe_covers(collection: Collection, granule_id: str) -> str:
    """One granule's covers as text: chunk grid, intervals per chunk, trixel levels."""
    covers = ChunkCovers.open(collection.root[f"granules/{granule_id}"], "sea_surface_temperature")
    lines = [f"granule {granule_id}", f"chunk grid {covers.meta.chunks_per_axis()}, "
             f"cover level {covers.meta.cover['level']}, dilation level {covers.meta.cover['dilation_level']}"]
    for k in range(covers.meta.n_chunks()):
        spans = covers.chunk(k)
        levels = trixel_levels(spans)
        lines.append(f"  chunk {k}: {spans.shape[0]} intervals holding {levels.size} trixels, "
                     f"levels {levels.min()} to {levels.max()}")
    return "\n".join(lines)


def trixel_levels(cover: np.ndarray) -> np.ndarray:
    """Levels of the maximal aligned trixels that make up stored intervals (adjacent trixels are stored merged)."""
    out = []
    for lo, hi in cover.tolist():
        pos, end = int(lo), int(hi)
        while pos <= end:
            for level in range(0, 28):
                width = 1 << (59 - 2 * level)
                if pos % width == 0 and pos + width - 1 <= end:
                    break
            else:
                raise ValueError(f"interval [{lo}, {hi}] is not a union of aligned trixels")
            out.append(level)
            pos += width
    return np.asarray(out, dtype=int)
