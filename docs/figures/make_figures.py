"""Draw the four showcase figures from real index metadata and the recorded query (see gather.py).

Usage: python docs/figures/make_figures.py --repo PATH_TO_331_GRANULE_COLLECTION --cache CACHE_DIR
Reads only local index metadata and the cache; needs matplotlib and cartopy (the `figures` extra).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from virtual_swath_index import schemes, spans
from virtual_swath_index.collection import ARR
from virtual_swath_index.covers import ChunkCovers
from virtual_swath_index.demo.store import open_repo

OUT = Path(__file__).resolve().parents[1] / "images"
PC = ccrs.PlateCarree()
INK, GREY, HOT, BLUE = "#1b2733", "#9aa7b4", "#e4572e", "#0756a3"
CHUNK_COLOURS = ["#4c78a8", "#f2a541", "#59a14f", "#b07aa1"]
plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans", "axes.titlesize": 19,
                     "axes.titleweight": "bold", "figure.dpi": 100, "savefig.dpi": 100})
stare = schemes.get("stare")


def grid(lon0, lon1, lat0, lat1, step):
    lon = np.arange(lon0 + step / 2, lon1, step)
    lat = np.arange(lat0 + step / 2, lat1, step)
    return np.meshgrid(lon, lat)


def member(cover, cell_spans, shape):
    """Raster of grid points whose fine cell lies in `cover`."""
    return spans.intersects_each(cover, cell_spans).reshape(shape)


def show(ax, mask, extent, colour, alpha=1.0, zorder=2):
    rgba = np.zeros((*mask.shape, 4))
    rgba[mask] = matplotlib.colors.to_rgba(colour, alpha)
    ax.imshow(rgba, extent=extent, origin="lower", transform=PC, zorder=zorder, interpolation="nearest")


def cell_edges(lon, lat, level):
    """Raster of boundaries between level-`level` cells: makes the triangular mesh visible."""
    # A SID keeps the full-precision location; the start of its span identifies the level-`level` cell.
    cells = stare.spans(stare.cells(lat, lon, level))[:, 0].reshape(lat.shape)
    edge = np.zeros(cells.shape, dtype=bool)
    edge[:, :-1] |= cells[:, :-1] != cells[:, 1:]
    edge[:-1, :] |= cells[:-1, :] != cells[1:, :]
    return edge


def land(ax, scale="110m"):
    ax.add_feature(cfeature.LAND.with_scale(scale), facecolor="#e9e4d8", edgecolor="none", zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale(scale), edgecolor="#6b7785", linewidth=0.6, zorder=5)


def ring(ax, s, **kw):
    lat, lon = s["region_lat"], s["region_lon"]
    ax.plot(lon + lon[:1], lat + lat[:1], transform=ccrs.Geodetic(), **kw)


def outline(mask):
    """Boundary pixels of a raster mask (longitude wraps)."""
    inner = mask & np.roll(mask, 1, axis=1) & np.roll(mask, -1, axis=1)
    inner[1:] &= mask[:-1]
    inner[:-1] &= mask[1:]
    return mask & ~inner


def fig_day(root, s, name, highlight):
    index = root["collection/index"]
    ids = np.asarray(index["granule_id"][:]).astype(str)
    paths = np.asarray(index["group_path"][:]).astype(str)
    flat, offsets = np.asarray(index["granule_spans"][:]), np.asarray(index["granule_span_offsets"][:])
    lon, lat = grid(-180, 180, -90, 90, 0.1)
    cells = stare.spans(stare.cells(lat, lon, 20))
    count = np.zeros(lon.shape, dtype=int)
    lines = np.zeros(lon.shape, dtype=bool)
    hot, hot_lines, hot_chunks = (np.zeros(lon.shape, dtype=bool) for _ in range(3))
    chosen = {c.split("|")[0] for c in s["selected_chunks"]}
    for i, gid in enumerate(ids):
        m = member(flat[offsets[i]:offsets[i + 1]], cells, lon.shape)
        count += m
        lines |= outline(m)
        if gid in chosen:
            hot |= m
            hot_lines |= outline(m)
            covers = ChunkCovers.open(root[str(paths[i])], ARR)
            for c in s["selected_chunks"]:
                if c.split("|")[0] == gid:
                    hot_chunks |= member(covers.chunk(int(c.split("|")[1])), cells, lon.shape)
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.80], projection=ccrs.Robinson(central_longitude=-150))
    ax.set_global()
    land(ax)
    extent = (-180, 180, -90, 90)
    fade = 0.45 if highlight else 1.0
    rgba = np.zeros((*count.shape, 4))
    rgba[..., :3] = matplotlib.colors.to_rgb(BLUE)
    rgba[..., 3] = np.where(count > 0, 0.10 + 0.07 * np.clip(count, 0, 6), 0) * fade
    ax.imshow(rgba, extent=extent, origin="lower", transform=PC, zorder=2)
    show(ax, lines, extent, "#123a63", 0.75 * fade, zorder=3)
    if highlight:
        show(ax, hot, extent, "#f2a541", 0.55, zorder=4)
        show(ax, hot_chunks, extent, HOT, 0.95, zorder=5)
        show(ax, hot_lines, extent, "#7a1f0a", 0.9, zorder=6)
    ring(ax, s, color=INK, linewidth=2.5, zorder=7)
    ax.annotate("query region", xy=(-121.5, 34), xycoords=PC._as_mpl_transform(ax), xytext=(-100, 12),
                textcoords=PC._as_mpl_transform(ax), fontsize=15, fontweight="bold", color=INK,
                arrowprops={"arrowstyle": "-", "color": INK}, zorder=8)
    if highlight:
        fig.suptitle(f"The index answers from metadata: {s['n_granules_candidate']} of {s['n_granules']} granules, "
                     f"{s['n_chunks_selected']} of {s['n_chunks_total']:,} chunks", fontsize=24, fontweight="bold",
                     y=0.95)
        sub = ("No time filter. Yellow: the three granules kept. Red: the one chunk kept in each. "
               "NASA's CMR polygon search returns the same three granules.")
    else:
        fig.suptitle(f"One day of MODIS-Aqua SST: {s['n_granules']} granules, {s['n_chunks_total']:,} chunks, "
                     f"{sum(s['total_stored_bytes'].values()) / 1e9:.1f} GB", fontsize=24, fontweight="bold", y=0.95)
        sub = ("Each granule is five minutes of swath with its own latitude and longitude per pixel. "
               "Which chunks hold observations of one small region?")
    fig.text(0.5, 0.875, sub, ha="center", fontsize=15, color="#41566b")
    fig.text(0.5, 0.025, "Outlines: the real STARE cover of each granule as stored in the collection index "
             "(GHRSST MODIS-Aqua L2P, 2024-06-15). Darker: more overlapping granules.", ha="center", fontsize=12,
             color="#41566b")
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def fig_cover(root, s, obs):
    """One granule: its four chunk covers, and a zoom where the triangular cells and the region cover meet."""
    gid, k_sel = max((c.split("|") for c in s["selected_chunks"]), key=lambda c: s["per_granule"][c[0]]["returned"])
    index = root["collection/index"]
    ids = np.asarray(index["granule_id"][:]).astype(str)
    paths = np.asarray(index["group_path"][:]).astype(str)
    covers = ChunkCovers.open(root[str(paths[ids == gid][0])], ARR)
    outlines = [obs[f"outline|{gid}|{k}"] for k in range(covers.meta.n_chunks())]
    lat_all = np.concatenate([o[0] for o in outlines])
    lon_all = np.concatenate([o[1] for o in outlines])
    wide = (np.floor(lon_all.min()) - 3, np.ceil(lon_all.max()) + 3, np.floor(lat_all.min()) - 2,
            np.ceil(lat_all.max()) + 2)
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle("The index: a conservative STARE cover for every physical chunk", fontsize=24, fontweight="bold",
                 y=0.96)

    ax = fig.add_axes([0.055, 0.11, 0.42, 0.76], projection=ccrs.PlateCarree())
    ax.set_extent(wide, crs=PC)
    land(ax, "50m")
    lon, lat = grid(*wide, 0.02)
    cells = stare.spans(stare.cells(lat, lon, 20))
    for k, colour in enumerate(CHUNK_COLOURS):
        show(ax, member(covers.chunk(k), cells, lon.shape), wide, colour, 0.55)
        ax.plot(outlines[k][1], outlines[k][0], color=INK, linewidth=1.3, transform=PC, zorder=6)
        ax.text(np.percentile(outlines[k][1], 22), outlines[k][0].mean(), f"chunk {k}", ha="center",
                va="center", fontsize=14, fontweight="bold", color=INK, transform=PC, zorder=7)
    ring(ax, s, color=HOT, linewidth=2.5, zorder=8)
    ax.set_title(f"One granule ({gid[8:10]}:{gid[10:12]} UTC), four chunks", pad=10)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color=GREY, x_inline=False, y_inline=False)
    gl.top_labels = gl.right_labels = False

    # Zoom on the region's north-west corner, where the neighbouring chunk's cover stops just short of it.
    corner_lon, corner_lat = s["region_lon"][3], s["region_lat"][3]
    zoom = (corner_lon - 0.9, corner_lon + 1.3, corner_lat - 0.75, corner_lat + 0.75)
    ax2 = fig.add_axes([0.545, 0.11, 0.42, 0.76], projection=ccrs.PlateCarree())
    ax2.set_extent(zoom, crs=PC)
    lon, lat = grid(*zoom, 0.002)
    cells = stare.spans(stare.cells(lat, lon, 22))
    region = stare.region_cover(np.array(s["region_lat"]), np.array(s["region_lon"]), s["region_level"])
    in_region = member(region, cells, lon.shape)
    level = covers.meta.cover["level"]
    mesh = cell_edges(lon, lat, level)
    in_any = np.zeros(lon.shape, dtype=bool)
    for k, colour in enumerate(CHUNK_COLOURS):
        m = member(covers.chunk(k), cells, lon.shape)
        show(ax2, m, zoom, colour, 0.5)
        in_any |= m
        ax2.plot(outlines[k][1], outlines[k][0], color=INK, linewidth=2, transform=PC, zorder=6)
    show(ax2, mesh & in_any, zoom, INK, 0.45, zorder=3)
    show(ax2, in_region, zoom, HOT, 0.6, zorder=4)
    show(ax2, cell_edges(lon, lat, s["region_level"]) & in_region, zoom, "#7a1f0a", 0.55, zorder=5)
    ring(ax2, s, color="white", linewidth=2.5, zorder=8)
    ax2.set_title("Zoom: cover cells of two chunks and of the region", pad=10)
    gl = ax2.gridlines(draw_labels=True, linewidth=0.3, color=GREY, x_inline=False, y_inline=False,
                       xlocs=np.arange(-130, -110, 0.5), ylocs=np.arange(30, 40, 0.5))
    gl.top_labels = gl.right_labels = False
    ax.plot([zoom[0], zoom[1], zoom[1], zoom[0], zoom[0]], [zoom[2], zoom[2], zoom[3], zoom[3], zoom[2]],
            color=INK, linewidth=1.2, linestyle="--", transform=PC, zorder=9)
    ax2.legend(handles=[
        Patch(facecolor=CHUNK_COLOURS[int(k_sel)], alpha=0.6, label=f"cover of chunk {k_sel} (level {level} cells)"),
        Patch(facecolor=CHUNK_COLOURS[2], alpha=0.6, label=f"cover of chunk 2 (level {level} cells)"),
        Patch(facecolor=HOT, alpha=0.7, label=f"cover of the query region (level {s['region_level']} cells)"),
        Patch(facecolor="none", edgecolor=INK, linewidth=2, label="true chunk footprint"),
    ], loc="upper left", fontsize=12, framealpha=0.95)
    fig.text(0.5, 0.025, "Black outlines: true pixel footprint of each chunk. Colour: its stored cover, a superset "
             "made of triangular STARE cells (covers of neighbours overlap).\nEach cover is stored as sorted integer intervals, so "
             "\"does this chunk touch the region?\" is an interval comparison, not geometry.", ha="center", fontsize=12, color="#41566b")
    fig.savefig(OUT / "showcase-chunk-covers.png", facecolor="white")
    plt.close(fig)


def fig_result(s, obs):
    lat, lon, sst, granule = obs["lat"], obs["lon"], obs["sst"], obs["granule"].astype(str)
    quality = obs["quality"].astype(float)
    extent = (s["region_lon"][0] - 1.0, s["region_lon"][1] + 1.0, s["region_lat"][0] - 0.7, s["region_lat"][2] + 0.7)
    passes = sorted(s["per_granule"], key=lambda g: -s["per_granule"][g]["returned"])[:2]
    passes.sort()
    good = quality >= 4
    lo, hi = np.percentile(sst[good] - 273.15, [2, 98])
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(f"The result: {s['observations_returned']:,} observations, {s['exact_polygon_missed']} missed",
                 fontsize=24, fontweight="bold", y=0.96)
    for n, gid in enumerate(passes):
        ax = fig.add_axes([0.045 + 0.435 * n, 0.11, 0.40, 0.76], projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=PC)
        land(ax, "10m")
        pick = granule == gid
        ax.scatter(lon[pick & ~good], lat[pick & ~good], s=0.6, color="#c9d1d9", transform=PC, zorder=2,
                   rasterized=True, linewidths=0)
        sc = ax.scatter(lon[pick & good], lat[pick & good], c=sst[pick & good] - 273.15, s=0.9, cmap="turbo",
                        vmin=lo, vmax=hi, transform=PC, zorder=3, rasterized=True, linewidths=0)
        ring(ax, s, color=INK, linewidth=2.2, zorder=8)
        ax.set_title(f"Pass at {gid[8:10]}:{gid[10:12]} UTC: {s['per_granule'][gid]['returned']:,} observations",
                     pad=10)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color=GREY, x_inline=False, y_inline=False)
        gl.top_labels = gl.right_labels = False
        gl.left_labels = n == 0
    cax = fig.add_axes([0.925, 0.2, 0.014, 0.58])
    fig.colorbar(sc, cax=cax, label="sea surface temperature (°C)")
    fig.text(0.5, 0.03, f"An independent exact spherical-polygon check on the candidate granules expects "
             f"{s['exact_polygon_expected']:,} observations; all are returned. The "
             f"{s['observations_returned'] - s['exact_polygon_expected']:,} extras lie in cells that straddle "
             "the ring.\nColour: best quality (level 4-5). Grey: lower quality, mostly cloud. "
             "Data: GHRSST MODIS-Aqua L2P v2019.0 via NASA PO.DAAC, doi:10.5067/GHMDA-2PJ19.",
             ha="center", fontsize=12, color="#41566b")
    fig.savefig(OUT / "showcase-result.png", facecolor="white")
    plt.close(fig)


def fig_coastline(s, obs):
    lat, lon, sst = obs["lat"], obs["lon"], obs["sst"]
    granule = obs["granule"].astype(str)
    quality = obs["quality"].astype(float)
    daytime = [gid for gid in s["per_granule"] if "-D-v" in gid]
    if not daytime:
        raise ValueError("the coastline query has no daytime pass")
    gid = max(daytime, key=lambda g: s["per_granule"][g]["returned"])
    pick = granule == gid
    good = pick & (quality >= 4)
    if not good.any():
        raise ValueError("the daytime pass has no high-quality SST observations")
    lo, hi = np.percentile(sst[good] - 273.15, [2, 98])
    extent = (min(s["region_lon"]) - 0.4, max(s["region_lon"]) + 0.4,
              min(s["region_lat"]) - 0.4, max(s["region_lat"]) + 0.4)
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle("A non-convex coastline query: Southern California Bight",
                 fontsize=24, fontweight="bold", y=0.96)
    ax = fig.add_axes([0.06, 0.12, 0.78, 0.76], projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=PC)
    land(ax, "10m")
    ax.scatter(lon[pick & ~good], lat[pick & ~good], s=0.9, color="#c9d1d9", transform=PC, zorder=2,
               rasterized=True, linewidths=0)
    sc = ax.scatter(lon[good], lat[good], c=sst[good] - 273.15, s=1.2, cmap="turbo",
                    vmin=lo, vmax=hi, transform=PC, zorder=3, rasterized=True, linewidths=0)
    ring(ax, s, color=INK, linewidth=2.2, zorder=8)
    ax.set_title(f"Daytime pass at {gid[8:10]}:{gid[10:12]} UTC: {s['per_granule'][gid]['returned']:,} observations")
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color=GREY, x_inline=False, y_inline=False)
    gl.top_labels = gl.right_labels = False
    cax = fig.add_axes([0.87, 0.23, 0.015, 0.52])
    fig.colorbar(sc, cax=cax, label="sea surface temperature (°C)")
    fig.text(0.5, 0.025, f"Across {s['n_granules_candidate']} candidate granules, an independent polygon check "
             f"found {s['exact_polygon_expected']:,} exact observations and {s['exact_polygon_missed']} missed.\n"
             "Colour: best quality (level 4-5); grey: lower quality. "
             "GHRSST MODIS-Aqua L2P v2019.0 via NASA PO.DAAC, doi:10.5067/GHMDA-2PJ19.",
             ha="center", fontsize=12, color="#41566b")
    fig.savefig(OUT / "showcase-coastline.png", facecolor="white")
    plt.close(fig)


def fig_payoff(s):
    selected, total = s["selected_stored_bytes"], s["total_stored_bytes"]
    sel_b, tot_b = sum(selected.values()), sum(total.values())
    rows = [("granules opened", s["n_granules_candidate"], s["n_granules"], "{:,.0f}"),
            ("chunks read", s["n_chunks_selected"], s["n_chunks_total"], "{:,.0f}"),
            ("stored megabytes read", sel_b / 1e6, tot_b / 1e6, "{:,.1f}")]
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle("The payoff: 0.2% of the day's stored bytes are read", fontsize=24,
                 fontweight="bold", y=0.96)
    for n, (label, used, whole, fmt) in enumerate(rows):
        ax = fig.add_axes([0.27, 0.72 - 0.15 * n, 0.67, 0.085])
        ax.barh([0], [1], color="#dde5ee")
        ax.barh([0], [max(used / whole, 0.004)], color=HOT)
        ax.set_xlim(0, 1)
        ax.axis("off")
        ax.text(-0.015, 0, label, ha="right", va="center", fontsize=17, fontweight="bold", transform=ax.transData)
        ax.text(0.02, 0, f"{fmt.format(used)} of {fmt.format(whole)}   ({100 * used / whole:.1f}%)", ha="left",
                va="center", fontsize=17, color=INK)
    ax = fig.add_axes([0.27, 0.17, 0.67, 0.11])
    parts = [("latitude", selected["lat"], "#4c78a8"), ("longitude", selected["lon"], "#72b7b2"),
             ("SST", selected[ARR], HOT),
             ("time + quality", selected["sst_dtime"] + selected.get("quality_level", 0), "#9aa7b4")]
    left = 0.0
    for label, value, colour in parts:
        ax.barh([0], [value / sel_b], left=left, color=colour)
        if value / sel_b > 0.05:
            ax.text(left + value / sel_b / 2, 0, f"{label}\n{100 * value / sel_b:.0f}%", ha="center", va="center",
                    fontsize=14, color="white", fontweight="bold")
        left += value / sel_b
    ax.set_xlim(0, 1)
    ax.axis("off")
    fig.text(0.605, 0.305, f"What the {sel_b / 1e6:.1f} MB that were read consist of", ha="center", fontsize=17,
             fontweight="bold")
    geo = 100 * (selected["lat"] + selected["lon"]) / sel_b
    fig.text(0.5, 0.10, f"{geo:.0f}% of the bytes read are latitude and longitude, not measurements: "
             "the next thing to optimise.", ha="center", fontsize=15, color="#41566b")
    fig.text(0.5, 0.03, "Stored chunk lengths from the virtual references, not measured network transfer. "
             "One query, one day, one product.", ha="center", fontsize=12, color="#41566b")
    fig.savefig(OUT / "showcase-payoff.png", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--only", nargs="*", default=["day", "index", "cover", "result", "payoff"])
    args = ap.parse_args()
    s = json.loads((Path(args.cache) / "summary.json").read_text())
    obs = np.load(Path(args.cache) / "observations.npz", allow_pickle=True)
    root = zarr.open_group(open_repo(args.repo).readonly_session("main").store, mode="r")
    if "day" in args.only:
        fig_day(root, s, "showcase-one-day.png", highlight=False)
    if "index" in args.only:
        fig_day(root, s, "showcase-selection.png", highlight=True)
    if "cover" in args.only:
        fig_cover(root, s, obs)
    if "result" in args.only:
        fig_result(s, obs)
    if "payoff" in args.only:
        fig_payoff(s)
    if "coastline" in args.only:
        bight = json.loads((Path(args.cache) / "summary-bight.json").read_text())
        bight_obs = np.load(Path(args.cache) / "observations-bight.npz", allow_pickle=True)
        fig_coastline(bight, bight_obs)


if __name__ == "__main__":
    main()
