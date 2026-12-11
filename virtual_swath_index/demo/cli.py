"""`python -m virtual_swath_index.demo {inputs,build,query}`."""

from __future__ import annotations

import argparse
import sys

import numpy as np
import zarr

from ..query import read_geolocation, run_collection_query
from . import inputs
from .query import (
    format_collection_query_report,
    format_query_report,
    run_query,
)
from .store import build_collection_store, build_store, declares_podaac_container, open_repo

SHORT_NAME = "MODIS_A-JPL-L2P-v2019.0"
ARRAY = "sea_surface_temperature"


def default_region(lat: np.ndarray, lon: np.ndarray, half_deg: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Square of ±half_deg around the valid pixel nearest the grid centre, as a CCW ring."""
    valid = np.argwhere(np.isfinite(lat) & np.isfinite(lon))
    if valid.size == 0:
        raise ValueError("no valid geolocation")
    centre = np.array(lat.shape) / 2.0
    i, j = valid[np.argmin(((valid - centre) ** 2).sum(axis=1))]
    la, lo = float(lat[i, j]), float(lon[i, j])
    return (np.array([la - half_deg, la - half_deg, la + half_deg, la + half_deg]),
            np.array([lo - half_deg, lo + half_deg, lo + half_deg, lo - half_deg]))


def edl_token() -> str | None:
    """Bearer token from a non-interactive earthaccess login, or None when no credentials are configured."""
    if not inputs.has_earthdata_credentials():
        return None
    import earthaccess

    for strategy in ("environment", "netrc"):
        try:
            auth = earthaccess.login(strategy=strategy)
        except Exception:  # earthaccess raises several unrelated types here; absence of a token is the signal
            continue
        token = getattr(auth, "token", None) or {}
        if token.get("access_token"):
            return str(token["access_token"])
    return None


def _parse_region(text: str) -> tuple[np.ndarray, np.ndarray]:
    vals = [float(v) for v in text.split(",")]
    if len(vals) < 6 or len(vals) % 2:
        raise argparse.ArgumentTypeError("--region needs lat,lon pairs, at least three")
    arr = np.array(vals).reshape(-1, 2)
    return arr[:, 0], arr[:, 1]


def _scheme(name: str = "stare"):
    from .. import schemes

    return schemes.get(name)


def _add_scheme_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scheme", choices=("stare", "s2"), default="stare",
                        help="DGGS scheme for covers and queries (a query must match the stored scheme)")


def _build(args) -> int:
    refs = inputs.find_granules(args.short_name, (args.start, args.end), limit=10)
    if args.granule:
        refs = [r for r in refs if r.name == args.granule]
    if not refs:
        print("no granule found", file=sys.stderr)
        return 2
    rep = build_store(args.repo, inputs.open_virtual(refs[0]), scheme=_scheme(args.scheme), level=args.level,
                      dilation_level=args.dilation_level, arrays=(args.array,), token=edl_token())
    print(f"granule: {refs[0].name}")
    print(f"chunks: {rep.n_chunks}  intervals: {rep.n_intervals} (max/chunk {rep.max_intervals})")
    print(f"manifest bytes: {rep.manifest_bytes}  build seconds: {rep.build_seconds:.2f}")
    return 0


def _collection_build(args) -> int:
    try:
        if args.start is None and args.end is None and args.limit is None:
            refs = inputs.find_demo_collection()
        elif args.start is not None and args.end is not None and args.limit is not None and args.limit > 0:
            refs = inputs.find_granules(SHORT_NAME, (args.start, args.end), limit=args.limit)
            if not refs:
                raise LookupError("no granules found for the requested interval")
        else:
            raise ValueError("collection-build requires --start, --end, and a positive --limit together")
    except (LookupError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    report = build_collection_store(
        args.repo,
        refs,
        open_fn=inputs.open_virtual,
        token=edl_token(),
        scheme=_scheme(args.scheme),
        level=args.level,
        dilation_level=args.dilation_level,
        workers=args.workers,
    )
    print(f"granules: {len(report.granule_ids)}")
    for granule_id, group_path in zip(report.granule_ids, report.group_paths):
        print(f"  {granule_id}: {group_path}")
    return 0


def _query(args) -> int:
    repo = open_repo(args.repo)
    if declares_podaac_container(repo):  # only virtual repos need (and may trigger a login for) a token
        repo = open_repo(args.repo, token=edl_token())
    root = zarr.open_group(repo.readonly_session("main").store, mode="r")
    if "collection" in root:
        if args.region is None:
            granule_ids = list(root["collection/index/granule_id"][:])
            if not granule_ids:
                print("no granules in collection", file=sys.stderr)
                return 2
            first_path = str(root["collection/index/group_path"][0])
            rlat, rlon = default_region(
                read_geolocation(root[f"{first_path}/lat"]),
                read_geolocation(root[f"{first_path}/lon"]),
            )
        else:
            rlat, rlon = args.region
        result = run_collection_query(
            root,
            rlat,
            rlon,
            start=args.start,
            end=args.end,
            scheme=_scheme(args.scheme),
            region_level=args.region_level,
            pixel_level=args.pixel_level,
            array=args.array,
            decode=args.decode,
            filter_valid_range=args.filter_valid_range,
        )
        print("\n".join(format_collection_query_report(result)))
        for granule_id in result.granule_ids:
            print(f"granule: {granule_id}")
        return 0
    if args.region:
        rlat, rlon = args.region
    else:
        rlat, rlon = default_region(read_geolocation(root["lat"]), read_geolocation(root["lon"]))
    rep = run_query(root, args.array, rlat, rlon, scheme=_scheme(args.scheme), region_level=args.region_level,
                    pixel_level=args.pixel_level)
    print("\n".join(format_query_report(rep)))
    return 0 if rep.false_negatives == 0 else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m virtual_swath_index.demo")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("inputs", help="step 1: verify granule + DMR++ + byte reach").set_defaults(fn=None)
    b = sub.add_parser("build", help="step 2: virtual manifest + covers -> local icechunk repo")
    b.add_argument("--repo", required=True)
    b.add_argument("--short-name", default=SHORT_NAME)
    b.add_argument("--start", default=inputs.DEFAULT_TEMPORAL[0])
    b.add_argument("--end", default=inputs.DEFAULT_TEMPORAL[1])
    b.add_argument("--granule", default=None)
    b.add_argument("--array", default=ARRAY)
    b.add_argument("--level", type=int, default=10)
    b.add_argument("--dilation-level", type=int, default=13)
    _add_scheme_option(b)
    b.set_defaults(fn=_build)
    cb = sub.add_parser(
        "collection-build", help="build a one-store virtual dataset from the fixed three-granule collection"
    )
    cb.add_argument("--repo", required=True)
    cb.add_argument("--level", type=int, default=10)
    cb.add_argument("--dilation-level", type=int, default=13)
    cb.add_argument("--start", default=None, help="first UTC granule time")
    cb.add_argument("--end", default=None, help="last UTC granule time")
    cb.add_argument("--limit", type=int, default=None, help="maximum granules")
    cb.add_argument("--workers", type=int, default=1,
                    help="granules read and indexed concurrently (writes stay serial and ordered)")
    _add_scheme_option(cb)
    cb.set_defaults(fn=_collection_build)
    qp = sub.add_parser("query", help="step 3: region query with over-fetch and false-negative check")
    qp.add_argument("--repo", required=True)
    qp.add_argument("--array", default=ARRAY)
    qp.add_argument("--region", type=_parse_region, default=None, help="lat,lon,lat,lon,... (CCW ring)")
    qp.add_argument("--region-level", type=int, default=12)
    qp.add_argument("--pixel-level", type=int, default=13)
    qp.add_argument("--start", default=None, help="UTC collection observation-time start")
    qp.add_argument("--end", default=None, help="UTC collection observation-time end")
    qp.add_argument("--decode", action="store_true", help="apply SST scale_factor/add_offset")
    qp.add_argument("--filter-valid-range", action="store_true",
                    help="exclude SST values outside the declared valid_range")
    _add_scheme_option(qp)
    qp.set_defaults(fn=_query)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in {"inputs", "build", "collection-build", "query", "-h", "--help"}:
        return inputs.main(argv)  # backwards compatible: bare invocation == step-1 report
    if argv[0] == "inputs":
        return inputs.main(argv[1:])  # inputs.main has its own --short-name/--temporal; forward them
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
