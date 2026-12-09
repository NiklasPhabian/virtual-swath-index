"""Discovery and verification of MODIS-Aqua L2P inputs for the demo (spec §5, §5.1)."""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import xarray as xr

CMR_GRANULES = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
DEFAULT_SHORT_NAME = "MODIS_A-JPL-L2P-v2019.0"


def _fetch_json(url: str) -> Mapping:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.load(resp)


@dataclass(frozen=True)
class GranuleRef:
    """One granule as CMR describes it; the DMR++ URL is derived, CMR does not list it."""

    short_name: str
    name: str
    https_url: str
    s3_url: str | None
    size: int | None
    cmr_record: Mapping | None = field(default=None, repr=False, compare=False)

    @property
    def dmrpp_url(self) -> str:
        return self.https_url + ".dmrpp"

    @classmethod
    def from_umm(cls, record: Mapping, *, cmr_record: Mapping | None = None) -> GranuleRef:
        name = record["GranuleUR"]
        https_url = s3_url = None
        for r in record.get("RelatedUrls", []):
            if r.get("Type") == "GET DATA" and r["URL"].startswith("https://"):
                https_url = https_url or r["URL"]
            elif r.get("Type") == "GET DATA VIA DIRECT ACCESS" and r["URL"].startswith("s3://"):
                s3_url = s3_url or r["URL"]
        if https_url is None:
            raise ValueError(f"no https GET DATA url in {name}")
        basename = posixpath.basename(https_url)
        size = None
        for entry in record.get("DataGranule", {}).get("ArchiveAndDistributionInformation", []):
            if entry.get("Name") == basename and "SizeInBytes" in entry:
                size = int(entry["SizeInBytes"])
        return cls(
            short_name=record["CollectionReference"]["ShortName"],
            name=name,
            https_url=https_url,
            s3_url=s3_url,
            size=size,
            cmr_record=cmr_record,
        )


def find_granules(
    short_name: str,
    temporal: tuple[str, str],
    *,
    limit: int = 10,
    fetch_json: Callable[[str], Mapping] = _fetch_json,
) -> list[GranuleRef]:
    """Query CMR for granules of `short_name` in the ISO-8601 UTC window `temporal`."""
    query = urllib.parse.urlencode(
        {"short_name": short_name, "temporal": ",".join(temporal), "page_size": limit}
    )
    page = fetch_json(f"{CMR_GRANULES}?{query}")
    return [GranuleRef.from_umm(item["umm"], cmr_record=item) for item in page.get("items", [])]


class _KeepHeadRedirect(urllib.request.HTTPRedirectHandler):
    """Follows redirects as HEAD; Python < 3.13 would silently turn them into GET."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if code not in (301, 302, 303, 307, 308) or req.get_method() not in ("HEAD", "GET"):
            return None
        return urllib.request.Request(
            newurl,
            headers=req.headers,
            origin_req_host=req.origin_req_host,
            unverifiable=True,
            method="HEAD",
        )


def _opener_open(req: urllib.request.Request, timeout: float):
    return urllib.request.build_opener(_KeepHeadRedirect).open(req, timeout=timeout)


def _head(url: str) -> tuple[int, int | None]:
    """HEAD with redirects followed; 4xx/5xx become a status, not an exception."""
    req = urllib.request.Request(url, method="HEAD")
    try:
        with _opener_open(req, timeout=30) as resp:
            length = resp.headers.get("Content-Length")
            return resp.status, int(length) if length is not None else None
    except urllib.error.HTTPError as e:
        return e.code, None


@dataclass(frozen=True)
class Probe:
    """Result of an unauthenticated HEAD; Cumulus permits HEAD without login, GET not."""

    url: str
    status: int
    size: int | None

    @property
    def exists(self) -> bool:
        return self.status == 200


def probe(url: str, *, head: Callable[[str], tuple[int, int | None]] = _head) -> Probe:
    """HEAD `url` through `head` and wrap the outcome; `head` is injectable so tests stay offline."""
    status, size = head(url)
    return Probe(url=url, status=status, size=size)


EDL_HOST = "urs.earthdata.nasa.gov"


class CredentialsError(RuntimeError):
    """Earthdata Login did not succeed; the message names where credentials are read from."""


def has_earthdata_credentials() -> bool:
    """Presence heuristic for credentials earthaccess can read non-interactively; it does not test a login."""
    env = os.environ.get
    if env("EARTHDATA_TOKEN") or (env("EARTHDATA_USERNAME") and env("EARTHDATA_PASSWORD")):
        return True
    netrc = Path(env("NETRC") or Path.home() / ".netrc")
    try:
        return EDL_HOST in netrc.read_text()
    except (OSError, UnicodeDecodeError):
        return False


def open_virtual(ref: GranuleRef) -> xr.Dataset:
    """Open the granule's DMR++ as a virtual dataset over authenticated HTTPS (works off-AWS).

    Warnings are errors here: earthaccess silently falls back to the HDF parser when the sidecar is missing.
    """
    import earthaccess
    from earthaccess.exceptions import LoginAttemptFailure, LoginStrategyUnavailable

    authenticated = False
    for strategy in ("environment", "netrc"):  # never the default "all": it prompts on stdin
        try:
            auth = earthaccess.login(strategy=strategy)
        except (LoginStrategyUnavailable, LoginAttemptFailure):
            continue
        if getattr(auth, "authenticated", False):
            authenticated = True
            break
    if not authenticated:
        raise CredentialsError(
            "Earthdata Login failed. Provide credentials in ~/.netrc "
            f"(machine {EDL_HOST}) or EARTHDATA_USERNAME/EARTHDATA_PASSWORD."
        )
    if ref.cmr_record is None:
        granules = earthaccess.search_data(short_name=ref.short_name, granule_name=ref.name)
    else:
        granules = [earthaccess.DataGranule(dict(ref.cmr_record))]
    if not granules:
        raise LookupError(f"CMR returned no granule named {ref.name} in {ref.short_name}")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"Importing ObjectStoreRegistry from VirtualiZarr is deprecated\.",
            category=DeprecationWarning,
        )
        warnings.simplefilter("error", UserWarning)
        return earthaccess.virtualize(
            granules, access="indirect", parser="DMRPPParser", parallel=False
        )


DEFAULT_TEMPORAL = ("2024-06-15T00:00:00Z", "2024-06-15T00:01:00Z")
DEMO_COLLECTION_TEMPORAL = ("2024-06-15T00:00:00Z", "2024-06-15T00:15:00Z")
DEMO_GRANULE_NAMES = (
    "20240615000000-JPL-L2P_GHRSST-SSTskin-MODIS_A-N-v02.0-fv01.0",
    "20240615000500-JPL-L2P_GHRSST-SSTskin-MODIS_A-N-v02.0-fv01.0",
    "20240615001000-JPL-L2P_GHRSST-SSTskin-MODIS_A-N-v02.0-fv01.0",
)


def find_demo_collection(
    short_name: str = DEFAULT_SHORT_NAME,
    *,
    fetch_json: Callable[[str], Mapping] = _fetch_json,
) -> list[GranuleRef]:
    """Find the fixed three-granule collection in reproducible timestamp order."""
    refs = find_granules(short_name, DEMO_COLLECTION_TEMPORAL, limit=1000, fetch_json=fetch_json)
    by_name = {ref.name: ref for ref in refs if ref.name in DEMO_GRANULE_NAMES}
    missing = [name for name in DEMO_GRANULE_NAMES if name not in by_name]
    if missing:
        raise LookupError(f"CMR did not return required demo granules: {', '.join(missing)}")
    return [by_name[name] for name in DEMO_GRANULE_NAMES]


@dataclass(frozen=True)
class GranuleFindings:
    """Per-granule outcome of the input check; `bytes` is the human-readable byte-reach fragment."""

    ref: GranuleRef
    granule: Probe
    dmrpp: Probe
    bytes: str


def report(
    short_name: str,
    temporal: tuple[str, str],
    *,
    fetch_json: Callable[[str], Mapping] = _fetch_json,
    head: Callable[[str], tuple[int, int | None]] = _head,
    open_fn: Callable[[GranuleRef], object] | None = None,
) -> list[GranuleFindings]:
    """Findings for spec §5.1; absence of a sidecar or of credentials is a finding, not an error."""
    refs = find_granules(short_name, temporal, fetch_json=fetch_json)
    opener = open_fn or (open_virtual if has_earthdata_credentials() else None)
    findings = []
    for ref in refs:
        granule = probe(ref.https_url, head=head)
        dmrpp = probe(ref.dmrpp_url, head=head)
        if opener is None:
            reach = "skipped (no Earthdata credentials)"
        else:
            try:
                ds = opener(ref)
                dims = " ".join(f"{k}={v}" for k, v in sorted(ds.sizes.items()))
                reach = f"ok ({dims})"
            except Exception as e:  # a failed open is a finding for the report, not a crash
                reach = f"failed ({type(e).__name__}: {e})"
        findings.append(GranuleFindings(ref, granule, dmrpp, reach))
    return findings


def format_report(short_name: str, temporal: tuple[str, str], findings: list[GranuleFindings]) -> list[str]:
    """Render findings as the lines the demo prints."""
    lines = [f"collection: {short_name}  temporal: {temporal[0]} .. {temporal[1]}"]
    if not findings:
        return lines + ["granules: none found"]
    for f in findings:
        lines.append(f"granule {f.ref.name}")
        for label, p in (("granule", f.granule), ("dmrpp", f.dmrpp)):
            state = f"exists ({p.size} bytes)" if p.exists else f"missing ({p.status})"
            lines.append(f"  {label}: {state}")
        lines.append(f"  bytes: {f.bytes}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m virtual_swath_index.demo")
    ap.add_argument("--short-name", default=DEFAULT_SHORT_NAME)
    ap.add_argument("--temporal", nargs=2, metavar=("START", "END"), default=list(DEFAULT_TEMPORAL))
    ns = ap.parse_args(argv)
    temporal = (ns.temporal[0], ns.temporal[1])
    findings = report(ns.short_name, temporal, fetch_json=_fetch_json, head=_head)
    print("\n".join(format_report(ns.short_name, temporal, findings)))
    return 0 if findings and all(f.dmrpp.exists for f in findings) else 1
