"""Discovery and verification of MODIS-Aqua L2P inputs for the demo (spec §5, §5.1)."""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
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

    @property
    def dmrpp_url(self) -> str:
        return self.https_url + ".dmrpp"

    @classmethod
    def from_umm(cls, record: Mapping) -> GranuleRef:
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
    return [GranuleRef.from_umm(item["umm"]) for item in page.get("items", [])]


def _head(url: str) -> tuple[int, int | None]:
    """HEAD with redirects followed; 4xx/5xx become a status, not an exception."""
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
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
    status, size = head(url)
    return Probe(url=url, status=status, size=size)


EDL_HOST = "urs.earthdata.nasa.gov"


class CredentialsError(RuntimeError):
    """Earthdata Login did not succeed; the message names where credentials are read from."""


def has_earthdata_credentials() -> bool:
    if os.environ.get("EARTHDATA_USERNAME"):
        return True
    netrc = Path(os.environ.get("NETRC") or Path.home() / ".netrc")
    try:
        return EDL_HOST in netrc.read_text()
    except OSError:
        return False


def open_virtual(ref: GranuleRef) -> xr.Dataset:
    """Open the granule's DMR++ as a virtual dataset over authenticated HTTPS (works off-AWS)."""
    import earthaccess

    auth = earthaccess.login()
    if not getattr(auth, "authenticated", False):
        raise CredentialsError(
            "Earthdata Login failed. Provide credentials in ~/.netrc "
            f"(machine {EDL_HOST}) or EARTHDATA_USERNAME/EARTHDATA_PASSWORD."
        )
    granules = earthaccess.search_data(short_name=ref.short_name, granule_name=ref.name)
    return earthaccess.virtualize(granules, access="indirect", parser="DMRPPParser")


DEFAULT_TEMPORAL = ("2024-06-15T00:00:00Z", "2024-06-15T00:01:00Z")


def report(
    short_name: str,
    temporal: tuple[str, str],
    *,
    fetch_json: Callable[[str], Mapping] = _fetch_json,
    head: Callable[[str], tuple[int, int | None]] = _head,
    open_fn: Callable[[GranuleRef], object] | None = None,
) -> list[str]:
    """Findings lines for spec §5.1; absence of a sidecar or of credentials is a finding, not an error."""
    lines = [f"collection: {short_name}  temporal: {temporal[0]} .. {temporal[1]}"]
    refs = find_granules(short_name, temporal, fetch_json=fetch_json)
    if not refs:
        return lines + ["granules: none found"]
    creds = has_earthdata_credentials()
    opener = open_fn or (open_virtual if creds else None)
    for ref in refs:
        lines.append(f"granule {ref.name}")
        for label, url in (("granule", ref.https_url), ("dmrpp", ref.dmrpp_url)):
            p = probe(url, head=head)
            state = f"exists ({p.size} bytes)" if p.exists else f"missing ({p.status})"
            lines.append(f"  {label}: {state}")
        if opener is None:
            lines.append("  bytes: skipped (no Earthdata credentials)")
            continue
        try:
            ds = opener(ref)
            dims = " ".join(f"{k}={v}" for k, v in sorted(ds.sizes.items()))
            lines.append(f"  bytes: ok ({dims})")
        except Exception as e:  # a failed open is a finding for the report, not a crash
            lines.append(f"  bytes: failed ({type(e).__name__}: {e})")
    return lines


def _all_sidecars_exist(lines: list[str]) -> bool:
    return not any(ln.startswith("  dmrpp: missing") for ln in lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m virtualizarr_dggs.demo")
    ap.add_argument("--short-name", default=DEFAULT_SHORT_NAME)
    ap.add_argument("--temporal", nargs=2, metavar=("START", "END"), default=list(DEFAULT_TEMPORAL))
    ns = ap.parse_args(argv)
    lines = report(ns.short_name, (ns.temporal[0], ns.temporal[1]), fetch_json=_fetch_json, head=_head)
    print("\n".join(lines))
    return 0 if _all_sidecars_exist(lines) else 1
