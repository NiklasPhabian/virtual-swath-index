"""Discovery and verification of MODIS-Aqua L2P inputs for the demo (spec §5, §5.1)."""

from __future__ import annotations

import json
import posixpath
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass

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
