import json
from pathlib import Path

import pytest

from virtualizarr_dggs.demo import inputs

FIXTURE = Path(__file__).parent / "fixtures" / "cmr_modis_a_l2p_20240615T0000.json"
NAME = "20240615000000-JPL-L2P_GHRSST-SSTskin-MODIS_A-N-v02.0-fv01.0"
HTTPS = (
    "https://archive.podaac.earthdata.nasa.gov/podaac-ops-cumulus-protected/"
    f"MODIS_A-JPL-L2P-v2019.0/{NAME}.nc"
)


@pytest.fixture
def cmr_page():
    return json.loads(FIXTURE.read_text())


@pytest.fixture
def umm(cmr_page):
    return cmr_page["items"][0]["umm"]


def test_granule_ref_from_umm_picks_https_data_url_s3_url_and_size(umm):
    ref = inputs.GranuleRef.from_umm(umm)
    assert ref.short_name == "MODIS_A-JPL-L2P-v2019.0"
    assert ref.name == NAME
    assert ref.https_url == HTTPS
    assert ref.s3_url == f"s3://podaac-ops-cumulus-protected/MODIS_A-JPL-L2P-v2019.0/{NAME}.nc"
    assert ref.size == 21581098


def test_dmrpp_url_is_https_data_url_plus_suffix(umm):
    ref = inputs.GranuleRef.from_umm(umm)
    assert ref.dmrpp_url == HTTPS + ".dmrpp"


def test_size_is_none_when_distribution_info_lacks_the_data_file(umm):
    umm["DataGranule"]["ArchiveAndDistributionInformation"] = [
        e for e in umm["DataGranule"]["ArchiveAndDistributionInformation"] if e["Name"].endswith(".md5")
    ]
    assert inputs.GranuleRef.from_umm(umm).size is None


def test_from_umm_rejects_record_without_https_data_url(umm):
    umm["RelatedUrls"] = [r for r in umm["RelatedUrls"] if r["Type"] != "GET DATA"]
    with pytest.raises(ValueError, match=NAME):
        inputs.GranuleRef.from_umm(umm)


def test_find_granules_builds_cmr_query_and_returns_refs(cmr_page):
    seen = []

    def fake_fetch(url):
        seen.append(url)
        return cmr_page

    refs = inputs.find_granules(
        "MODIS_A-JPL-L2P-v2019.0",
        ("2024-06-15T00:00:00Z", "2024-06-15T00:01:00Z"),
        limit=3,
        fetch_json=fake_fetch,
    )
    assert [r.name for r in refs] == [NAME]
    assert len(seen) == 1
    assert seen[0].startswith(inputs.CMR_GRANULES + "?")
    assert "short_name=MODIS_A-JPL-L2P-v2019.0" in seen[0]
    assert "temporal=2024-06-15T00%3A00%3A00Z%2C2024-06-15T00%3A01%3A00Z" in seen[0]
    assert "page_size=3" in seen[0]
