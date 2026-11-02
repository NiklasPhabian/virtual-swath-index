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


def test_probe_reports_existing_object_with_size(umm):
    ref = inputs.GranuleRef.from_umm(umm)
    calls = []

    def fake_head(url):
        calls.append(url)
        return 200, 37339

    p = inputs.probe(ref.dmrpp_url, head=fake_head)
    assert calls == [HTTPS + ".dmrpp"]
    assert p.exists is True
    assert p.size == 37339
    assert p.status == 200


def test_probe_reports_missing_object_as_404_without_raising():
    p = inputs.probe("https://example.invalid/x.nc.nope", head=lambda url: (404, None))
    assert p.exists is False
    assert p.status == 404
    assert p.size is None


def test_default_head_turns_http_error_into_status(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    def boom(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO())

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert inputs._head("https://example.invalid/missing") == (404, None)


def test_default_head_issues_a_head_request_and_reads_content_length(monkeypatch):
    import urllib.request

    class Resp:
        status = 200
        headers = {"Content-Length": "21581098"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    seen = {}

    def fake_urlopen(req, timeout):
        seen["method"] = req.get_method()
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert inputs._head("https://example.invalid/x.nc") == (200, 21581098)
    assert seen["method"] == "HEAD"


def test_has_earthdata_credentials_reads_env_or_netrc(monkeypatch, tmp_path):
    monkeypatch.delenv("EARTHDATA_USERNAME", raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "absent"))
    assert inputs.has_earthdata_credentials() is False

    netrc = tmp_path / "netrc"
    netrc.write_text("machine urs.earthdata.nasa.gov login u password p\n")
    monkeypatch.setenv("NETRC", str(netrc))
    assert inputs.has_earthdata_credentials() is True

    monkeypatch.setenv("NETRC", str(tmp_path / "absent"))
    monkeypatch.setenv("EARTHDATA_USERNAME", "u")
    assert inputs.has_earthdata_credentials() is True


def test_open_virtual_raises_credentials_error_when_login_fails(monkeypatch, umm):
    import sys
    import types

    class Auth:
        authenticated = False

    fake = types.ModuleType("earthaccess")
    fake.login = lambda *a, **k: Auth()
    monkeypatch.setitem(sys.modules, "earthaccess", fake)
    with pytest.raises(inputs.CredentialsError, match="EARTHDATA_USERNAME"):
        inputs.open_virtual(inputs.GranuleRef.from_umm(umm))


def test_open_virtual_searches_by_name_and_virtualizes_indirect(monkeypatch, umm):
    import sys
    import types

    class Auth:
        authenticated = True

    calls = {}
    fake = types.ModuleType("earthaccess")
    fake.login = lambda *a, **k: Auth()

    def search_data(**kw):
        calls["search"] = kw
        return ["granule"]

    def virtualize(granules, **kw):
        calls["virtualize"] = (granules, kw)
        return "dataset"

    fake.search_data = search_data
    fake.virtualize = virtualize
    monkeypatch.setitem(sys.modules, "earthaccess", fake)

    ref = inputs.GranuleRef.from_umm(umm)
    assert inputs.open_virtual(ref) == "dataset"
    assert calls["search"] == {"short_name": ref.short_name, "granule_name": ref.name}
    granules, kw = calls["virtualize"]
    assert granules == ["granule"]
    assert kw["access"] == "indirect"
    assert kw["parser"] == "DMRPPParser"


@pytest.mark.network
def test_modis_a_l2p_sidecar_opens_as_virtual_dataset_with_swath_geolocation():
    refs = inputs.find_granules(
        inputs.DEFAULT_SHORT_NAME, ("2024-06-15T00:00:00Z", "2024-06-15T00:01:00Z"), limit=1
    )
    assert refs and refs[0].name == NAME
    assert inputs.probe(refs[0].dmrpp_url).exists
    ds = inputs.open_virtual(refs[0])
    assert set(ds.dims) >= {"ni", "nj"}
    for v in ("lat", "lon", "sea_surface_temperature"):
        assert v in ds.variables
        assert ds[v].shape[-2:] == (ds.sizes["nj"], ds.sizes["ni"])


def test_report_lists_granule_sidecar_and_byte_reach_status(cmr_page, monkeypatch):
    monkeypatch.delenv("EARTHDATA_USERNAME", raising=False)
    monkeypatch.setenv("NETRC", "/nonexistent")
    heads = {HTTPS + ".dmrpp": (200, 37339), HTTPS: (200, 21581098)}
    lines = inputs.report(
        "MODIS_A-JPL-L2P-v2019.0",
        ("2024-06-15T00:00:00Z", "2024-06-15T00:01:00Z"),
        fetch_json=lambda url: cmr_page,
        head=lambda url: heads[url],
    )
    text = "\n".join(lines)
    assert NAME in text
    assert "dmrpp: exists (37339 bytes)" in text
    assert "granule: exists (21581098 bytes)" in text
    assert "bytes: skipped (no Earthdata credentials)" in text


def test_report_marks_missing_sidecar_and_main_exits_nonzero(cmr_page, monkeypatch, capsys):
    monkeypatch.delenv("EARTHDATA_USERNAME", raising=False)
    monkeypatch.setenv("NETRC", "/nonexistent")
    monkeypatch.setattr(inputs, "_fetch_json", lambda url: cmr_page)
    monkeypatch.setattr(inputs, "_head", lambda url: (404, None))
    rc = inputs.main(["--temporal", "2024-06-15T00:00:00Z", "2024-06-15T00:01:00Z"])
    out = capsys.readouterr().out
    assert "dmrpp: missing (404)" in out
    assert rc == 1


def test_report_uses_open_fn_when_credentials_present(cmr_page, monkeypatch):
    monkeypatch.setenv("EARTHDATA_USERNAME", "u")

    class DS:
        sizes = {"nj": 2030, "ni": 1354}

    lines = inputs.report(
        "MODIS_A-JPL-L2P-v2019.0",
        ("2024-06-15T00:00:00Z", "2024-06-15T00:01:00Z"),
        fetch_json=lambda url: cmr_page,
        head=lambda url: (200, 1),
        open_fn=lambda ref: DS(),
    )
    assert any("bytes: ok" in ln and "nj=2030" in ln and "ni=1354" in ln for ln in lines)
