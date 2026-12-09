import copy
import json
import sys
import types
import urllib.parse
import warnings
from pathlib import Path

import pytest

from virtual_swath_index.demo import inputs

FIXTURE = Path(__file__).parent / "fixtures" / "cmr_modis_a_l2p_20240615T0000.json"
NAME = "20240615000000-JPL-L2P_GHRSST-SSTskin-MODIS_A-N-v02.0-fv01.0"
DEMO_GRANULE_NAMES = (
    NAME,
    "20240615000500-JPL-L2P_GHRSST-SSTskin-MODIS_A-N-v02.0-fv01.0",
    "20240615001000-JPL-L2P_GHRSST-SSTskin-MODIS_A-N-v02.0-fv01.0",
)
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


def _collection_page(cmr_page, names):
    template = cmr_page["items"][0]
    items = []
    for name in names:
        item = copy.deepcopy(template)
        umm = item["umm"]
        old_name = umm["GranuleUR"]
        umm["GranuleUR"] = name
        for related in umm["RelatedUrls"]:
            related["URL"] = related["URL"].replace(old_name, name)
        for entry in umm["DataGranule"]["ArchiveAndDistributionInformation"]:
            if old_name in entry.get("Name", ""):
                entry["Name"] = entry["Name"].replace(old_name, name)
        items.append(item)
    return {"items": list(reversed(items))}


def test_find_demo_collection_returns_fixed_ids_in_time_order(cmr_page):
    page = _collection_page(cmr_page, (*DEMO_GRANULE_NAMES, "unrelated"))
    seen = []

    refs = inputs.find_demo_collection(fetch_json=lambda url: seen.append(url) or page)

    assert [ref.name for ref in refs] == list(DEMO_GRANULE_NAMES)
    assert len(seen) == 1
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(seen[0]).query)
    assert query["short_name"] == ["MODIS_A-JPL-L2P-v2019.0"]
    assert query["temporal"] == ["2024-06-15T00:00:00Z,2024-06-15T00:15:00Z"]


def test_find_demo_collection_reports_a_missing_fixed_granule(cmr_page):
    page = _collection_page(cmr_page, DEMO_GRANULE_NAMES[:2])

    with pytest.raises(LookupError, match=DEMO_GRANULE_NAMES[2]):
        inputs.find_demo_collection(fetch_json=lambda _: page)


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

    def boom(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO())

    monkeypatch.setattr(inputs, "_opener_open", boom)
    assert inputs._head("https://example.invalid/missing") == (404, None)


def test_default_head_issues_a_head_request_and_reads_content_length(monkeypatch):
    class Resp:
        status = 200
        headers = {"Content-Length": "21581098"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    seen = {}

    def fake_open(req, timeout):
        seen["method"] = req.get_method()
        return Resp()

    monkeypatch.setattr(inputs, "_opener_open", fake_open)
    assert inputs._head("https://example.invalid/x.nc") == (200, 21581098)
    assert seen["method"] == "HEAD"


def test_head_redirect_stays_head_on_every_python_version():
    import urllib.request

    newurl = "https://cloudfront.example/signed?x=1"
    req = urllib.request.Request("https://example.invalid/x.nc", method="HEAD")
    new = inputs._KeepHeadRedirect().redirect_request(req, None, 303, "See Other", {}, newurl)
    assert new.get_method() == "HEAD"
    assert new.full_url == newurl


def test_head_redirect_ignores_non_redirect_codes():
    import urllib.request

    req = urllib.request.Request("https://example.invalid/x.nc", method="HEAD")
    assert inputs._KeepHeadRedirect().redirect_request(req, None, 300, "Multiple", {}, "https://a/b") is None


def test_has_earthdata_credentials_reads_env_or_netrc(monkeypatch, tmp_path):
    for var in ("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "absent"))
    assert inputs.has_earthdata_credentials() is False

    netrc = tmp_path / "netrc"
    netrc.write_text("machine urs.earthdata.nasa.gov login u password p\n")
    monkeypatch.setenv("NETRC", str(netrc))
    assert inputs.has_earthdata_credentials() is True

    monkeypatch.setenv("NETRC", str(tmp_path / "absent"))
    monkeypatch.setenv("EARTHDATA_USERNAME", "u")
    assert inputs.has_earthdata_credentials() is False
    monkeypatch.setenv("EARTHDATA_PASSWORD", "p")
    assert inputs.has_earthdata_credentials() is True

    monkeypatch.delenv("EARTHDATA_USERNAME")
    monkeypatch.delenv("EARTHDATA_PASSWORD")
    monkeypatch.setenv("EARTHDATA_TOKEN", "t")
    assert inputs.has_earthdata_credentials() is True


def test_has_earthdata_credentials_is_false_for_undecodable_netrc(monkeypatch, tmp_path):
    for var in ("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    netrc = tmp_path / "netrc"
    netrc.write_bytes(b"\xff\xfe")
    monkeypatch.setenv("NETRC", str(netrc))
    assert inputs.has_earthdata_credentials() is False


class _Auth:
    def __init__(self, authenticated):
        self.authenticated = authenticated


def _fake_earthaccess(monkeypatch, **attrs):
    fake = types.ModuleType("earthaccess")
    fake.exceptions = types.ModuleType("earthaccess.exceptions")
    fake.exceptions.LoginStrategyUnavailable = type("LoginStrategyUnavailable", (Exception,), {})
    fake.exceptions.LoginAttemptFailure = type("LoginAttemptFailure", (Exception,), {})
    for k, v in attrs.items():
        setattr(fake, k, v)
    monkeypatch.setitem(sys.modules, "earthaccess", fake)
    monkeypatch.setitem(sys.modules, "earthaccess.exceptions", fake.exceptions)
    return fake


def test_open_virtual_raises_credentials_error_when_login_fails(monkeypatch, umm):
    _fake_earthaccess(monkeypatch, login=lambda **k: _Auth(False))
    with pytest.raises(inputs.CredentialsError, match="EARTHDATA_USERNAME"):
        inputs.open_virtual(inputs.GranuleRef.from_umm(umm))


def test_open_virtual_tries_environment_then_netrc_never_default_login(monkeypatch, umm):
    strategies = []
    fake = _fake_earthaccess(
        monkeypatch,
        search_data=lambda **kw: ["g"],
        virtualize=lambda g, **kw: "dataset",
    )

    def login(strategy):
        strategies.append(strategy)
        if strategy == "environment":
            raise fake.exceptions.LoginStrategyUnavailable()
        return _Auth(True)

    fake.login = login
    assert inputs.open_virtual(inputs.GranuleRef.from_umm(umm)) == "dataset"
    assert strategies == ["environment", "netrc"]


def test_open_virtual_raises_credentials_error_when_every_strategy_is_rejected(monkeypatch, umm):
    fake = _fake_earthaccess(monkeypatch)

    def login(strategy):
        raise fake.exceptions.LoginAttemptFailure()

    fake.login = login
    with pytest.raises(inputs.CredentialsError):
        inputs.open_virtual(inputs.GranuleRef.from_umm(umm))


def test_open_virtual_raises_lookup_error_when_cmr_returns_no_granule(monkeypatch, umm):
    _fake_earthaccess(monkeypatch, login=lambda **k: _Auth(True), search_data=lambda **kw: [])
    with pytest.raises(LookupError, match=NAME):
        inputs.open_virtual(inputs.GranuleRef.from_umm(umm))


def test_open_virtual_surfaces_earthaccess_hdf_fallback_warning_as_error(monkeypatch, umm):
    def virtualize(granules, **kw):
        warnings.warn("falling back", UserWarning)
        return "dataset"

    _fake_earthaccess(
        monkeypatch,
        login=lambda **k: _Auth(True),
        search_data=lambda **kw: ["g"],
        virtualize=virtualize,
    )
    with pytest.raises(UserWarning):
        inputs.open_virtual(inputs.GranuleRef.from_umm(umm))


def test_open_virtual_searches_by_name_and_virtualizes_indirect(monkeypatch, umm):
    calls = {}

    def search_data(**kw):
        calls["search"] = kw
        return ["granule"]

    def virtualize(granules, **kw):
        calls["virtualize"] = (granules, kw)
        return "dataset"

    _fake_earthaccess(
        monkeypatch,
        login=lambda **k: _Auth(True),
        search_data=search_data,
        virtualize=virtualize,
    )

    ref = inputs.GranuleRef.from_umm(umm)
    assert inputs.open_virtual(ref) == "dataset"
    assert calls["search"] == {"short_name": ref.short_name, "granule_name": ref.name}
    granules, kw = calls["virtualize"]
    assert granules == ["granule"]
    assert kw["access"] == "indirect"
    assert kw["parser"] == "DMRPPParser"
    assert kw["parallel"] is False


def test_open_virtual_reuses_discovery_record_without_second_cmr_search(monkeypatch, cmr_page):
    records = []
    ref = inputs.find_granules(inputs.DEFAULT_SHORT_NAME, ("start", "end"), limit=1,
                               fetch_json=lambda _: cmr_page)[0]
    _fake_earthaccess(
        monkeypatch, login=lambda **_: _Auth(True),
        search_data=lambda **_: pytest.fail("unexpected second CMR query"),
        virtualize=lambda granules, **_: records.extend(granules) or "dataset",
        DataGranule=lambda record: record,
    )
    assert inputs.open_virtual(ref) == "dataset"
    assert records == [cmr_page["items"][0]]


def test_open_virtual_does_not_hide_unrelated_deprecation_warnings(monkeypatch, umm):
    def virtualize(*args, **kwargs):
        warnings.warn("unrelated deprecation", DeprecationWarning)

    _fake_earthaccess(monkeypatch, login=lambda **_: _Auth(True),
                      search_data=lambda **_: ["g"], virtualize=virtualize)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(DeprecationWarning, match="unrelated"):
            inputs.open_virtual(inputs.GranuleRef.from_umm(umm))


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


TEMPORAL = ("2024-06-15T00:00:00Z", "2024-06-15T00:01:00Z")


def _no_credentials(monkeypatch):
    for var in ("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NETRC", "/nonexistent")


def test_report_lists_granule_sidecar_and_byte_reach_status(cmr_page, monkeypatch):
    _no_credentials(monkeypatch)
    heads = {HTTPS + ".dmrpp": (200, 37339), HTTPS: (200, 21581098)}
    findings = inputs.report(
        "MODIS_A-JPL-L2P-v2019.0",
        TEMPORAL,
        fetch_json=lambda url: cmr_page,
        head=lambda url: heads[url],
    )
    text = "\n".join(inputs.format_report("MODIS_A-JPL-L2P-v2019.0", TEMPORAL, findings))
    assert NAME in text
    assert "dmrpp: exists (37339 bytes)" in text
    assert "granule: exists (21581098 bytes)" in text
    assert "bytes: skipped (no Earthdata credentials)" in text


def test_report_marks_missing_sidecar_and_main_exits_nonzero(cmr_page, monkeypatch, capsys):
    _no_credentials(monkeypatch)
    monkeypatch.setattr(inputs, "_fetch_json", lambda url: cmr_page)
    monkeypatch.setattr(inputs, "_head", lambda url: (404, None))
    rc = inputs.main(["--temporal", *TEMPORAL])
    out = capsys.readouterr().out
    assert "dmrpp: missing (404)" in out
    assert rc == 1


def test_main_exits_zero_when_every_sidecar_exists(cmr_page, monkeypatch, capsys):
    _no_credentials(monkeypatch)
    monkeypatch.setattr(inputs, "_fetch_json", lambda url: cmr_page)
    monkeypatch.setattr(inputs, "_head", lambda url: (200, 5))
    assert inputs.main(["--temporal", *TEMPORAL]) == 0
    assert "dmrpp: exists (5 bytes)" in capsys.readouterr().out


def test_main_exits_nonzero_and_says_none_found_when_cmr_returns_no_granules(monkeypatch, capsys):
    _no_credentials(monkeypatch)
    monkeypatch.setattr(inputs, "_fetch_json", lambda url: {"items": []})
    assert inputs.main(["--temporal", *TEMPORAL]) == 1
    assert "granules: none found" in capsys.readouterr().out


def test_report_uses_open_fn_when_credentials_present(cmr_page):
    class DS:
        sizes = {"nj": 2030, "ni": 1354}

    findings = inputs.report(
        "MODIS_A-JPL-L2P-v2019.0",
        TEMPORAL,
        fetch_json=lambda url: cmr_page,
        head=lambda url: (200, 1),
        open_fn=lambda ref: DS(),
    )
    assert [f.bytes for f in findings] == ["ok (ni=1354 nj=2030)"]


def test_report_records_failed_open_as_finding_without_raising(cmr_page):
    def boom(ref):
        raise RuntimeError("no bytes")

    findings = inputs.report(
        "MODIS_A-JPL-L2P-v2019.0",
        TEMPORAL,
        fetch_json=lambda url: cmr_page,
        head=lambda url: (200, 1),
        open_fn=boom,
    )
    assert findings[0].bytes.startswith("failed (RuntimeError")
