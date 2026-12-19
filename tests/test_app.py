"""Step 4A smoke tests: service layer, FastAPI endpoints, Streamlit app, charts, assets.

Real frameworks are used when installed (TestClient / streamlit.testing AppTest); otherwise tests/_stubs.py lets the same entry points
execute here. Snapshot-mode tests use the committed app/assets bundle + eval/results/ranked_incidents.csv, i.e. exactly how a deployed demo runs."""
from __future__ import annotations

import importlib
import json
import runpy
import sys
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from api import assets as assets_mod  # noqa: E402
from api.service import SIGNAL_NAMES, Service, set_service  # noqa: E402
from app.charts import risk_bar, series_chart  # noqa: E402
from tests import _stubs  # noqa: E402
from tests.test_events import ALL1, make_cfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAVE_ST = importlib.util.find_spec("streamlit") is not None
HAVE_FA = importlib.util.find_spec("fastapi") is not None
HAVE_HTTPX = importlib.util.find_spec("httpx") is not None
TRUTH = ("true_rs", "true_units", "is_actionable", "event_id", "event_type", "latent_")

needs_assets = pytest.mark.skipif(not (ROOT / "app/assets/series.csv.gz").exists() or not (ROOT / "eval/results/ranked_incidents.csv").exists(),
                                  reason="run `python -m api.assets` and the ML pipeline first")


def no_truth(obj) -> bool:
    s = json.dumps(obj, default=str)
    return not any(t in s for t in TRUTH)


@pytest.fixture(scope="module")
def snap():
    s = Service(None, cache_dir=None)
    set_service(s)
    yield s
    set_service(None)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from sim.io import write_dataset
    from sim.simulate import simulate
    res = simulate(make_cfg(ALL1), n_days=70)
    d = tmp_path_factory.mktemp("app_world")
    write_dataset(res, d, fmt="csv.gz", include_latent=False)
    e8 = res.tables["latent_events"].query("type == 'E8'").iloc[0]           # test-only truth: where the blackout is
    svc = Service(d, assets_dir=tmp_path_factory.mktemp("assets"), cache_dir=None)
    return dict(svc=svc, e8=(int(e8.scope_platform[1]) - 1, int(e8.scope_zones), int(e8.start_day)), dir=d)


# ---------------------------------------------------------------- requirements
def test_requirements_pin_framework_versions():
    req = (ROOT / "requirements.txt").read_text()
    assert "streamlit>=1.67.0" in req and "fastapi>=0.165.0" in req and "uvicorn" in req and "matplotlib" in req


# ---------------------------------------------------------------- service (snapshot mode = how the demo is deployed)
@needs_assets
def test_snapshot_service_health_meta_and_no_truth_leak(snap):
    h = snap.health()
    assert h["mode"] == "snapshot" and h["status"] == "ok" and h["n_days"] == 90 and not h["llm_enabled"] and "templates" in h["fallback"]
    m = snap.meta()
    assert m["platforms"] == ["P1", "P2", "P3"] and len(m["zones"]) == 8 and "paneer" in m["categories"] and m["demo_questions"]
    assert no_truth(snap.incidents_df().to_dict("records")) and no_truth(snap.overview())
    assert "true_rs" in snap.store.dropped_columns                                      # the eval file's answer key was dropped on read


@needs_assets
def test_incident_filters_and_totals_are_consistent(snap):
    allx = snap.incidents_df()
    assert len(allx) == 38 and allx["net_benefit_rs"].is_monotonic_decreasing
    p1 = snap.incidents_df(platform=0)
    assert set(p1["platform"]) == {"P1"} and len(p1) < len(allx)
    z = snap.incidents_df(zone=0)
    assert set(z["zone"]) == {"South Delhi"}
    cat = snap.incidents_df(category="milk")
    assert set(cat["category"]) == {"milk"}
    assert set(snap.incidents_df(issue="Availability / supply")["issue_type"]) == {"Availability / supply"}
    assert set(snap.incidents_df(recommendation="act")["recommendation"]) == {"act"}
    o = snap.overview()
    assert o["n_incidents"] == len(allx) and o["n_act"] == int((allx["recommendation"] == "act").sum())
    assert o["est_lost_rs"] == pytest.approx(allx["est_lost_rs"].sum()) and sum(r["est_lost_rs"] for r in o["by_zone"]) == pytest.approx(o["est_lost_rs"])
    assert snap.overview(platform=0, zone=0)["n_incidents"] == len(snap.incidents_df(platform=0, zone=0))


@needs_assets
def test_asof_replay_hides_the_future(snap):
    early = snap.incidents_df(as_of=45)
    assert len(early) < len(snap.incidents_df()) and (early["decision_day"] <= 45).all() and (early["first_day"] <= 45).all()
    assert snap.series("avail", 0, 0, as_of=30)["day"].max() == 30
    dq50 = snap.dq_days(as_of=50)
    assert len(dq50) == 3 and dq50["day_index"].max() <= 50 and len(snap.dq_days(as_of=40)) == 0      # blackouts at 43-45; later ones not yet visible


@needs_assets
def test_low_confidence_flag_marks_incidents_in_degraded_cells(snap):
    df = snap.incidents_df()
    dq = snap.dq_df[snap.dq_df["degraded"]]
    for r in df[df["data_confidence"] == "low"].itertuples():
        hit = dq[(dq["platform_idx"] == r.platform_idx) & (dq["zone_id"] == r.zone_id)]
        assert ((hit["day_index"] >= r.first_day - 1) & (hit["day_index"] <= snap.last_day)).any()
    assert (df["data_confidence"] == "low").any()


@needs_assets
def test_explorer_series_has_ordered_bands_and_flags_the_blackout(snap):
    for sig in SIGNAL_NAMES:
        keys = snap.signal_keys(sig)
        s = snap.series(sig, 1, 2, key=next(iter(keys), None))
        assert len(s) > 60 and s["day"].is_monotonic_increasing and {"value", "expected", "lo", "hi", "alarm", "dq_degraded"} <= set(s.columns)
    b = snap.series("avail", 1, 2).dropna(subset=["lo"])
    assert len(b) > 40 and (b["lo"] <= b["expected"]).all() and (b["expected"] <= b["hi"]).all()
    assert set(snap.series("avail", 1, 2).query("dq_degraded")["day"]) == {68, 69, 70}                    # P2 West Delhi blackout days
    assert not snap.series("avail", 0, 0)["dq_degraded"].any()
    with pytest.raises(KeyError):
        snap.series("bogus", 0, 0)


@needs_assets
def test_copilot_offline_fallback_and_abstention_badges(snap):
    a = snap.ask("What are the top 5 incidents by revenue at risk?")
    assert a["grounded"] and not a["abstained"] and a["generator"] in ("template", "demo-cache") and a["evidence"] and a["evidence"][0]["tables"]
    d = snap.ask("What is availability for P1 over the last 7 days?")
    assert d["generator"] == "demo-cache" and d["cached"] and d["grounded"]
    m = snap.ask("What is availability for P2 over the last 7 days?")                                     # not saved, raw tables absent
    assert m["abstained"] and "snapshot mode" in m["abstain_reason"] and m["grounded"]
    u = snap.ask("competitor sales for paneer")
    assert u["abstained"] and u["generator"] == "rules"
    br = snap.brief()
    assert br["grounded"] and "What to do today" in br["text"] and "Data health" in br["text"]
    assert no_truth([a, d, m, u, br])


# ---------------------------------------------------------------- assets builder + full mode on a tiny world
def test_assets_are_observed_only_and_flag_the_blackout(tiny):
    svc = tiny["svc"]
    b = assets_mod.build(svc.store)
    s, dq = b["series"], b["dq"]
    assert not any("latent" in c for c in s.columns) and no_truth(b["dims"])
    p, z, d = tiny["e8"]
    assert ((dq["platform_idx"] == p) & (dq["zone_id"] == z) & (dq["day_index"] == d) & dq["degraded"]).any()
    assert s.query("signal == 'scrape' and platform_idx == @p and zone_id == @z and day == @d")["dq_degraded"].all()
    ok = s.dropna(subset=["lo"])
    assert (ok["lo"] <= ok["hi"]).all() and set(s["signal"]) == set(SIGNAL_NAMES)


def test_full_mode_brief_and_copilot_flag_stale_missing_scrapes(tiny):
    svc = tiny["svc"]
    p, z, d = tiny["e8"]
    assert svc.mode == "full" and svc.health()["mode"] == "full"
    zone = svc.dims["zones"][str(z)]
    br = svc.brief(d)
    assert br["grounded"] and "DQ_DEGRADED" in br["warnings"] and zone in br["text"] and "unreliable" in br["text"]
    a = svc.ask(f"Availability for P{p + 1} {zone} on day {d}")
    assert a["abstained"] and {"DQ_DEGRADED", "DQ_SEVERE"} <= set(a["warnings"]) and a["evidence"] and a["grounded"]
    ok = svc.ask("SQL: select count(*) as n from dim_sku")
    assert ok["evidence"][0]["sql"] and ok["grounded"]
    bad = svc.ask("SQL: select * from latent_events")
    assert bad["abstained"] and "REJECTED" in bad["warnings"]
    df = svc.incidents_df()
    assert len(df) == len(svc.incidents_df(platform=None)) and {"platform", "zone", "category"} <= set(df.columns)


# ---------------------------------------------------------------- charts
@needs_assets
def test_charts_render_with_dq_spans_and_interval(snap):
    import matplotlib.pyplot as plt
    fig = series_chart(snap.series("avail", 1, 2), "t", "share", 89)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert any("Scrape degraded" in t for t in labels) and any("Conformal" in t for t in labels)
    assert len(fig.axes[0].patches) >= 2                                             # festival + degraded spans
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.tell() > 5000
    early = series_chart(snap.series("avail", 1, 2), "t", "share", 40)               # replay cut-off: no degraded span yet
    assert not any("Scrape degraded" in t.get_text() for t in (early.axes[0].get_legend().get_texts() if early.axes[0].get_legend() else []))
    rb = risk_bar(snap.incidents_df(), 10)
    assert len(rb.axes[0].patches) >= 10
    empty = risk_bar(snap.incidents_df(platform=0, zone=7, category="chaach"), 10)
    assert empty is not None
    plt.close("all")


# ---------------------------------------------------------------- FastAPI (real if installed, stub otherwise)
@pytest.fixture()
def api(snap):
    if not HAVE_FA:
        _stubs.install_fastapi_stub()
    sys.modules.pop("api.main", None)
    m = importlib.import_module("api.main")
    yield m
    sys.modules.pop("api.main", None)
    if not HAVE_FA:
        sys.modules.pop("fastapi", None)


@needs_assets
def test_api_routes_registered_and_payloads_are_clean(api):
    if not HAVE_FA:
        assert {("GET", p) for p in ["/health", "/meta", "/overview", "/incidents", "/series", "/dq", "/brief"]} | {("POST", "/ask")} <= set(api.app.routes)
    out = [api.health(), api.meta(), api.overview(None, None, None, None, None),
           api.incidents(None, None, None, None, None, None, 5), api.series("avail", 1, 2, None, None, 0),
           api.data_quality(None), api.brief(None), api.ask(api.AskRequest(question="Top 3 incidents"))]
    assert out[0]["status"] == "ok" and out[1]["platforms"] and out[2]["n_incidents"] == 38
    assert out[3]["total"] == 38 and len(out[3]["items"]) == 5 and out[3]["items"][0]["rank"] == 1
    pts = out[4]["points"]
    assert out[4]["n"] == len(pts) and any(p["dq_degraded"] for p in pts) and "expected" in pts[0]
    assert out[5]["n_degraded_cell_days"] == 7 and out[5]["severe"] == 5
    assert out[6]["grounded"] and out[7]["grounded"] and out[7]["evidence"]
    assert no_truth(out)
    json.dumps(out)                                                                  # fully JSON-serialisable (no NaN objects)


@needs_assets
def test_api_filters_and_validation_errors(api):
    p1 = api.incidents(None, 0, None, None, None, "act", 50)
    assert p1["total"] > 0 and all(i["platform"] == "P1" and i["recommendation"] == "act" for i in p1["items"])
    assert api.incidents(45, None, None, None, None, None, 1000)["total"] < 38
    HTTPException = sys.modules["fastapi"].HTTPException
    for call in (lambda: api.incidents(500, None, None, None, None, None, 5), lambda: api.incidents(None, 9, None, None, None, None, 5),
                 lambda: api.incidents(None, None, 99, None, None, None, 5), lambda: api.incidents(None, None, None, None, None, "maybe", 5),
                 lambda: api.series("nope", 0, 0, None, None, 0), lambda: api.brief(999)):
        with pytest.raises(HTTPException) as e:
            call()
        assert e.value.status_code == 422


def test_api_reports_503_when_nothing_is_built(api, monkeypatch):
    from agent.store import StoreError
    monkeypatch.setattr(api, "get_service", lambda: (_ for _ in ()).throw(StoreError("no data")))
    with pytest.raises(sys.modules["fastapi"].HTTPException) as e:
        api.health()
    assert e.value.status_code == 503


@needs_assets
@pytest.mark.skipif(not (HAVE_FA and HAVE_HTTPX), reason="fastapi/httpx not installed")
def test_api_over_http_with_testclient(snap):
    from fastapi.testclient import TestClient
    import api.main as m
    c = TestClient(m.app)
    assert c.get("/health").json()["mode"] == "snapshot"
    assert c.get("/incidents", params={"platform": 0, "limit": 3}).json()["total"] > 0
    assert c.get("/incidents", params={"platform": 9}).status_code == 422
    r = c.post("/ask", json={"question": "Top 3 incidents"})
    assert r.status_code == 200 and r.json()["grounded"]
    assert c.post("/ask", json={"question": "x"}).status_code == 422
    assert c.get("/series", params={"signal": "avail", "platform": 1, "zone": 2}).json()["n"] > 60


# ---------------------------------------------------------------- Streamlit
def run_app(chat=None, pressed=None, as_of=None, choose=None):
    stub = _stubs.StubSt(chat, pressed, as_of, choose)
    _stubs.install_streamlit(stub)
    try:
        runpy.run_path(str(ROOT / "app/streamlit_app.py"), run_name="streamlit_app")
    finally:
        sys.modules.pop("streamlit", None)
    return stub


@needs_assets
@pytest.mark.skipif(HAVE_ST, reason="real streamlit installed: AppTest covers this")
def test_streamlit_script_runs_all_three_tabs_with_stub(snap):
    st = run_app()
    assert st.calls["tabs"][0] == ["Overview & daily brief", "Shelf & anomaly explorer", "Grounded copilot"]
    assert len(st.calls["pyplot"]) == 2 and len(st.calls["metric"]) == 4 and st.calls["dataframe"]
    md = st.texts("markdown")
    assert "What to do today" in md and ":green-badge[grounded]" in md and ":blue-badge[" in md
    assert "offline" in " ".join(str(c[0][0]) for c in st.calls["info"]).lower() or "offline" in md.lower()       # offline mode is visible
    assert not st.calls["warning"] and not st.calls["error"]                                                       # no degraded scraping on day 89
    assert no_truth(md)


@needs_assets
@pytest.mark.skipif(HAVE_ST, reason="real streamlit installed: AppTest covers this")
def test_streamlit_data_health_banner_on_blackout_day_with_stub(snap):
    st = run_app(as_of=69)                                          # P2 West Delhi scrape blackout is days 68-70
    warn = " ".join(str(c[0][0]) for c in st.calls["warning"])
    assert "West Delhi" in warn and "degraded" in warn.lower() and "partial" in warn
    assert "DQ_DEGRADED" in st.texts("markdown") and "unreliable" in st.texts("markdown")
    assert len(st.calls["pyplot"]) == 2


@needs_assets
@pytest.mark.skipif(HAVE_ST, reason="real streamlit installed: AppTest covers this")
def test_streamlit_explorer_handles_every_signal_and_key_selector(snap):
    labels = [v["label"] for v in snap.meta()["signals"].values()]
    assert len(labels) == 7
    for lab in labels:
        st = run_app(choose={"Signal": lab, "Platform": "P2", "Zone": "West Delhi"})
        assert len(st.calls["pyplot"]) == 2 and not st.calls["error"], lab
    st = run_app(choose={"Signal": labels[5], "Competitor brand": snap.signal_keys("share")[sorted(snap.signal_keys("share"))[1]], "Platform": "P3"})
    assert len(st.calls["pyplot"]) == 2                                                           # share signal with a non-default brand
    st = run_app(choose={"Signal": labels[2], "Subcategory": "paneer"})
    assert len(st.calls["pyplot"]) == 2                                                           # price signal with promo overlay


@needs_assets
@pytest.mark.skipif(HAVE_ST, reason="real streamlit installed: AppTest covers this")
def test_streamlit_chat_shows_answer_badges_and_provenance_with_stub(snap):
    st = run_app(chat="What is availability for P2 over the last 7 days?")                       # not in demo cache -> must abstain
    md = st.texts("markdown")
    assert "red-badge[abstained]" in md and "snapshot mode" in md and "Provenance" in str(st.calls["expander"])
    st2 = run_app(chat="What are the top 5 incidents by revenue at risk?")
    assert "green-badge[answered]" in st2.texts("markdown") and st2.calls["json"]                 # evidence values rendered
    st3 = run_app(pressed={"What is availability for P1 over the last 7 days?"})
    assert "gray-badge[cached]" in st3.texts("markdown") and "demo-cache" in st3.texts("markdown")


@needs_assets
@pytest.mark.skipif(not HAVE_ST, reason="streamlit not installed")
def test_streamlit_apptest_real_framework(snap):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=90).run()
    assert not at.exception and len(at.tabs) == 3 and len(at.metric) >= 4
    at.chat_input[0].set_value("What are the top 5 incidents by revenue at risk?").run()
    assert not at.exception and any("incident" in m.value.lower() for m in at.markdown)


def test_streamlit_script_runs_on_tiny_full_world_with_blackout_chat(tiny):
    """Full mode (raw tables): brief + explorer + a chat question about the blackout cell-day."""
    if HAVE_ST:
        pytest.skip("real streamlit installed")
    svc = tiny["svc"]
    set_service(svc)
    try:
        p, z, d = tiny["e8"]
        st = run_app(chat=f"Availability for P{p + 1} {svc.dims['zones'][str(z)]} on day {d}")
        md = st.texts("markdown")
        assert "red-badge[abstained]" in md and "orange-badge[DQ_SEVERE]" in md and "I can't answer that reliably" in md
        assert len(st.calls["pyplot"]) == 2 and not st.calls["error"]
    finally:
        set_service(None)
