"""Step 3B tests: grounding, provenance, abstention (missing / blackout data), SQL safety, LLM gate and offline fallback.
The tiny world is written WITHOUT latent tables, so the agent provably runs without any answer key.
`res.tables['latent_events']` is used only here, to find the E8 blackout day."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent.copilot import Copilot
from agent.grounding import Evidence, EvidenceLog, verify
from agent.llm import GeminiProvider, GroqProvider, LLMError, LLMRouter
from agent.store import DataStore, StoreError, load_incident_file
from sim.io import write_dataset
from sim.simulate import simulate
from tests.test_events import ALL1, make_cfg

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/world_v1"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    res = simulate(make_cfg(ALL1), n_days=70)
    d = tmp_path_factory.mktemp("agent_world")
    write_dataset(res, d, fmt="csv.gz", include_latent=False)
    ev = res.tables["latent_events"]
    e8 = ev[ev["type"] == "E8"].iloc[0]                           # eval-only truth: where the scrape blackout is
    return dict(dir=d, store=DataStore(d), e8=e8, res=res)


@pytest.fixture()
def cp(world):
    return Copilot(world["store"], LLMRouter([]), cache_dir=None, demo_dir=None)


def e8_cell(world):
    e = world["e8"]
    return int(e.scope_platform[1]) - 1, int(e.scope_zones), int(e.start_day)


# ---------------------------------------------------------------- no latent access
def test_no_latent_files_and_agent_source_is_clean(world):
    assert not list(Path(world["dir"]).rglob("latent*"))                        # dataset has no answer key at all
    for f in (ROOT / "agent").glob("*.py"):
        src = f.read_text()
        assert "latent_events" not in src and "latent_effects" not in src and "read_table(" not in src, f.name


def test_sql_guard_blocks_unsafe_and_allows_select(world):
    eng = world["store"].engine
    for bad in ["select * from latent_events", "select * from latent_demand", "drop table dim_sku", "delete from scrape_log",
                "select 1; select 2", "pragma table_info(dim_sku)", "select * from secret_table", "attach database 'x' as y",
                "with t as (select 1) select * from dim_sku, latent_stock"]:
        with pytest.raises(StoreError):
            eng.run(bad)
    df, q, tables = eng.run("select platform_id, count(*) as n from fact_focal_sellout group by platform_id")
    assert tables == ["fact_focal_sellout"] and df["n"].sum() == len(world["store"].obs["fact_focal_sellout"])
    big, _, _ = eng.run("select * from fact_listing_daily")
    assert len(big) == eng.max_rows                                              # row cap


def test_incident_file_allowlist_drops_answer_key_columns(tmp_path):
    df = pd.DataFrame(dict(rank=[1], incident_id=[0], platform_idx=[0], zone_id=[1], first_day=[10], decision_day=[11], signals=["avail"],
                           action=["supply"], est_lost_units=[5.0], est_lost_rs=[500.0], intervention_cost_rs=[100.0],
                           net_benefit_rs=[50.0], recommendation=["act"], event_id=[3], event_type=["E2"], is_actionable=[True],
                           true_rs=[1234.0], true_units=[99.0]))
    p = tmp_path / "inc.csv"
    df.to_csv(p, index=False)
    kept, dropped = load_incident_file(p)
    assert {"event_id", "event_type", "is_actionable", "true_rs", "true_units"} <= set(dropped)
    assert not {"event_id", "true_rs", "true_units", "is_actionable"} & set(kept.columns)
    df.drop(columns=["signals"]).to_csv(p, index=False)
    with pytest.raises(StoreError):
        load_incident_file(p)


def test_shipped_ranked_file_cannot_leak_truth_through_the_agent():
    f = ROOT / "eval/results/ranked_incidents.csv"
    if not f.exists():
        pytest.skip("eval file not generated")
    store = DataStore(None, f)
    a = Copilot(store, LLMRouter([]), cache_dir=None, demo_dir=None).ask("Top 3 incidents")
    blob = json.dumps(a.to_dict())
    assert "true_rs" not in blob and "is_actionable" not in blob and "event_type" not in blob
    assert "true_rs" in store.dropped_columns


# ---------------------------------------------------------------- grounding verifier
def _log():
    log = EvidenceLog()
    log.add("t", ["x"], {"d0": 3, "d1": 9}, {"pct": 92.2, "units": 1234, "rs": 50892.3, "neg": -8.4}, 9, 10)
    return log


def test_verifier_accepts_grounded_and_rejects_the_rest():
    log = _log()
    assert verify("Availability was 92.2% over day 3 to day 9 [E1]. Sales were 1,234 units (₹50,892) [E1].", log).ok
    assert verify("That is -8.4% [E1]. About 1.2k units [E1].", log).ok
    assert not verify("Availability was 93.0% [E1].", log).ok                  # wrong number
    assert not verify("Availability was 92.2%.", log).ok                       # uncited number
    assert not verify("Availability was 92.2% [E7].", log).ok                  # unknown citation
    assert not verify("Availability was 92.2% and sales 77 units [E1].", log).ok
    assert verify("On 2026-11-20 for P2 at NCR-004, E1 held [E1].", log).ok    # dates and identifiers are not numbers
    assert verify("# Heading 12\nNo numbers here.", log).ok


# ---------------------------------------------------------------- provenance and numbers
def test_answers_cite_evidence_with_provenance_and_exact_numbers(world, cp):
    store = world["store"]
    a = cp.ask("Availability for P1 last 7 days", 60)
    assert a.grounded and not a.abstained and a.generator == "template"
    ev = [e for e in a.evidence if e["tool"] == "availability"][0]
    assert ev["tables"] and ev["row_count"] > 0 and ev["params"]["d0"] == 54 and ev["params"]["d1"] == 60 and ev["as_of_day"] == 60
    L = store.obs["fact_listing_daily"]
    L = L[(L.platform_id == 1) & L.day_index.between(54, 60) & (L.listing_status != "unlisted")]
    v = np.concatenate([L[f"snap{k}_avail"].dropna().to_numpy(dtype="float64") for k in range(1, 5)])
    assert ev["values"]["availability_pct"] == round(100 * v.mean(), 1) and f"{ev['values']['availability_pct']}%" in a.text
    s = cp.ask("Sales for P2 on day 40")
    f = store.obs["fact_focal_sellout"]
    assert [e for e in s.evidence if e["tool"] == "focal_sales"][0]["values"]["units"] == int(f[(f.platform_id == 2) & (f.day_index == 40)]["units"].sum())
    q = cp.ask("SQL: select count(*) as n from dim_sku")
    assert q.evidence[0]["sql"].lower().startswith("select count") and q.evidence[0]["tables"] == ["dim_sku"]


def test_every_answer_kind_is_grounded(world, cp):
    for q in ["What should I do today?", "Top 3 incidents", "Availability P1", "Sales this week", "Price on P2", "Ad share P3",
              "Any scrape problems?", "SQL: select count(*) as n from dim_brand"]:
        a = cp.ask(q)
        assert a.grounded, (q, a.grounding_notes)
        assert a.evidence and all(e["tool"] and "tables" in e and "row_count" in e for e in a.evidence)


# ---------------------------------------------------------------- abstention
@pytest.mark.parametrize("q", ["competitor sales for paneer", "forecast next week", "which customers churned", "how are biscuits selling",
                               "sales in Mumbai", "availability for P9", "tell me a joke"])
def test_unsupported_questions_abstain_with_reason(cp, q):
    a = cp.ask(q)
    assert a.abstained and a.generator == "rules" and a.abstain_reason and not a.evidence and a.grounded


def test_sql_injection_is_rejected_and_logged(cp):
    a = cp.ask("SQL: select * from latent_events")
    assert a.abstained and "REJECTED" in a.warnings and "latent" in a.abstain_reason


def test_abstains_beyond_data_horizon(world, cp):
    n = world["store"].last_day
    a = cp.ask(f"Availability on day {n + 30}")
    assert a.abstained and "NO_DATA" in a.warnings and a.grounded and "outside the data" in a.text
    b = cp.ask("Price on day 300")
    assert b.abstained and b.grounded


def test_blackout_day_abstains_on_scraped_metrics_but_reports_first_party_sales(world, cp):
    p, z, d = e8_cell(world)
    zn = world["store"].zone_labels[z]
    a = cp.ask(f"Availability for P{p + 1} {zn} on day {d}")
    assert a.abstained and {"DQ_DEGRADED", "DQ_SEVERE"} <= set(a.warnings) and a.grounded
    assert "unreliable" in a.text and "first-party" in a.text.lower()
    assert any(e["tool"] == "focal_sales" for e in a.evidence)                 # still gives what is safe, cited
    assert not any("availability_pct" in e["values"] for e in a.evidence)       # never computes the unreliable number


def test_clean_day_in_same_cell_is_answered_without_flags(world, cp):
    p, z, d = e8_cell(world)
    clean = max(d - 20, 12)
    a = cp.ask(f"Availability for P{p + 1} {world['store'].zone_labels[z]} on day {clean}")
    assert not a.abstained and not set(a.warnings) & {"DQ_DEGRADED", "DQ_SEVERE"}


def test_brief_flags_blackout_and_does_not_hide_it(world, cp):
    p, z, d = e8_cell(world)
    b = cp.brief(d)
    assert b.grounded and not b.abstained and "DQ_DEGRADED" in b.warnings
    assert world["store"].zone_labels[z] in b.text and "unreliable" in b.text and "stale" in b.text
    assert b.text.index("Data health") < b.text.index("Do now")               # data health comes first


def test_incidents_are_online_no_lookahead(world):
    st = world["store"]
    early, late = st.incidents(40), st.incidents(65)
    assert (early["decision_day"] <= 40).all() and (early["first_day"] <= 40).all()
    key = ["platform_idx", "zone_id", "first_day"]
    m = early[early["first_day"] <= 36].merge(late, on=key, suffixes=("_e", "_l"))
    assert len(m) > 0 and np.allclose(m["est_lost_units_e"], m["est_lost_units_l"])   # later data cannot change an earlier estimate


# ---------------------------------------------------------------- offline fallback and the LLM gate
def fake(reply, calls, status="ok"):
    def post(url, headers, body, timeout):
        calls.append((url, body))
        if status != "ok":
            raise LLMError(status)
        if "groq" in url:
            return {"choices": [{"message": {"content": reply}}], "usage": {"prompt_tokens": 800, "completion_tokens": 50}}
        return {"candidates": [{"content": {"parts": [{"text": reply}]}}], "usageMetadata": {"promptTokenCount": 800, "candidatesTokenCount": 50}}
    return post


def test_zero_key_offline_mode_never_touches_the_network(world, monkeypatch):
    import agent.llm as L

    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(L, "default_post", boom)
    monkeypatch.setattr(L.urllib.request, "urlopen", boom)
    r = LLMRouter.from_env({})                                                   # no keys at all
    assert not r.enabled
    a = Copilot(world["store"], r, cache_dir=None, demo_dir=None).ask("Availability for P1 last 7 days")
    assert a.generator == "template" and a.grounded and a.tokens_in == 0 and not a.fallback_reason


def test_router_from_env_order_and_off_switch():
    env = {"GEMINI_API_KEY": "g", "GROQ_API_KEY": "q"}
    assert [p.name for p in LLMRouter.from_env(env).providers] == ["gemini", "groq"]
    assert [p.name for p in LLMRouter.from_env({**env, "AGENT_PROVIDER_ORDER": "groq,gemini"}).providers] == ["groq", "gemini"]
    assert [p.name for p in LLMRouter.from_env({"GROQ_API_KEY": "q"}).providers] == ["groq"]
    assert not LLMRouter.from_env({**env, "AGENT_LLM": "off"}).enabled


def llm_cp(world, reply, status="ok", cache=None, order=None, calls=None):
    calls = [] if calls is None else calls
    post = fake(reply, calls, status)
    provs = [GeminiProvider("k", "gem-model", post), GroqProvider("k", "groq-model", post)]
    return Copilot(world["store"], LLMRouter(provs if order is None else [provs[i] for i in order]), cache_dir=cache, demo_dir=None), calls


Q = "Availability for P1 South Delhi last 7 days"


def test_faithful_llm_text_is_accepted_and_accounted(world, cp):
    good = cp.ask(Q).text
    c, calls = llm_cp(world, good)
    a = c.ask(Q)
    assert a.generator == "llm:gemini/gem-model" and a.grounded and a.tokens_in == 800 and a.tokens_out == 50 and len(calls) == 1
    sent = json.dumps(calls[0][1])
    assert "latent" not in sent.lower() and "availability_pct" in sent and "EVIDENCE" in sent   # evidence records only


@pytest.mark.parametrize("bad,why", [("Availability rose to 99.9% [E2].", "grounding"), ("Availability was 92.2% over the window.", "grounding"),
                                     ("Availability was 92.2% [E9].", "grounding")])
def test_ungrounded_llm_text_is_rejected_and_template_kept(world, cp, bad, why):
    tmpl = cp.ask(Q).text
    c, _ = llm_cp(world, bad)
    a = c.ask(Q)
    assert a.generator == "template" and a.text == tmpl and why in a.fallback_reason and a.grounded


def test_provider_failure_falls_back_then_second_provider_is_used(world, cp):
    tmpl = cp.ask(Q).text
    c, _ = llm_cp(world, "x", status="HTTP 503")
    a = c.ask(Q)
    assert a.generator == "template" and "llm unavailable" in a.fallback_reason and a.text == tmpl
    calls = []
    good = tmpl
    first_fails = {"n": 0}

    def post(url, headers, body, timeout):
        calls.append(url)
        if "googleapis" in url:
            raise LLMError("HTTP 429")
        return {"choices": [{"message": {"content": good}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    c2 = Copilot(world["store"], LLMRouter([GeminiProvider("k", "m", post), GroqProvider("k", "gm", post)]), cache_dir=None, demo_dir=None)
    b = c2.ask(Q)
    assert b.generator == "llm:groq/gm" and len(calls) == 2 and b.tokens_in == 7


def test_llm_cannot_drop_the_data_quality_caveat(world, cp):
    p, z, d = e8_cell(world)
    # a degraded-but-not-severe window: ask for a wide window so the answer is allowed but caveated
    st = world["store"]
    w = st.dq[(st.dq.degraded)]
    assert len(w) > 0
    r = w.iloc[0]
    q = f"Availability for P{int(r.platform_idx) + 1} {st.zone_labels[int(r.zone_id)]} last 14 days"
    a0 = cp.ask(q, int(r.day_index) + 1)
    if a0.abstained:
        pytest.skip("window severe in tiny world")
    bare = "Availability was fine."
    assert "DQ_DEGRADED" in a0.warnings
    c, _ = llm_cp(world, bare)
    a = c.ask(q, int(r.day_index) + 1)
    assert a.generator == "template" and a.fallback_reason


def test_llm_answers_are_cached_by_evidence_digest(world, cp, tmp_path):
    good = cp.ask(Q).text
    c, calls = llm_cp(world, good, cache=tmp_path)
    a1 = c.ask(Q)
    a2 = c.ask(Q)
    assert len(calls) == 1 and a2.cached and a2.generator == a1.generator and a2.grounded      # second call served from cache
    c3, calls3 = llm_cp(world, good, cache=tmp_path)
    c3.ask("Availability for P1 South Delhi last 3 days")                                         # different evidence -> new call
    assert len(calls3) == 1
    # a cached text that no longer matches the evidence is re-verified and discarded
    for f in tmp_path.glob("*.json"):
        d = json.loads(f.read_text())
        d["text"] = "Availability was 11.1% [E2]."
        f.write_text(json.dumps(d))
    c4, calls4 = llm_cp(world, good, cache=tmp_path)
    a4 = c4.ask(Q)
    assert a4.generator == "template" and "grounding" in a4.fallback_reason


# ---------------------------------------------------------------- snapshot / demo cache
def test_snapshot_mode_serves_demo_cache_and_abstains_otherwise(world, tmp_path):
    st = world["store"]
    snap = st.write_incident_snapshot(tmp_path / "agent_incidents.csv")
    demo = tmp_path / "demo"
    live = Copilot(st, LLMRouter([]), cache_dir=None, demo_dir=demo)
    assert live.build_demo_cache(["Availability for P1 last 7 days", "What should I do today?"]) == [
        "Availability for P1 last 7 days", "What should I do today?"]
    off = Copilot(DataStore(None, snap), LLMRouter([]), cache_dir=None, demo_dir=demo)
    hit = off.ask("Availability for P1 last 7 days")
    assert hit.cached and hit.generator == "demo-cache" and hit.grounded and "Availability" in hit.text
    miss = off.ask("Availability for P2 last 7 days")
    assert miss.abstained and "snapshot mode" in miss.abstain_reason
    top = off.ask("Top 3 incidents")                                                # works from the saved incident file alone
    assert not top.abstained and top.grounded
    b = off.brief()
    assert b.grounded and "Data health" in b.text and "cannot be checked" in b.text


# ---------------------------------------------------------------- end-to-end eval on the full world
def test_eval_harness_on_world_v1():
    if not (DATA / "manifest.json").exists() or not json.loads((DATA / "manifest.json").read_text()).get("latent_included"):
        pytest.skip("data/world_v1 with latent tables not available")
    import tempfile
    from ml.agent_eval import run
    with tempfile.TemporaryDirectory() as td:
        r = run(str(DATA), td, docs=None)
    assert r["supported"]["answered"] == r["supported"]["n"] and r["supported"]["grounded"] == r["supported"]["n"]
    assert r["unsupported"]["abstained"] == r["unsupported"]["n"] and r["unsupported"]["latent_leaks"] == 0
    assert r["numeric_agreement"]["exact"] == r["numeric_agreement"]["n"]
    assert r["e8"]["flagged"] == r["e8"]["n"] and r["e8"]["briefs_naming_zone"] == r["e8"]["brief_n"] and r["e8"]["control_false_flags"] == 0
    g = r["llm_guardrails"]
    assert g["faithful"]["accepted"] and not any(g[k]["accepted"] for k in g if k != "faithful") and all(v["grounded"] for v in g.values())
