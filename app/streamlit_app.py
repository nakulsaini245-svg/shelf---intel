"""Shelf Intelligence demo UI.   streamlit run app/streamlit_app.py

All logic lives in `api.service` (shared with the FastAPI app); this file only lays out controls and results.
Works with raw tables (APP_DATA_DIR / data/world_v1) or, for a deployed demo, from the committed app/assets bundle.
LLM keys (GEMINI_API_KEY / GROQ_API_KEY) are optional: env vars or Streamlit secrets. Without them the copilot runs on
deterministic templates and saved demo answers.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from api.service import ISSUE_LABEL, SIGNAL_NAMES, get_service  # noqa: E402
from app.charts import risk_bar, series_chart  # noqa: E402

st.set_page_config(page_title="Shelf Intelligence", page_icon="🧭", layout="wide")


def _secrets_to_env() -> None:
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "AGENT_PROVIDER_ORDER", "AGENT_LLM", "AGENT_GEMINI_MODEL", "AGENT_GROQ_MODEL"):
        try:
            if k in st.secrets and k not in os.environ:
                os.environ[k] = str(st.secrets[k])
        except Exception:                                   # no secrets file: fine, run offline
            return


@st.cache_resource(show_spinner="Loading data...")
def service():
    _secrets_to_env()
    return get_service()


@st.cache_data(show_spinner="Building today's brief...")
def cached_brief(as_of: int, _digest: str):
    return service().brief(as_of)


def show(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)                                          # avoid accumulating figures across reruns


def rs(x: float) -> str:
    return f"₹{x:,.0f}"


def render_answer(a: dict) -> None:
    badges = [":red-badge[abstained]" if a["abstained"] else ":green-badge[answered]",
              ":green-badge[grounded]" if a["grounded"] else ":red-badge[NOT grounded]",
              f":blue-badge[{a['generator']}]"]
    badges += [f":orange-badge[{w}]" for w in a["warnings"]]
    if a.get("cached"):
        badges.append(":gray-badge[cached]")
    st.markdown(" ".join(badges))
    st.markdown(a["text"])
    if a.get("fallback_reason"):
        st.caption(f"LLM not used: {a['fallback_reason']}")
    st.caption(f"{a['latency_ms']:.0f} ms · tokens in/out {a['tokens_in']}/{a['tokens_out']} · as of day {a['as_of']} · data {a['data_digest']}")
    ev = a["evidence"]
    with st.expander(f"Provenance: {len(ev)} evidence record(s)"):
        if not ev:
            st.write("No data was read to produce this answer (it was refused or served from the saved demo answers).")
        for e in ev:
            st.markdown(f"**[{e['id']}]** `{e['tool']}` · tables: {', '.join(e['tables']) or 'none'} · rows read: {e['row_count']} · "
                        f"as of day {e['as_of_day']}" + (f" · flags: {', '.join(e['flags'])}" if e["flags"] else ""))
            if e.get("sql"):
                st.code(e["sql"], language="sql")
            if e.get("note"):
                st.caption(e["note"])
            st.json(e["values"], expanded=False)


def sidebar(svc):
    m = svc.meta()
    st.sidebar.title("Shelf Intelligence")
    st.sidebar.caption("100% synthetic data. Results are simulator-conditional, not real-market performance.")
    h = svc.health()
    st.sidebar.markdown(f"**Mode:** {h['mode']}" + ("  \nraw tables loaded" if h["mode"] == "full" else "  \nsaved snapshot (raw tables not deployed)"))
    st.sidebar.markdown("**LLM:** " + (" → ".join(h["llm_providers"]) if h["llm_enabled"] else "offline (no API key): templates + saved demo answers"))
    as_of = st.sidebar.slider("As-of day (replay)", 0, svc.last_day, svc.last_day, help="Everything is computed online up to this day.")
    st.sidebar.caption(f"{svc.date_of(as_of)}")
    plats = ["All"] + m["platforms"]
    zones = {"All": None, **{v: int(k) for k, v in m["zones"].items()}}
    plat = st.sidebar.selectbox("Platform", plats)
    zone = st.sidebar.selectbox("Zone", list(zones))
    cat = st.sidebar.selectbox("Category (dominant among affected SKUs)", ["All"] + m["categories"])
    issue = st.sidebar.selectbox("Issue type", ["All"] + list(ISSUE_LABEL.values()))
    return dict(as_of=as_of, platform=None if plat == "All" else m["platforms"].index(plat), zone=zones[zone],
                category=None if cat == "All" else cat, issue=None if issue == "All" else issue)


def overview_tab(svc, f):
    dq = svc.dq_days(f["as_of"])
    recent = dq[dq["day_index"] >= f["as_of"] - 1] if len(dq) else dq
    if len(recent):
        st.warning("Scraping is degraded today in: " + "; ".join(f"{r.platform} {r.zone} (day {r.day_index}, {r.fail_rate:.0%} failed)"
                                                                    for r in recent.itertuples())
                   + ". Scraped availability, price and ad numbers for these cells are partial; incidents there are marked ⚠.")
    o = svc.overview(**f)
    c = st.columns(4)
    c[0].metric("Incidents detected", o["n_incidents"])
    c[1].metric("Worth acting on", o["n_act"], help="Estimated net benefit > 0 after assumed intervention cost.")
    c[2].metric("Est. revenue at risk", rs(o["est_lost_rs"]), help="Sum of per-incident online estimates; cost and recoverable share are assumptions.")
    c[3].metric("Net benefit of actions", rs(o["net_benefit_act_rs"]))
    st.caption(f"As of day {o['as_of']} ({o['date']}). Per-incident bounds sum to {rs(o['est_lost_rs_low'])} to {rs(o['est_lost_rs_high'])} "
               f"(not a joint interval). {o['n_low_confidence']} incident(s) have low data confidence.")
    df = svc.incidents_df(**f)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Ranked incidents")
        show(risk_bar(df, 10))
    with right:
        st.subheader("What to do today")
        b = cached_brief(f["as_of"], svc.store.digest)
        render_answer(b)
    if len(df):
        view = pd.DataFrame({
            "Rank": df["rank"], "Platform": df["platform"], "Zone": df["zone"], "Category": df["category"], "Issue": df["issue_type"],
            "First flagged": df["first_date"], "Est. loss": df["est_lost_rs"].map(rs),
            "Range": [f"{rs(a)} to {rs(b)}" for a, b in zip(df["est_lost_rs_low"], df["est_lost_rs_high"])],
            "Cost (assumed)": df["intervention_cost_rs"].map(rs), "Net benefit": df["net_benefit_rs"].map(rs),
            "Recommendation": df["recommendation"], "Data confidence": df["data_confidence"],
            "Most affected SKUs (units lost)": df["top_skus"].map(svc.sku_text)})
        st.dataframe(view, hide_index=True)
    else:
        st.info("No incidents for these filters at this as-of day.")


def explorer_tab(svc, f):
    m = svc.meta()
    sigs = {m["signals"][k]["label"]: k for k in SIGNAL_NAMES}
    c = st.columns(4)
    label = c[0].selectbox("Signal", list(sigs))
    sig = sigs[label]
    plat_i = c[1].selectbox("Platform ", m["platforms"], index=f["platform"] or 0)
    zone_names = {v: int(k) for k, v in m["zones"].items()}
    default_zone = list(zone_names.values()).index(f["zone"]) if f["zone"] is not None else 0
    zone = zone_names[c[2].selectbox("Zone ", list(zone_names), index=default_zone)]
    keys = svc.signal_keys(sig)
    key = None
    if keys:
        key = {v: k for k, v in keys.items()}[c[3].selectbox("Subcategory" if sig.startswith("price") else "Competitor brand", list(keys.values()))]
    plat = m["platforms"].index(plat_i)
    d0 = st.slider("Window start (day)", 0, max(f["as_of"] - 7, 0), 0)
    df = svc.series(sig, plat, zone, key, f["as_of"], d0)
    overlay = svc.series("price_all", plat, zone, key, f["as_of"], d0) if sig == "price" else None
    unit = m["signals"][sig]["unit"]
    show(series_chart(df, f"{label}: {plat_i}, {m['zones'][str(zone)] if str(zone) in m['zones'] else zone}"
                           + (f", {keys[key]}" if keys else ""), unit, f["as_of"], m["signals"][sig]["banded"], overlay,
                           "Incl. promo rows (gap = promo-driven price shift)"))
    st.caption("Shaded orange = scrape degraded (values partial, treat as unreliable); grey = public festival calendar; "
               "red dots = alarms that survived data-quality and calendar gates. Focal sell-out is first-party and unaffected by scraping.")
    dq = svc.dq_days(f["as_of"])
    cell = dq[(dq["platform_idx"] == plat) & (dq["zone_id"] == zone) & (dq["day_index"] >= d0)] if len(dq) else dq
    if len(cell):
        st.warning("Degraded scrape days in this cell: " + ", ".join(f"day {r.day_index} ({r.fail_rate:.0%} failed)" for r in cell.itertuples()))
    else:
        st.success("No scrape degradation detected for this platform and zone in the window.")
    al = df[df["alarm"]]
    if len(al):
        st.markdown("**Alarm days**")
        st.dataframe(al[["day", "date", "value", "expected", "lo", "hi"]].round(3), hide_index=True)


def copilot_tab(svc, f):
    h = svc.health()
    if h["llm_enabled"]:
        st.info(f"LLM wording via {' → '.join(h['llm_providers'])}. Every answer is checked against the evidence; ungrounded text is replaced by the deterministic template.")
    else:
        st.info("Offline mode: no LLM key configured. Answers come from deterministic tools and templates"
                + (" and saved demo answers." if h["mode"] == "snapshot" else "."))
    if h["mode"] == "snapshot":
        st.caption("Snapshot mode: raw tables are not deployed, so the copilot can answer the saved demo questions, top incidents and the brief; it will say so otherwise.")
    st.session_state.setdefault("messages", [])
    cols = st.columns(3)
    pending = None
    for i, q in enumerate(svc.meta()["demo_questions"][:6]):
        if cols[i % 3].button(q, key=f"demo{i}"):
            pending = q
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_answer(msg["answer"])
    q = st.chat_input("Ask about incidents, availability, price, ad share, scrape health, or `SQL: select ...`") or pending
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        with st.spinner("Querying the data..."):
            a = svc.ask(q, f["as_of"])
        with st.chat_message("assistant"):
            render_answer(a)
        st.session_state["messages"] += [{"role": "user", "content": q}, {"role": "assistant", "answer": a}]


def main() -> None:
    svc = service()
    f = sidebar(svc)
    st.title("Quick-commerce shelf intelligence")
    st.caption("Dairy, 3 platforms, 8 zones, 90 simulated days. Detects availability, price and ad-visibility incidents, ranks them by revenue at risk "
               "versus intervention cost, and flags days when scraping makes the data unreliable.")
    t1, t2, t3 = st.tabs(["Overview & daily brief", "Shelf & anomaly explorer", "Grounded copilot"])
    with t1:
        overview_tab(svc, f)
    with t2:
        explorer_tab(svc, f)
    with t3:
        copilot_tab(svc, f)


main()
