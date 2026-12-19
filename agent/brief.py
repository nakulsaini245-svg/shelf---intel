"""'What to do today' daily action brief. Deterministic; every number is cited; weak data is flagged, not hidden."""
from __future__ import annotations

from . import templates as T
from .grounding import EvidenceLog
from .store import DataStore
from . import tools

LOOKBACK_DAYS = 5          # an incident is "recent" if first flagged within this many days of the as-of day


def build(store: DataStore, log: EvidenceLog, as_of: int) -> tuple[str, dict]:
    lines = [f"# What to do today: {store.date_of(as_of)} (day {as_of})", ""]
    meta = {"sections": [], "n_act": 0, "n_monitor": 0, "degraded_cells": 0, "low_confidence": 0}
    # 1. data health first: it decides how far to trust everything below
    lines.append("## 1. Data health")
    dq_ev = None
    if store.has_dq:
        dq_ev = tools.data_quality(store, log, None, None, as_of - 1, as_of).evidence
        deg = [d for d in dq_ev.values.get("degraded", []) if d["day"] in (as_of - 1, as_of)]
        meta["degraded_cells"] = len(deg)
        if deg:
            lines.append(f"Scraping is degraded in {len(deg)} platform-zone-day(s) over the last two days [{dq_ev.id}]:")
            for d in deg:
                lines.append(f"- {d['platform']}, {d['zone']}, day {d['day']}: {d['fail_rate_pct']}% of scrapes failed [{dq_ev.id}]")
            lines.append("Action: treat scraped availability, price and ad numbers for these cells as unreliable until the scraper recovers; "
                         "do not escalate stockout or price alerts from them. First-party sales are unaffected.")
        else:
            lines.append(f"No scrape degradation detected on the last two days (failure rate {dq_ev.values['fail_rate_pct']}%) [{dq_ev.id}].")
    else:
        lines.append("Scrape health is not available in this snapshot, so data health cannot be checked; incident estimates below are from a saved snapshot.")
    lines.append("Limit: scrapes that were silently stale but logged as successful cannot be detected from the logs.")
    # 2. actions
    inc = tools.top_incidents(store, log, as_of, k=10, lookback=LOOKBACK_DAYS)
    ev = inc.evidence
    items = [ev.values[k] for k in sorted((k for k in ev.values if k.startswith("item")), key=lambda s: int(s[4:]))]
    act = [i for i in items if i["recommendation"] == "act"]
    mon = [i for i in items if i["recommendation"] != "act"]
    meta.update(n_act=len(act), n_monitor=len(mon), low_confidence=sum(i["data_confidence"] == "low" for i in items))
    lines += ["", "## 2. Do now"]
    if act:
        lines.append(f"{len(act)} incident(s) first flagged in the last {LOOKBACK_DAYS} days are worth acting on after assumed cost [{ev.id}]:")
        lines += T.incident_lines(_view(ev, act), log)
    else:
        lines.append(f"No incident first flagged in the last {LOOKBACK_DAYS} days clears its assumed intervention cost [{ev.id}]." if ev.values["n_incidents"]
                     else f"No incidents were first flagged in the last {LOOKBACK_DAYS} days [{ev.id}].")
    lines += ["", "## 3. Watch list"]
    if mon:
        lines.append(f"{len(mon)} smaller incident(s) are below the cost threshold; keep monitoring [{ev.id}]:")
        lines += T.incident_lines(_view(ev, mon[:3], offset=len(act)), log)
    else:
        lines.append("Nothing on the watch list.")
    # 4. pulse
    lines += ["", "## 4. Pulse"]
    if store.has_data:
        s = tools.focal_sales(store, log, None, None, as_of - 6, as_of).evidence
        lines.append(f"Focal brand sold {s.values['units']} units ({T.rs(s.values['gmv_rs'])} GMV) over day {as_of - 6} to day {as_of}"
                     + (f", {s.values['units_vs_prior_week_pct']:+.1f}% versus the prior week" if "units_vs_prior_week_pct" in s.values else "")
                     + f" [{s.id}].")
    else:
        lines.append("Sales pulse unavailable without raw tables.")
    lines += ["", "## 5. What this brief does not cover",
              "Competitor sales are not observed. Intervention costs and recoverable shares are assumptions. "
              "The detector flags changes; it does not establish their cause."]
    return "\n".join(lines), meta


def _view(ev, items, offset=0):
    """Evidence-shaped view of a subset of items so `templates.incident_lines` can render it (same id, same values)."""
    from copy import copy
    v = copy(ev)
    v.values = {f"item{n + 1}": {**it, "rank": offset + n + 1} for n, it in enumerate(items)}
    return v
