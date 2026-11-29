"""Zero-LLM rendering. Every numeric sentence carries an [E#] citation; `grounding.verify` checks them."""
from __future__ import annotations

from .grounding import Evidence, EvidenceLog
from .nlu import Intent

ABSTAIN_HELP = ("I can answer: a daily action brief, top incidents by revenue at risk, availability, focal-brand sales, price position, "
                "sponsored-slot share and scrape data quality (optionally for one platform P1-P3 and one zone), or a read-only `SQL:` query.")


def rs(x: float) -> str:
    return f"₹{x:,.0f}"


def where(p: dict) -> str:
    plat, zone = p.get("platform"), p.get("zone")
    return "all platforms and zones" if not plat and not zone else ", ".join(x for x in (plat, zone) if x) if plat and zone else (plat or zone)


def win(p: dict) -> str:
    return f"day {p['d0']}" if p["d0"] == p["d1"] else f"day {p['d0']} to day {p['d1']}"


def caveat(ev: Evidence, log: EvidenceLog) -> list[str]:
    out = []
    dq = log.get(ev.params.get("dq_ref", "")) if ev.params.get("dq_ref") else None
    if "DQ_DEGRADED" in ev.flags and dq is not None:
        out.append(f"Caution: scraping was degraded on {dq.values['n_degraded_cell_days']} platform-zone-day(s) in this window "
                   f"[{dq.id}], so this reflects successful reads only and may be biased.")
    return out


def abstain_text(reason: str, extra: str = "") -> str:
    return f"I can't answer that reliably: {reason}." + (f" {extra}" if extra else "")


def availability(ev, log):
    v, p = ev.values, ev.params
    t = [f"Availability for {where(p)} over {win(p)} was {v['availability_pct']}% [{ev.id}], from {v['n_observations']} successful snapshot "
         f"reads; {v['na_share_pct']}% of reads failed and were excluded, not counted as out-of-stock [{ev.id}]."]
    return "\n".join(t + caveat(ev, log))


def sales(ev, log):
    v, p = ev.values, ev.params
    t = [f"The focal brand sold {v['units']} units ({rs(v['gmv_rs'])} GMV) in {where(p)} over {win(p)} [{ev.id}]."]
    if "units_vs_prior_week_pct" in v:
        t.append(f"That is {v['units_vs_prior_week_pct']:+.1f}% versus the same days a week earlier ({v['prior_week_units']} units) [{ev.id}].")
    t.append("This comes from the first-party sell-out feed, which scraping failures do not affect.")
    return "\n".join(t)


def price(ev, log):
    v, p = ev.values, ev.params
    t = [f"Over {win(p)} in {where(p)}, the focal brand's mean shelf price was {rs(v['focal_mean_price_cur_rs'])} "
         f"({v.get('focal_price_change_pct', 0):+.1f}% vs a week earlier) and competitors' was {rs(v['competitor_mean_price_cur_rs'])} "
         f"({v.get('competitor_price_change_pct', 0):+.1f}%) [{ev.id}], from {v['n_price_reads']} successful price reads [{ev.id}]."]
    t.append("This is a mean over whatever SKUs were scraped, not a like-for-like price index.")
    return "\n".join(t + caveat(ev, log))


def ad_share(ev, log):
    v, p = ev.values, ev.params
    t = [f"The focal brand held {v['focal_sponsored_share_pct']}% of sponsored search slots in {where(p)} over {win(p)} "
         f"({v['focal_share_change_pp']:+.1f} points vs a week earlier) [{ev.id}], out of {v['sponsored_slots']} sponsored slots [{ev.id}]."]
    if "top_competitor" in v:
        t.append(f"The largest competitor was {v['top_competitor']} at {v['top_competitor_share_pct']}% "
                 f"({v['top_competitor_share_change_pp']:+.1f} points) [{ev.id}].")
    return "\n".join(t + caveat(ev, log))


def data_quality(ev, log):
    v, p = ev.values, ev.params
    t = [f"Scrape failure rate in {where(p)} over {win(p)} was {v['fail_rate_pct']}% across {v['attempts']} attempts, against a typical "
         f"{v['typical_fail_rate_pct']}% [{ev.id}]."]
    if v.get("n_degraded_cell_days"):
        t.append(f"{v['n_degraded_cell_days']} platform-zone-day(s) were degraded [{ev.id}]:")
        for d in v["degraded"]:
            t.append(f"- {d['platform']}, {d['zone']}, day {d['day']}: {d['fail_rate_pct']}% of scrapes failed [{ev.id}]")
        t.append("Scraped availability, price and ad metrics for those cells are unreliable; first-party sales are unaffected.")
    else:
        t.append(f"No platform-zone-day crossed the degradation threshold [{ev.id}].")
    t.append("Limit: scrapes that were silently stale but logged as successful cannot be detected from the logs.")
    return "\n".join(t)


def incident_lines(ev, log, limit=None) -> list[str]:
    v = ev.values
    items = [v[k] for k in sorted((k for k in v if k.startswith("item")), key=lambda s: int(s[4:]))][:limit]
    out = []
    for it in items:
        out.append(f"- Rank {it['rank']}: {it['platform']}, {it['zone']}, first flagged day {it['first_day']} ({it['signals']}): estimated loss "
                   f"{rs(it['est_lost_rs'])} (range {rs(it['est_lost_rs_low'])} to {rs(it['est_lost_rs_high'])}), assumed cost "
                   f"{rs(it['intervention_cost_rs'])}, net {rs(it['net_benefit_rs'])}; suggested action: {it['action']}; "
                   f"recommendation: {it['recommendation']} [{ev.id}].")
        if it["top_skus"]:
            out.append(f"  Most affected SKUs: {it['top_skus']} [{ev.id}].")
        if it["data_confidence"] == "low":
            out.append("  Data confidence is low here because scraping was degraded; verify the data before acting.")
        elif it["data_confidence"] == "unknown":
            out.append("  Data-quality status is unknown for this incident (not checked in the saved file).")
    return out


def top_incidents(ev, log, causal=False):
    v, p = ev.values, ev.params
    t = [f"As of day {p['as_of']}, {v['n_incidents']} incident(s) were detected in {where(p)}; {v['n_act']} look worth acting on after "
         f"assumed intervention cost [{ev.id}]."]
    t += incident_lines(ev, log)
    t.append("Cost and recoverable-share figures are assumptions, not measurements.")
    if causal:
        t.append("These are the signals that moved; they do not establish the cause.")
    return "\n".join(t)


def sql(ev, log):
    v = ev.values
    t = [f"The query returned {v['n_rows']} row(s) [{ev.id}]."]
    for k in sorted((k for k in v if k.startswith("row")), key=lambda s: int(s[3:]))[:5]:
        t.append("- " + ", ".join(f"{c}={x:.2f}" if isinstance(x, float) else f"{c}={x}" for c, x in v[k].items()) + f" [{ev.id}]")
    return "\n".join(t)
