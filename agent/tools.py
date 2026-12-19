"""Deterministic query tools. Each tool reads observed data / ranked incidents only, appends one Evidence record to the log,
and returns an Outcome. Flags drive abstention and caveats downstream:
  NO_DATA          nothing to report for the request (empty window or beyond the data horizon)
  DQ_DEGRADED      scrape failure rate unusually high on >= 1 day of the window (values are partial)
  DQ_SEVERE        window-level scrape failure >= 50% -> scrape-derived metrics are NOT reported (abstain)
  FIRST_PARTY      metric comes from the first-party sell-out feed, unaffected by scraping
  LOW_CONFIDENCE   incident detected while scraping was degraded
Known limit: scrapes that were silently stale but logged "ok" are not observable from the logs, so they cannot be flagged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .grounding import Evidence, EvidenceLog
from .store import DataStore, StoreError

SEVERE_WINDOW = 0.50
MIN_OBS = 20


@dataclass
class Outcome:
    evidence: Evidence
    abstain: str | None = None


def _outside(d0: int, d1: int, store: DataStore, ev: Evidence, why: str = "") -> str:
    return (f"{why + '; ' if why else ''}the requested window (day {d0} to day {d1}) is outside the data, which covers day 0 to day "
            f"{store.last_day} [{ev.id}]")


def _cite(reason: str | None, ev: Evidence) -> str | None:
    return reason if not reason or "[E" in reason else f"{reason} [{ev.id}]"


def _scope(store: DataStore, platform: int | None, zone: int | None) -> dict:
    return {"platform": None if platform is None else store.platforms[platform],
            "zone": None if zone is None else store.zone_labels[zone]}


def _rows(store: DataStore, table: str, d0: int, d1: int, platform: int | None, zone: int | None) -> pd.DataFrame:
    df = store.obs[table]
    m = df["day_index"].between(d0, d1)
    if platform is not None:
        m &= df["platform_id"] == platform + 1
    if zone is not None:
        m &= df["pincode_id"].isin(store.zone_pincodes(zone))
    return df[m]


def data_quality(store: DataStore, log: EvidenceLog, platform: int | None, zone: int | None, d0: int, d1: int) -> Outcome:
    w = store.dq_window(platform, zone, d0, d1)
    flags, values = [], {}
    if w.empty:
        flags.append("NO_DATA")
        values["attempts"] = 0
    else:
        att, fail = int(w["attempts"].sum()), int(w["failed"].sum())
        values.update(attempts=att, failed=fail, fail_rate_pct=round(100.0 * fail / max(att, 1), 1),
                      typical_fail_rate_pct=round(100.0 * float(w["baseline"].median()), 1))
        deg = w[w["degraded"]].sort_values(["day_index", "platform_idx", "zone_id"])
        values["n_degraded_cell_days"] = int(len(deg))
        values["degraded"] = [{"platform": store.platforms[int(r.platform_idx)], "zone": store.zone_labels[int(r.zone_id)],
                               "day": int(r.day_index), "date": store.date_of(int(r.day_index)),
                               "fail_rate_pct": round(100.0 * r.fail_rate, 1)} for r in deg.head(10).itertuples()]
        if len(deg):
            flags.append("DQ_DEGRADED")
        if values["fail_rate_pct"] >= 100 * SEVERE_WINDOW:
            flags.append("DQ_SEVERE")
    ev = log.add("data_quality", ["scrape_log", "dim_location"], {**_scope(store, platform, zone), "d0": d0, "d1": d1},
                 values, as_of_day=d1, row_count=len(w), flags=flags,
                 note="failure = failed scrape attempts / attempts (unserviceable excluded); degraded = rate >= 20% and >= 3x its own typical rate")
    return Outcome(ev)


def _dq_gate(store, log, platform, zone, d0, d1, flags: list[str]) -> tuple[str | None, str]:
    """Add a data-quality evidence record; return (abstain reason or None, that record's id)."""
    o = data_quality(store, log, platform, zone, d0, d1)
    for f in o.evidence.flags:
        if f in ("DQ_DEGRADED", "DQ_SEVERE") and f not in flags:
            flags.append(f)
    if "DQ_SEVERE" in o.evidence.flags:
        return (f"scrape failure rate was {o.evidence.values['fail_rate_pct']}% in this window [{o.evidence.id}], "
                "so scraped availability/price/ad metrics would be unreliable"), o.evidence.id
    return None, o.evidence.id


def availability(store: DataStore, log: EvidenceLog, platform, zone, d0: int, d1: int) -> Outcome:
    flags: list[str] = []
    params = {**_scope(store, platform, zone), "d0": d0, "d1": d1}
    if d0 > store.last_day or d1 < 0 or d1 < d0:
        ev = log.add("availability", ["fact_listing_daily"], params, {"n_observations": 0, "last_day": store.last_day}, d1, 0, flags=["NO_DATA"])
        return Outcome(ev, _outside(d0, d1, store, ev))
    d1 = min(d1, store.last_day)
    params["d1"] = d1
    rows = _rows(store, "fact_listing_daily", d0, d1, platform, zone)
    rows = rows[rows["listing_status"] != "unlisted"]
    snaps = rows[[f"snap{k}_avail" for k in range(1, 5)]].to_numpy(dtype="float64", na_value=np.nan)
    n_all, ok = snaps.size, ~np.isnan(snaps)
    n_obs = int(ok.sum())
    values = {"n_observations": n_obs, "na_share_pct": round(100.0 * (1 - n_obs / max(n_all, 1)), 1)}
    if n_obs:
        values["availability_pct"] = round(100.0 * float(snaps[ok].mean()), 1)
        values["listed_sku_pincode_days"] = int(len(rows))
    reason, dq_id = _dq_gate(store, log, platform, zone, d0, d1, flags)
    params["dq_ref"] = dq_id
    if "DQ_SEVERE" in flags:                                   # unreliable number is withheld, not just un-shown
        values.pop("availability_pct", None)
    if n_obs < MIN_OBS:
        flags.append("NO_DATA")
        reason = reason or f"only {n_obs} successful availability observations in the window"
    ev = log.add("availability", ["fact_listing_daily", "dim_location"], params, values, d1, len(rows), flags=flags,
                 note="share of successful snapshot reads showing in-stock; failed scrapes (NA) are excluded, never counted as out-of-stock")
    return Outcome(ev, _cite(reason, ev))


def focal_sales(store: DataStore, log: EvidenceLog, platform, zone, d0: int, d1: int) -> Outcome:
    params = {**_scope(store, platform, zone), "d0": d0, "d1": d1}
    if d0 > store.last_day or d1 < 0 or d1 < d0:
        ev = log.add("focal_sales", ["fact_focal_sellout"], params, {"units": 0, "last_day": store.last_day}, d1, 0, flags=["NO_DATA"])
        return Outcome(ev, _outside(d0, d1, store, ev))
    d1 = min(d1, store.last_day)
    params["d1"] = d1
    cur = _rows(store, "fact_focal_sellout", d0, d1, platform, zone)
    prior = _rows(store, "fact_focal_sellout", d0 - 7, d1 - 7, platform, zone) if d0 - 7 >= 0 else cur.iloc[0:0]
    values = {"units": int(cur["units"].sum()), "gmv_rs": int(cur["gmv"].sum())}
    if len(prior):
        pu, pg = int(prior["units"].sum()), int(prior["gmv"].sum())
        values.update(prior_week_units=pu, prior_week_gmv_rs=pg)
        if pu > 0:
            values["units_vs_prior_week_pct"] = round(100.0 * (values["units"] - pu) / pu, 1)
    flags = ["FIRST_PARTY"] + ([] if len(cur) else ["NO_DATA"])
    ev = log.add("focal_sales", ["fact_focal_sellout", "dim_location"], params, values, d1, len(cur), flags=flags,
                 note="focal brand first-party sell-out; compared with the same days one week earlier")
    return Outcome(ev, None if len(cur) else "no focal sell-out rows in the window")


def _brand_of(store: DataStore) -> tuple[pd.Series, int]:
    sku, br = store.obs["dim_sku"], store.obs["dim_brand"]
    return sku.set_index("sku_id")["brand_id"], int(br.loc[br["is_focal"], "brand_id"].iloc[0])


def price_position(store: DataStore, log: EvidenceLog, platform, zone, d0: int, d1: int) -> Outcome:
    flags: list[str] = []
    params = {**_scope(store, platform, zone), "d0": d0, "d1": d1}
    if d0 > store.last_day or d0 - 7 < 0 or d1 < d0:
        ev = log.add("price_position", ["fact_listing_daily"], params, {"n_price_reads": 0, "last_day": store.last_day}, d1, 0, flags=["NO_DATA"])
        return Outcome(ev, _outside(d0, d1, store, ev, "prices need a full prior week of history inside the data"))
    d1 = min(d1, store.last_day)
    params["d1"] = d1
    brand, focal = _brand_of(store)
    cur, prior = (_rows(store, "fact_listing_daily", a, b, platform, zone) for a, b in ((d0, d1), (d0 - 7, d1 - 7)))
    values: dict = {}
    for tag, df in (("cur", cur), ("prior", prior)):
        df = df[df["price"].notna()]
        isf = brand.reindex(df["sku_id"]).to_numpy() == focal
        p = df["price"].to_numpy(dtype="float64")
        values[f"focal_mean_price_{tag}_rs"] = round(float(p[isf].mean()), 2) if isf.any() else None
        values[f"competitor_mean_price_{tag}_rs"] = round(float(p[~isf].mean()), 2) if (~isf).any() else None
    values["n_price_reads"] = int(cur["price"].notna().sum())
    for who in ("focal", "competitor"):
        a, b = values[f"{who}_mean_price_cur_rs"], values[f"{who}_mean_price_prior_rs"]
        if a and b:
            values[f"{who}_price_change_pct"] = round(100.0 * (a - b) / b, 1)
    reason, dq_id = _dq_gate(store, log, platform, zone, d0, d1, flags)
    params["dq_ref"] = dq_id
    if "DQ_SEVERE" in flags:
        values = {"n_price_reads": values["n_price_reads"]}
    if values["n_price_reads"] < MIN_OBS:
        flags.append("NO_DATA")
        reason = reason or "too few successful price reads in the window"
    ev = log.add("price_position", ["fact_listing_daily", "dim_sku", "dim_brand"], params, values, d1, len(cur), flags=flags,
                 note="mean shelf price of successful scrapes vs the same days one week earlier (mix of SKUs held implicit; not a like-for-like index)")
    return Outcome(ev, _cite(reason, ev))


def ad_share(store: DataStore, log: EvidenceLog, platform, zone, d0: int, d1: int) -> Outcome:
    flags: list[str] = []
    params = {**_scope(store, platform, zone), "d0": d0, "d1": d1}
    if d0 > store.last_day or d0 - 7 < 0 or d1 < d0:
        ev = log.add("ad_share", ["fact_search_visibility"], params, {"sponsored_slots": 0, "last_day": store.last_day}, d1, 0, flags=["NO_DATA"])
        return Outcome(ev, _outside(d0, d1, store, ev, "ad share needs a full prior week of history inside the data"))
    d1 = min(d1, store.last_day)
    params["d1"] = d1
    brand, focal = _brand_of(store)
    names = store.obs["dim_brand"].set_index("brand_id")["name"]
    out = {}
    for tag, (a, b) in (("cur", (d0, d1)), ("prior", (d0 - 7, d1 - 7))):
        v = _rows(store, "fact_search_visibility", a, b, platform, zone)
        v = v[v["is_sponsored"]]
        out[tag] = brand.reindex(v["sku_id"]).value_counts(normalize=True) if len(v) else pd.Series(dtype=float)
        out[tag + "_n"] = int(len(v))
    values = {"sponsored_slots": out["cur_n"], "prior_week_sponsored_slots": out["prior_n"],
              "focal_sponsored_share_pct": round(100.0 * float(out["cur"].get(focal, 0.0)), 1),
              "focal_sponsored_share_prior_pct": round(100.0 * float(out["prior"].get(focal, 0.0)), 1)}
    values["focal_share_change_pp"] = round(values["focal_sponsored_share_pct"] - values["focal_sponsored_share_prior_pct"], 1)
    comp = out["cur"].drop(labels=[focal], errors="ignore")
    if len(comp):
        top = comp.idxmax()
        pri = float(out["prior"].get(top, 0.0))
        values.update(top_competitor=str(names.loc[int(top)]), top_competitor_share_pct=round(100.0 * float(comp.max()), 1),
                      top_competitor_share_change_pp=round(100.0 * (float(comp.max()) - pri), 1))
    reason, dq_id = _dq_gate(store, log, platform, zone, d0, d1, flags)
    params["dq_ref"] = dq_id
    if "DQ_SEVERE" in flags:
        values = {"sponsored_slots": out["cur_n"]}
    if out["cur_n"] < MIN_OBS:
        flags.append("NO_DATA")
        reason = reason or "too few sponsored-slot observations in the window"
    ev = log.add("ad_share", ["fact_search_visibility", "dim_sku", "dim_brand"], params, values, d1, out["cur_n"], flags=flags,
                 note="share of sponsored search slots (positions 1,4,7) by brand vs the same days one week earlier")
    return Outcome(ev, _cite(reason, ev))


def _sku_text(store: DataStore, s: str) -> str:
    sku = store.obs["dim_sku"].set_index("sku_id")["name"] if store.has_data else None   # snapshot mode: ids only
    parts = []
    for tok in str(s).split(";"):
        if ":" in tok:
            i, v = tok.split(":")
            parts.append(f"{sku.loc[int(i)] if sku is not None and int(i) in sku.index else 'sku ' + i} (-{v} units)")
    return ", ".join(parts)


def top_incidents(store: DataStore, log: EvidenceLog, as_of: int, k: int = 5, platform=None, zone=None,
                  lookback: int | None = None) -> Outcome:
    inc = store.incidents(as_of)
    inc = inc[inc["decision_day"] <= as_of]
    if lookback is not None:
        inc = inc[inc["first_day"] >= as_of - lookback]
    if platform is not None:
        inc = inc[inc["platform_idx"] == platform]
    if zone is not None:
        inc = inc[inc["zone_id"] == zone]
    inc = inc.sort_values("net_benefit_rs", ascending=False)
    names = (lambda p: f"P{p + 1}")
    zl = store.zone_labels if store.has_labels else {}
    rows = {}
    for n, r in enumerate(inc.head(k).itertuples(), 1):
        rows[f"item{n}"] = dict(
            rank=n, incident_id=int(r.incident_id), platform=names(int(r.platform_idx)), zone=zl.get(int(r.zone_id), f"zone {r.zone_id}"),
            first_day=int(r.first_day), first_date=store.date_of(int(r.first_day)), signals=str(r.signals), action=str(r.action),
            est_lost_rs=round(float(r.est_lost_rs)), est_lost_rs_low=round(float(r.est_lost_rs_low)),
            est_lost_rs_high=round(float(r.est_lost_rs_high)), est_lost_units=round(float(r.est_lost_units)),
            intervention_cost_rs=round(float(r.intervention_cost_rs)), net_benefit_rs=round(float(r.net_benefit_rs)),
            recommendation=str(r.recommendation), data_confidence=str(r.data_confidence),
            top_skus=_sku_text(store, r.top_skus), top_pincode_ids=str(r.top_pincodes))
    flags = []
    if not len(inc):
        flags.append("NO_DATA")
    if any(v["data_confidence"] == "low" for v in rows.values()):
        flags.append("LOW_CONFIDENCE")
    values = {"n_incidents": int(len(inc)), "n_act": int((inc["recommendation"] == "act").sum()), "k": int(min(k, len(inc))), **rows}
    ev = log.add("top_incidents", ["incidents"] + (["fact_focal_sellout"] if store.has_data else []),
                 {**_scope(store, platform, zone), "as_of": as_of, "k": k, "lookback_days": lookback}, values, as_of, len(inc), flags=flags,
                 note="ranked by estimated net benefit = recoverable share x estimated lost Rs - assumed intervention cost (assumptions, not measured)")
    return Outcome(ev, None if len(inc) else "no incidents detected in scope as of this day")


def run_sql(store: DataStore, log: EvidenceLog, query: str) -> Outcome:
    try:
        df, q, tables = store.engine.run(query)
    except StoreError as e:
        ev = log.add("sql", [], {"query": query[:300]}, {"rows": 0}, None, 0, flags=["REJECTED"], note=str(e))
        return Outcome(ev, f"SQL rejected: {e}")
    rows = {f"row{i + 1}": {k: (None if pd.isna(v) else (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer,)) else v)))
                            for k, v in r.items()} for i, r in enumerate(df.head(20).to_dict("records"))}
    ev = log.add("sql", tables, {"query": q}, {"n_rows": int(len(df)), **rows}, None, len(df), sql=q,
                 flags=[] if len(df) else ["NO_DATA"], note=f"read-only SELECT via {store.engine.backend}; capped at {store.engine.max_rows} rows")
    return Outcome(ev, None if len(df) else "query returned no rows")
