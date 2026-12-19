"""Deterministic question -> intent parser (no LLM). Unsupported or out-of-scope questions are named explicitly, not guessed."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .store import DataStore

UNSUPPORTED = [
    (r"competitor[s']*\s+(own\s+)?(sales|revenue|units|gmv|sell)", "competitor sales are not observed; only the focal brand's first-party sell-out is available"),
    (r"\b(forecast|predict|projection|next (week|month|day|quarter)|tomorrow|will (it|we|they|sales))\b", "this copilot reports what happened up to the as-of day; it does not forecast"),
    (r"\b(customer|user|shopper|basket|retention|cohort|nps)s?\b", "user-level behaviour is not in the data"),
    (r"\b(profit|margin|ebitda|p&l)\b", "profitability is not modelled"),
    (r"\b(snack|beverage|grocer(y|ies)|biscuit|chocolate|ice cream|chips|soda|juice|bread|egg|rice|atta|oil|other categor(y|ies))s?\b", "the world covers dairy only (paneer, cheese, curd, chaach, milk)"),
]
_KINDS = [
    ("brief", r"what (should|do|to)\b.*\b(do|act)\b|\bto ?do today\b|daily (action )?brief|\bbrief\b|priorit|where should (i|we) (focus|act)|action plan"),
    ("data_quality", r"scrap|data quality|blackout|missing data|\bstale|reliab|\btrust|coverage gap"),
    ("top_incidents", r"incident|anomal|alert|\bissues?\b|problem|at risk|revenue at risk|\bbiggest\b|\btop\b"),
    ("availability", r"availab|in[- ]stock|out[- ]of[- ]stock|\boos\b|stock-?out|stockout"),
    ("price", r"price|discount|undercut|cheaper|pricing"),
    ("ad_share", r"\bads?\b|sponsor|share of voice|\bsov\b|visibility|search"),
    ("sales", r"sales|units|gmv|sell|revenue|sold"),
]


@dataclass
class Intent:
    kind: str
    platform: int | None = None
    zone: int | None = None
    d0: int = 0
    d1: int = 0
    k: int = 5
    as_of: int = 0
    sql: str | None = None
    unsupported: str | None = None
    causal: bool = False
    explicit_window: bool = False


_STOP = {"i", "p", "sql", "what", "how", "which", "show", "tell", "are", "is", "were", "was", "do", "does", "can", "top", "any",
         "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "day", "today", "yesterday"}


def _unknown_scope(q: str, store: DataStore) -> str | None:
    """A named platform or place we do not have must not be silently dropped (that would answer for the wrong scope)."""
    m = re.search(r"\bp(\d+)\b|platform\s*(\d+)", q.lower())
    if m and store.has_labels:
        n = int(m.group(1) or m.group(2))
        if not 1 <= n <= len(store.platforms):
            return f"platform P{n} does not exist; the data has P1 to P{len(store.platforms)}"
    if store.has_labels:
        labels = [l.lower() for l in store.zone_labels.values()]
        for name in re.findall(r"\b(?:in|for|at|of)\s+((?:[A-Z][a-zA-Z-]+)(?:\s+[A-Z][a-zA-Z-]+)*)", q):
            low = name.lower()
            if low in _STOP or any(low in l or l in low for l in labels) or re.fullmatch(r"P\d+", name):
                continue
            return f"'{name}' is not a zone in the data; zones are: " + ", ".join(store.zone_labels.values())
    return None


def parse(q: str, store: DataStore, as_of: int | None = None) -> Intent:
    as_of = store.last_day if as_of is None else int(as_of)
    ql = q.strip().lower()
    if ql.startswith("sql:"):
        return Intent("sql", sql=q.strip()[4:].strip(), as_of=as_of)
    for pat, why in UNSUPPORTED:
        if re.search(pat, ql):
            return Intent("unsupported", unsupported=why, as_of=as_of)
    bad = _unknown_scope(q, store)
    if bad:
        return Intent("unsupported", unsupported=bad, as_of=as_of)
    kind = next((k for k, pat in _KINDS if re.search(pat, ql)), None)
    if kind is None:
        return Intent("unsupported", unsupported="I could not map this question to a supported analysis "
                      "(brief, incidents, availability, focal sales, price, ad share, data quality, or `SQL:`)", as_of=as_of)
    it = Intent(kind, as_of=as_of, causal=bool(re.search(r"\bwhy\b|root cause|caused|because", ql)))
    m = re.search(r"\bp([1-9])\b|platform\s*([1-9])", ql)
    if m:
        it.platform = int(m.group(1) or m.group(2)) - 1
    if store.has_labels:
        for z, lab in store.zone_labels.items():
            if lab.lower() in ql:
                it.zone = z
    m = re.search(r"\btop\s*(\d+)", ql)
    if m:
        it.k = max(1, min(int(m.group(1)), 10))
    d0 = d1 = None
    m_iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", ql)
    m_day = re.search(r"\bday\s*(\d+)\b", ql)
    m_last = re.search(r"\blast\s*(\d+)\s*days?\b", ql)
    if m_iso and store.has_data:
        d0 = d1 = store.day_of(m_iso.group(1))
    elif m_day:
        d0 = d1 = int(m_day.group(1))
    elif "yesterday" in ql:
        d0 = d1 = as_of - 1
    elif re.search(r"\btoday\b|\bnow\b|\bcurrent", ql):
        d0 = d1 = as_of
    elif m_last:
        n = max(1, int(m_last.group(1)))
        d0, d1 = as_of - n + 1, as_of
    elif "last week" in ql:
        d0, d1 = as_of - 13, as_of - 7
    elif "this week" in ql:
        d0, d1 = as_of - 6, as_of
    it.explicit_window = d0 is not None
    if d0 is None:
        d0, d1 = as_of - 6, as_of
    it.d0, it.d1 = d0, d1
    if m_iso or m_day:                       # an explicit day is the as-of day for incident questions
        it.as_of = min(d1, as_of) if d1 <= store.last_day else as_of
    return it
