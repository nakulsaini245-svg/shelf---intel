"""Evidence log and grounding verifier.

Every tool call appends an `Evidence` record (tool, tables read, parameters, row count, numeric values, flags).
Any text shown to a user (template OR LLM) must pass `verify`:
  * each sentence containing a number cites at least one evidence id, e.g. [E3];
  * every cited id exists;
  * every number in the sentence matches a number in the cited evidence (values or params) to the precision shown.
A text that fails is never shown: the caller falls back to the deterministic template.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field

CITE_RE = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
ID_RE = re.compile(r"\b(?:P|E|S|DS|NCR-?|SKU)\d+\b|\bNCR-\d+\b|\b[PE]\d+[a-z]?\b", re.I)
NUM_RE = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s?[kK])?(?![\w])")


@dataclass
class Evidence:
    id: str
    tool: str
    tables: list[str]
    params: dict
    values: dict
    as_of_day: int | None = None
    row_count: int = 0
    sql: str | None = None
    flags: list[str] = field(default_factory=list)
    note: str = ""

    def numbers(self) -> list[float]:
        out: list[float] = []

        def walk(v):
            if isinstance(v, bool) or v is None:
                return
            if isinstance(v, (int, float)):
                out.append(float(v))
            elif isinstance(v, dict):
                for x in v.values():
                    walk(x)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    walk(x)
            elif isinstance(v, str):
                for m in NUM_RE.finditer(v):
                    out.append(_parse(m.group(0))[0])
        walk(self.values)
        walk(self.params)
        walk(self.as_of_day)
        walk(self.row_count)
        return out


class EvidenceLog:
    def __init__(self) -> None:
        self.items: list[Evidence] = []

    def add(self, tool: str, tables: list[str], params: dict, values: dict, as_of_day: int | None = None,
            row_count: int = 0, sql: str | None = None, flags: list[str] | None = None, note: str = "") -> Evidence:
        ev = Evidence(f"E{len(self.items) + 1}", tool, list(tables), dict(params), dict(values), as_of_day, int(row_count),
                      sql, list(flags or []), note)
        self.items.append(ev)
        return ev

    def get(self, eid: str) -> Evidence | None:
        return next((e for e in self.items if e.id == eid), None)

    def flags(self) -> set[str]:
        return {f for e in self.items for f in e.flags}

    def to_list(self) -> list[dict]:
        return [asdict(e) for e in self.items]

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_list(), sort_keys=True, default=str).encode()).hexdigest()[:16]


def _parse(tok: str) -> tuple[float, int]:
    """(value, decimals shown). Supports thousands separators and a 'k' suffix."""
    t = tok.replace(",", "").strip()
    mult = 1.0
    if t[-1:] in "kK":
        mult, t = 1000.0, t[:-1].strip()
    dec = len(t.split(".")[1]) if "." in t else 0
    return float(t) * mult, dec


def extract_numbers(sentence: str) -> list[tuple[str, float, int]]:
    s = CITE_RE.sub(" ", sentence)
    s = DATE_RE.sub(" ", s)
    s = ID_RE.sub(" ", s)
    return [(m.group(0), *_parse(m.group(0))) for m in NUM_RE.finditer(s)]


def _matches(val: float, shown: float, dec: int, k_suffix: bool) -> bool:
    if k_suffix:
        return abs(val - shown) <= max(500.0, 0.005 * abs(val))
    if round(val, dec) == round(shown, dec):
        return True
    return abs(val - shown) <= 0.005 * abs(val) and dec == 0 and abs(val) >= 1000


def split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):          # headings carry only date/day labels
            continue
        line = line.strip().lstrip("-*> ").strip()
        if not line:
            continue
        parts.extend(p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", line) if p.strip())
    return parts


@dataclass
class GroundingReport:
    ok: bool
    n_sentences: int
    n_numbers: int
    ungrounded: list[str]
    bad_citations: list[str]
    uncited: list[str]

    def reasons(self) -> str:
        r = []
        if self.ungrounded:
            r.append("ungrounded numbers: " + "; ".join(self.ungrounded[:5]))
        if self.bad_citations:
            r.append("unknown citations: " + ", ".join(self.bad_citations[:5]))
        if self.uncited:
            r.append("uncited numeric sentences: " + str(len(self.uncited)))
        return " | ".join(r)


def verify(text: str, log: EvidenceLog) -> GroundingReport:
    ungrounded: list[str] = []
    bad: list[str] = []
    uncited: list[str] = []
    n_num = 0
    sents = split_sentences(text)
    last_cites: list[str] = []
    for s in sents:
        cites = [c.strip() for m in CITE_RE.finditer(s) for c in m.group(1).split(",")]
        bad += [c for c in cites if log.get(c) is None]
        nums = extract_numbers(s)
        n_num += len(nums)
        if not nums:
            last_cites = cites or last_cites
            continue
        use = cites or []
        if not use:
            uncited.append(s[:80])
            continue
        pool = [v for c in use if (e := log.get(c)) is not None for v in e.numbers()]
        for raw, shown, dec in nums:
            k = raw.strip()[-1:] in "kK"
            if not any(_matches(v, shown, dec, k) for v in pool):
                ungrounded.append(f"{raw!r} in '{s[:60]}'")
    return GroundingReport(not (ungrounded or bad or uncited), len(sents), n_num, ungrounded, bad, uncited)
