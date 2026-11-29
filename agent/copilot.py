"""Grounded copilot: intent -> deterministic tools -> evidence -> text (template, optionally LLM re-wording) -> grounding gate.

Answer path, in order, with no step able to bypass the gate:
  1. parse intent (rules); unsupported -> explicit abstention
  2. run deterministic tools; collect Evidence; derive abstain / caveat flags from the evidence
  3. render the zero-LLM template (always)
  4. if an LLM is configured: reuse a cached rewording for identical evidence, else call the router; accept the LLM text only if
     it passes `grounding.verify` and keeps the caveats; otherwise keep the template and record why (`fallback_reason`)
  5. verify the final text; the result carries the evidence records, flags, generator and token/latency accounting
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import brief as brief_mod
from . import templates as T
from . import tools
from .grounding import EvidenceLog, verify
from .llm import PROMPT_VERSION, SYSTEM_PROMPT, LLMError, LLMRouter
from .nlu import Intent, parse
from .store import DataStore

CAVEAT_RE = re.compile(r"caution|unreliable|partial|low confidence|biased|cannot|can't|not (?:be )?reliab|verify|degraded", re.I)


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool = False
    abstain_reason: str = ""
    warnings: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    generator: str = "template"          # template | llm:<provider>/<model> | rules | demo-cache
    grounded: bool = True
    grounding_notes: str = ""
    fallback_reason: str = ""
    intent: str = ""
    as_of: int | None = None
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cached: bool = False
    data_digest: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def norm(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


class Copilot:
    def __init__(self, store: DataStore, llm: LLMRouter | None = None, cache_dir: str | Path | None = "eval/agent_cache",
                 demo_dir: str | Path | None = Path(__file__).parent / "demo_cache") -> None:
        self.store = store
        self.llm = llm if llm is not None else LLMRouter([])
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.demo_dir = Path(demo_dir) if demo_dir else None

    # ---- cache helpers
    def _read(self, d: Path | None, key: str) -> dict | None:
        if d is None:
            return None
        f = d / f"{key}.json"
        try:
            return json.loads(f.read_text()) if f.exists() else None
        except (OSError, ValueError):
            return None

    def _write(self, d: Path | None, key: str, obj: dict) -> None:
        if d is None:
            return
        try:
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{key}.json").write_text(json.dumps(obj, indent=1, default=str))
        except OSError:
            pass

    def _demo_key(self, question: str, as_of: int | None) -> str:
        return hashlib.sha256(f"{norm(question)}|{as_of}|{self.store.digest}".encode()).hexdigest()[:20]

    # ---- public API
    def ask(self, question: str, as_of: int | None = None) -> Answer:
        t0 = time.perf_counter()
        ans = self._ask(question, as_of)
        ans.latency_ms = round(1000 * (time.perf_counter() - t0), 1)
        return ans

    def brief(self, as_of: int | None = None) -> Answer:
        return self.ask("What should I do today?", as_of)

    # ---- internals
    def _ask(self, question: str, as_of: int | None) -> Answer:
        st = self.store
        a0 = st.last_day if as_of is None else int(as_of)
        it = parse(question, st, a0)
        base = dict(question=question, intent=it.kind, as_of=it.as_of, data_digest=st.digest)
        if it.kind == "unsupported":
            return Answer(text=T.abstain_text(it.unsupported, T.ABSTAIN_HELP), abstained=True, abstain_reason=it.unsupported,
                          generator="rules", **base)
        if not st.has_data and it.kind not in ("top_incidents", "brief"):
            hit = self._read(self.demo_dir, self._demo_key(question, a0))
            if hit:
                hit["cached"], hit["generator"] = True, "demo-cache"
                return Answer(**{k: v for k, v in hit.items() if k in Answer.__dataclass_fields__})
            r = "raw tables are not loaded (snapshot mode) and this question is not in the saved demo answers"
            return Answer(text=T.abstain_text(r, T.ABSTAIN_HELP), abstained=True, abstain_reason=r, generator="rules", **base)
        log = EvidenceLog()
        abstain, text, extra = self._run(it, log)
        if it.kind == "brief":
            text, extra = text, extra
        wset = {"DQ_DEGRADED", "DQ_SEVERE", "LOW_CONFIDENCE", "NO_DATA", "REJECTED"} - ({"NO_DATA"} if it.kind == "brief" else set())
        warnings = sorted(log.flags() & wset)
        ans = Answer(text=text, abstained=abstain is not None, abstain_reason=abstain or "", warnings=warnings,
                     evidence=log.to_list(), **base)
        if abstain is None and self.llm.enabled:
            self._try_llm(ans, log, question)
        rep = verify(ans.text, log)
        ans.grounded, ans.grounding_notes = rep.ok, rep.reasons()
        return ans

    def _run(self, it: Intent, log: EvidenceLog) -> tuple[str | None, str, dict]:
        st, k = self.store, it.kind
        if k == "brief":
            text, meta = brief_mod.build(st, log, it.as_of)
            return None, text, meta
        if k == "top_incidents":
            o = tools.top_incidents(st, log, it.as_of, it.k, it.platform, it.zone)
            if o.abstain:
                return o.abstain, T.abstain_text(o.abstain + f" [{o.evidence.id}]"), {}
            return None, T.top_incidents(o.evidence, log, it.causal), {}
        if k == "sql":
            o = tools.run_sql(st, log, it.sql or "")
            return (o.abstain, T.abstain_text(o.abstain), {}) if o.abstain else (None, T.sql(o.evidence, log), {})
        fn = {"availability": tools.availability, "sales": tools.focal_sales, "price": tools.price_position,
              "ad_share": tools.ad_share, "data_quality": tools.data_quality}[k]
        o = fn(st, log, it.platform, it.zone, it.d0, it.d1)
        if o.abstain:
            extra = ""
            if k in ("availability", "price", "ad_share") and "DQ_SEVERE" in log.flags():
                s = tools.focal_sales(st, log, it.platform, it.zone, it.d0, it.d1)
                if not s.abstain:
                    extra = ("First-party focal sales are unaffected by scraping: " + T.sales(s.evidence, log).split("\n")[0])
            return o.abstain, T.abstain_text(o.abstain, extra), {}
        render = {"availability": T.availability, "sales": T.sales, "price": T.price, "ad_share": T.ad_share,
                  "data_quality": T.data_quality}[k]
        return None, render(o.evidence, log), {}

    def _try_llm(self, ans: Answer, log: EvidenceLog, question: str) -> None:
        key = hashlib.sha256(f"{PROMPT_VERSION}|{norm(question)}|{log.digest()}".encode()).hexdigest()[:20]
        hit = self._read(self.cache_dir, key)
        cand = hit["text"] if hit else None
        gen = hit["generator"] if hit else ""
        if cand is None:
            payload = {"question": question, "evidence": [{k: e[k] for k in ("id", "tool", "params", "values", "flags", "note")}
                                                          for e in log.to_list()]}
            try:
                r = self.llm.complete(SYSTEM_PROMPT, json.dumps(payload, default=str))
            except LLMError as e:
                ans.fallback_reason = f"llm unavailable: {e}"
                return
            cand, gen = r.text, f"llm:{r.provider}/{r.model}"
            ans.tokens_in, ans.tokens_out = r.tokens_in, r.tokens_out
        rep = verify(cand, log)
        if not rep.ok:
            ans.fallback_reason = f"llm output failed grounding ({rep.reasons()[:140]})"
            return
        if ans.warnings and not CAVEAT_RE.search(cand):
            ans.fallback_reason = "llm output dropped a required data-quality caveat"
            return
        ans.text, ans.generator, ans.cached = cand, gen, hit is not None
        if hit is None:
            self._write(self.cache_dir, key, {"text": cand, "generator": gen, "evidence_digest": log.digest()})

    # ---- demo cache (saved final answers for the canned questions; lets a snapshot-only deployment answer them offline)
    def build_demo_cache(self, questions: list[str], as_of: int | None = None) -> list[str]:
        written = []
        for q in questions:
            a = self.ask(q, as_of)
            if a.grounded:
                d = a.to_dict()
                d["cached"] = False
                self._write(self.demo_dir, self._demo_key(q, st_asof(self.store, as_of)), d)
                written.append(q)
        return written


def st_asof(store: DataStore, as_of: int | None) -> int:
    return store.last_day if as_of is None else int(as_of)
