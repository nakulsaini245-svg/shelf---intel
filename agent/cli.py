"""python -m agent.cli ask "..." | brief | snapshot | build-demo   (works offline; LLM used only if keys are set)"""
from __future__ import annotations

import argparse
import json
import sys

from .copilot import Copilot
from .demo_questions import DEMO_QUESTIONS
from .llm import LLMRouter
from .store import DataStore


def show(a, as_json: bool) -> None:
    if as_json:
        print(json.dumps(a.to_dict(), indent=1, default=str))
        return
    print(a.text)
    print(f"\n[generator={a.generator} grounded={a.grounded} abstained={a.abstained} warnings={a.warnings} "
          f"evidence={len(a.evidence)} {a.latency_ms}ms tokens={a.tokens_in}/{a.tokens_out}"
          + (f" fallback={a.fallback_reason}" if a.fallback_reason else "") + "]", file=sys.stderr)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="agent")
    ap.add_argument("cmd", choices=["ask", "brief", "snapshot", "build-demo"])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--data", default="data/world_v1")
    ap.add_argument("--incidents", default=None, help="saved incident snapshot (snapshot-only mode; no raw tables)")
    ap.add_argument("--as-of", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--out", default="eval/results/agent_incidents.csv")
    a = ap.parse_args(argv)
    store = DataStore(None if a.incidents else a.data, a.incidents)
    llm = LLMRouter([]) if a.no_llm else LLMRouter.from_env()
    cp = Copilot(store, llm)
    if a.cmd == "snapshot":
        print(store.write_incident_snapshot(a.out, a.as_of))
    elif a.cmd == "build-demo":
        print(f"cached {len(cp.build_demo_cache(DEMO_QUESTIONS, a.as_of))} demo answers -> {cp.demo_dir}")
    elif a.cmd == "brief":
        show(cp.brief(a.as_of), a.json)
    else:
        if not a.question:
            ap.error("ask needs a question")
        show(cp.ask(a.question, a.as_of), a.json)


if __name__ == "__main__":
    main()
