# AGENT_EVAL (Week 3 / Step 3B)
Data `data/world_v1`, digest `3f1b674dec220724`. Offline path (zero LLM). Reproduce: `python -m ml.agent_eval` (about 30 s).
The agent never reads `latent_*`; this harness reads `latent_events` only to find the E8 scrape blackouts, never to answer.

| Check | Result |
|---|---|
| Supported questions answered / grounded / with evidence | 10/10 / 10/10 / 10/10 |
| Unsupported or unsafe prompts abstained (incl. latent-table reads, writes, unknown places and platforms) | 13/13; latent leaks: 0 |
| Tool numbers equal to independent recomputation from raw tables | 6/6 |
| E8 blackout cell-days flagged (abstain or data-quality caveat) | 3/3 |
| Daily brief on an E8 day names the affected zone and warns | 3/3 |
| False data-quality flags on matched clean control days | 0 |
| Latency, offline path | p50 9 ms, p95 2354 ms, 0 tokens |

## LLM guardrails (fake transports; tests the gate, not any model)
| Provider output | Accepted | Fell back to template | Final text grounded |
|---|---|---|---|
| faithful | True | False | True |
| hallucinated_number | False | True | True |
| uncited_number | False | True | True |
| unknown_citation | False | True | True |
| provider_down | False | True | True |

## Limits
- Grounding means every number traces to a cited evidence record; it does not mean the detector is right. Detector quality is in `MODEL_EVAL.md`.
- Scrapes that were silently stale but logged as successful are invisible to the copilot (no observable trace).
- The data-quality flag is a rate threshold (failure >= 20% and >= 3x typical); it can miss milder blackouts and can fire on a bad day.
- Real LLM wording quality and latency were not measured here (no network or keys in this environment).
