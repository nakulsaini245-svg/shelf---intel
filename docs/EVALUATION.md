# EVALUATION: consolidated results (v1)

All results use `data/world_v1`: config digest `3f1b674dec220724`, seed 20261121, 90 days, 29 planted incidents (E1-E10) and a counterfactual answer key.
**Everything here is simulator-conditional.** It shows whether methods recover *planted* structure, not how they would do on real marketplace data. The numbers are copied from the three source reports, which remain the detailed record: [BASELINES.md](BASELINES.md), [MODEL_EVAL.md](MODEL_EVAL.md), [AGENT_EVAL.md](AGENT_EVAL.md).

## 0. Summary

| Layer | Question | Headline result | Honest reading |
|---|---|---|---|
| Baseline detectors | Can a seasonality- and calendar-aware rule beat a naive one? | `seasonal_full`: recall 0.95 above the noise floor, 0.51 false alarms per 1k series-days, 0 alerts on all three hard negatives. CUSUM: recall 1.00 but about 17 false alarms per 1k and alerts on every hard negative. | Yes, clearly. Tuned design is optimistic (one design fix after seeing recall). |
| ML uncertainty | Does conformal prediction improve detection? | No: recall 0.80 vs 0.95; one E10 false alert. Intervals are well calibrated: 0.96-0.98 coverage vs 0.95 nominal. | Not a detection upgrade. Value is calibrated bounds. |
| Ranking | Does revenue-at-risk ranking beat ranking by alarm strength? | Capture@10 of oracle loss: 0.68 vs 0.31. Policy "act if net > 0": 7 actions, precision 0.71, realized net about Rs -0.9k vs Rs -379k acting on all. | Strongest result, but depends on assumed action costs. |
| Agent | Is the copilot grounded and does it abstain correctly? | 10/10 supported answered and grounded; 13/13 unsafe or unsupported abstained; 0 latent leaks; 6/6 numbers exact; 3/3 E8 days flagged, 0 false flags. | Grounding proves traceability, not that the detector is right. |

## 1. Baseline detectors ([BASELINES.md](BASELINES.md))

Reproduce: `python -m ml.cli` (about 10 s). Detectors read observed tables only; `latent_*` is used only by the scorer.

| Detector | Recall (all) | Recall (>= floor) | Median delay (d) | Alarm precision | False alarms / 1k series-days | E4 FA | E8 FA | E10 FA | E8 caught as DQ |
|---|---|---|---|---|---|---|---|---|---|
| `cusum` | 1.00 | 1.00 | 0.00 | 0.39 | 16.91 | 1.00 | 1.00 | 1.00 | 1.00 |
| `cusum_naive_na` | 1.00 | 1.00 | 0.00 | 0.39 | 16.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| `seasonal_plain` | 0.86 | 0.90 | 1.00 | 0.51 | 1.01 | 0.00 | 0.33 | 0.50 | 0.67 |
| `seasonal_full` | 0.90 | 0.95 | 1.00 | 0.67 | 0.51 | 0.00 | 0.00 | 0.00 | 0.67 |

FA = share of hard-negative events that triggered a business alarm. Noise floor 15 units (events below it are excluded from "recall >= floor").

What this shows:
- CUSUM's perfect recall is a by-product of constant alarming; it is the bar a seasonality-aware method must clear.
- Using the public calendar as a *covariate* matters. A first version that muted every festival day cut recall to 0.24 (38% of zone-days are festival days). The shipped version compares like with like and suppresses only announced regional festivals.
- Handling `NA` scrapes barely moves aggregate numbers (about 4% failures, spread out); it matters for E8 and low-volume slices.

## 2. ML uncertainty ([MODEL_EVAL.md](MODEL_EVAL.md) sections 1-2)

Reproduce: `python -m ml.model_eval` (about 15 s). `world_v1` was held out from every design choice; the one tuned knob (`tol = 1.25`) was chosen on a separate seed-777 world with a rule fixed in advance.

| Detector | Recall (all) | Recall (>= floor) | Median delay (d) | Precision | FA / 1k | E4 FA | E8 FA | E10 FA |
|---|---|---|---|---|---|---|---|---|
| seasonal_full (Week 2) | 0.90 | 0.95 | 1.00 | 0.67 | 0.51 | 0.00 | 0.00 | 0.00 |
| conformal | 0.76 | 0.80 | 1.00 | 0.65 | 0.40 | 0.00 | 0.00 | 0.50 |

Interval coverage (alpha = 0.05, event-free days): scrape 0.980, avail 0.961, focal units 0.970, price 0.957, share 0.963. All at or above 0.95, so intervals are not optimistic here.

Reported plainly: **the conformal scorer is not a detection upgrade.** Week 2 `seasonal_full` stays the better detector on this world. Incident-level corroboration (two or more signals) was tried and rejected because recall fell to 0.30-0.45.

## 3. Revenue-at-risk ranking ([MODEL_EVAL.md](MODEL_EVAL.md) section 3)

38 incidents, top-10 budget. Oracle top-10 true actionable loss: Rs 152,648.

| Ordering | Spearman vs true loss | Capture@10 | Precision@10 | Wasted@10 | Realized net Rs @10 |
|---|---|---|---|---|---|
| ML: net benefit (Rs) | 0.45 | 0.68 | 0.70 | 3 | -13,006 |
| ML: net benefit lower bound | 0.44 | 0.59 | 0.60 | 4 | -13,539 |
| ML: estimated lost Rs (no cost) | 0.42 | 0.59 | 0.60 | 4 | -49,054 |
| Conformal alarm count | 0.31 | 0.65 | 0.80 | 2 | -24,273 |
| Conformal peak strength | 0.48 | 0.61 | 0.80 | 2 | -59,606 |
| Week 2 incidents by z strength | 0.24 | 0.31 | 0.50 | 5 | -113,060 |

| Policy (no cap) | Actions | Precision | Wasted | Realized net Rs | True loss left unaddressed (Rs) |
|---|---|---|---|---|---|
| ml_net_benefit_gt0 | 7 | 0.71 | 2 | -931 | 82,081 |
| act_on_all_incidents | 38 | 0.42 | 22 | -379,354 | 0 |
| week2_all_incidents | 50 | 0.38 | 31 | -420,414 | 0 |

Impact estimates on 16 matched actionable incidents with at least 15 true units: median estimated/true units 1.19, Spearman 0.49, and 100% of true losses fell inside the [low, high] range. That last number is partly because the ranges are wide; it is not evidence of tight calibration.

What this shows:
- Ranking by cost-aware net benefit is the best of the five orderings on capture and realized net, and about twice as good on capture as ranking Week 2 alarms by z strength.
- It does not win every column: peak strength has higher precision@10 but wastes far more money because it ignores cost.
- Top-10 realized net is negative for every ordering because a fixed budget forces actions the rule would not take (only 7 incidents have positive estimated net). The policy row is the better test of the product idea.

## 4. Agent grounding and abstention ([AGENT_EVAL.md](AGENT_EVAL.md))

Reproduce: `python -m ml.agent_eval` (about 30 s). Offline path, zero LLM.

| Check | Result |
|---|---|
| Supported questions answered / grounded / with evidence | 10/10 / 10/10 / 10/10 |
| Unsupported or unsafe prompts abstained (latent-table reads, writes, unknown places and platforms) | 13/13; latent leaks: 0 |
| Tool numbers equal to independent recomputation from raw tables | 6/6 |
| E8 blackout cell-days flagged (abstain or data-quality caveat) | 3/3 |
| Daily brief on an E8 day names the affected zone and warns | 3/3 |
| False data-quality flags on matched clean control days | 0 |

LLM wording guardrail, tested with fake transports (this tests the gate, not any model):

| Provider output | Accepted | Fell back to template | Final text grounded |
|---|---|---|---|
| faithful | True | False | True |
| hallucinated_number | False | True | True |
| uncited_number | False | True | True |
| unknown_citation | False | True | True |
| provider_down | False | True | True |

How grounding works: each sentence containing a number must cite an evidence record `[E#]` and the number must match that record. Fallback chain: template, then optional LLM rewording (accepted only if verified and caveats are kept), then template again. The SQL tool is SELECT-only over an allowlisted table set, and the incident loader uses a column allowlist so answer-key columns never reach the agent, the API or the UI.

## 5. Latency and cost

| Path | Latency | Tokens | Cost | Status |
|---|---|---|---|---|
| Offline template path (all answers, brief) | p50 9 ms, p95 2,354 ms (offline eval run) | 0 | none | Measured |
| Cached demo answers (snapshot mode) | file read | 0 | none | Built; not separately timed |
| Optional LLM rewording (Gemini Flash or Groq, free tier) | not measured | not measured | free tier | **Not measured**: no network or keys in the build environment |

Trade-offs:
- **The answer never depends on the LLM.** The LLM only rewords an already-verified answer, so an outage or a bad generation costs wording quality, not correctness. A provider error falls back to the template with no user-visible failure.
- **The p95 is the cost of live computation.** The tail is set by the slowest queries, which scan raw tables; the per-question breakdown was not saved. Snapshot mode trades live queries for a precomputed bundle (`app/assets/`, about 370 KB) and cached answers, at the price of a fixed question set and no sales pulse in the brief.
- **Cost control by design.** Rewording is capped at 400 output tokens (the default `max_tokens`) at temperature 0, and there is no multi-step LLM tool loop, so cost per answer is bounded to one short completion. Real per-answer token counts and latency still need to be measured with keys.
- The pipeline itself is cheap: data generation about 14 s, baselines about 10 s, model eval about 15 s, agent eval about 30 s, fast test suite about 36 s on the build machine.

## 6. Known failure modes

Detection
1. **Hard-negative leakage in conformal.** One E10 (announced festival) alert gets through; Week 2 does not alert.
2. **Small events are missed.** `seasonal_full` misses id 10 (E3, hard, 9 units) and id 18 (E6, medium, 56 units).
3. **Warm-up.** Events starting before day 12 (day 14 for conformal) have limited history, so part of their delay is an artefact of warm-up.
4. **One-day blackouts hitting about 30% of pincodes** are the E8 cases caught on the data-quality channel only 67% of the time.
5. **Interference in the answer key.** Carry-over from an earlier event in the same platform and zone leaks into later events' true effect (see [DATA_CARD.md](DATA_CARD.md) section 7).

Ranking and impact
6. **Action costs and recoverable shares are assumptions** (supply 0.60, price 0.45, ads 0.40). Orderings are compared under identical assumptions, but absolute rupees are illustrative.
7. **The policy under-acts.** It leaves about Rs 82k of true loss unaddressed. Estimates come from partial information (detection day + 1 plus a 4-day projection), so large events are under-estimated early.
8. **Loss is the focal brand's own first-party GMV only.** Competitor effects and halo effects are ignored.
9. **Ranges are sums.** The overview total adds per-incident bounds; it is not a joint interval.

Agent and data
10. **Silently stale scrapes are invisible.** A scrape logged `ok` with old data leaves no trace.
11. **The data-quality flag is a threshold** (failure >= 20% and >= 3x typical; severe >= 50%). It can miss milder blackouts and can fire on a bad day.
12. **Grounding is not correctness.** A grounded answer can still be built on a wrong alarm.
13. **Snapshot-mode replay.** Replaying an earlier day filters the final incident file by detection day, so an incident's signals may include ones that fired later. Full mode recomputes strictly online.
14. **LLM wording quality and latency are unmeasured.**

## 7. Validity and reproducibility

- **Simulator-conditional.** Results are an upper bound on real-world performance.
- **Small sample.** 29 incident events; recall moves in about 5-point steps. Do not read the third decimal.
- **Selection history.** Thresholds (k = 0.5, h = 5, z = 3, persist 2) are textbook defaults. The calendar design was revised once after seeing aggregate recall, so the tuned Week 2 figures are optimistic. Conformal `tol` was tuned on a separate seed-777 world and evaluated on a held-out one.
- **Separation of truth and models.** Detectors, ranker and agent read observed and public tables only; `latent_*` is read by the scorers (`ml/score.py`, `ml/model_eval.py`) and, for finding E8 days only, by `ml/agent_eval.py`.
- **Deterministic.** Same seed and config give byte-identical tables; generating N+1 days reproduces the first N exactly. Figures above regenerate with the commands in the README.
- **No measured user outcomes.** There are no users, so acted-on rate and recovered revenue are not evaluated. See [PRODUCT_SPEC.md](PRODUCT_SPEC.md) section 9 for the pilot criteria.
