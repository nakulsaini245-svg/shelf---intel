# PRODUCT SPEC: Shelf Intelligence & Autonomous Action (v1)

Status: v1 shipped on **synthetic data only** (`world_v1`, digest `3f1b674dec220724`). Every metric below is a *target definition*; the numbers measured so far come from a simulator and are in [EVALUATION.md](EVALUATION.md). Nothing here claims real-world performance.

## 1. Problem

A consumer-goods brand selling dairy through quick-commerce platforms loses sales in ways it cannot see quickly:

- its SKUs go unavailable in a dark store or a whole zone (supply shocks, phantom stockouts);
- competitors undercut price or take over sponsored slots;
- its own scraping breaks, so dashboards show "unavailable" when the truth is "unknown".

Today a category team finds out from a weekly sales review, after the loss has happened. When they do get an alert, it is a raw anomaly with no rupee value, no ranking and no next step, so a busy team ignores it.

**Product bet:** turn noisy shelf signals into a *short, ranked, costed list of actions each morning*, and refuse to guess when the data cannot support an answer.

## 2. Users

| Persona | Job to be done | What they get | What they must never be told wrongly |
|---|---|---|---|
| **Category / Key-account manager** (primary) | Decide today which zone or platform needs a call to the platform account team | "What to do today" brief: ranked incidents, estimated loss with a range, suggested action (supply / price / ads), most affected SKUs | That a zone is losing sales when the scraper was simply blind |
| **Supply-chain / replenishment planner** | Spot availability collapse in a zone before the weekly review | Availability series with an expected band, alarm markers, affected SKUs | A stockout that is really a data gap |
| **Growth / trade-marketing lead** | React to competitor price cuts or ad takeovers | Price position (non-promo) and sponsored share-of-voice against their bands | A "price drop" that is the brand's own promo |
| **Analyst / PM (secondary)** | Ask ad-hoc questions without writing SQL | Grounded copilot with visible SQL and evidence | An invented number |

## 3. Core experience (what v1 ships)

1. **Overview & daily brief.** Ranked incidents filtered by platform, zone, category and issue type; estimated revenue at risk with a low-high range; recommendation (`act` or `monitor`); as-of replay to see what the system would have said on an earlier day.
2. **Shelf & anomaly explorer.** Seven signals (availability, focal units, non-promo price, all-price, promo, sponsored share, scrape success), each with a conformal interval, alarm markers, festival spans and orange shading on scrape-degraded days.
3. **Grounded copilot.** Natural-language questions answered from deterministic tools. Every number cites an evidence record; provenance (tables, rows, SQL) is one click away; abstention is a visible badge.
4. **Zero-key operation.** Without any LLM key the template path answers everything the product supports. An optional LLM may only *reword* an answer, and is accepted only if it passes the grounding check.

## 4. Metrics

Targets are product definitions for a real deployment. "v1 measured" is simulator-conditional and is not a prediction for production.

### North Star

**Recovered revenue per week from acted-on incidents** (Rs). It captures the whole chain: detect, rank, recommend, act.

Why not alerts-per-day or accuracy: both can be gamed without helping the brand. A system that is right about everything but nobody acts on earns nothing.

Proxy used until real actions exist: *net benefit of the actions the ranker recommends* (estimated recoverable share of loss minus assumed intervention cost). v1 measured: 7 recommended actions, precision 0.71, realized net about Rs -0.9k, against Rs -379k if the team acted on every incident (see EVALUATION section 3).

### Input metrics (drive the North Star)

| Metric | Definition | v1 measured |
|---|---|---|
| Actionable-incident recall | Share of real, above-noise-floor incidents flagged | 0.95 (Week 2 detector), 0.80 (conformal) |
| Time to detect | Median days from incident start to first alarm | 1 day |
| Ranking capture@10 | Share of the oracle top-10 true loss captured by the top-10 shown | 0.68 (net-benefit order) vs 0.31 (z-strength order) |
| Acted-on rate | Recommended actions the team actually takes | not measurable without users |

### Guardrail metrics (must not regress)

| Guardrail | Why | v1 measured / rule |
|---|---|---|
| Hard-negative false-alert rate (own promo end, scrape blackout, announced festival) | These are the alerts that destroy trust fastest | 0.00 on all three for the shipped Week 2 detector; conformal lets one festival case through (E10: 0.50) |
| Background false alarms per 1,000 series-days | Alert fatigue | 0.51 (Week 2), 0.40 (conformal) |
| Grounded-answer rate | An uncited number is a defect | 10/10 supported questions grounded |
| Abstention correctness | Refuse unsupported or unsafe asks | 13/13 abstained; 0 latent-table leaks |
| Data-blackout flag recall | Blackouts must be named, not analysed | 3/3 E8 days flagged; 0 false flags on matched clean days |
| Interval coverage | Loss ranges must mean something | 0.96-0.98 vs 0.95 nominal (event-free days) |

## 5. Alert fatigue vs missed incidents

This is the central trade-off, and v1 makes it explicit rather than burying it in a threshold.

| Choice | Missed-incident cost | Alert-fatigue cost |
|---|---|---|
| Sensitive detector (CUSUM-style) | Low: recall 1.00 | Severe: about 17 false alarms per 1,000 series-days; alerts on every hard negative |
| Strict detector (seasonal, calendar-aware) | Some missed events: recall 0.90 overall, 0.95 above the noise floor | 0.51 false alarms per 1,000 series-days |
| Conformal intervals | Lower recall (0.80) | 0.40 per 1,000, but one festival false alert |

Decisions taken:

1. **Optimise for trust first.** The shipped detection path is calendar-aware, because a detector that fires on promos, festivals and scraper outages teaches users to ignore the product.
2. **Do not rank by alarm strength.** Strength says how unusual a series looks, not how much money is at stake. Ranking by estimated net benefit in rupees captured 0.68 of the oracle top-10 loss versus 0.31 for z-strength.
3. **Show fewer actions than incidents.** Of 38 incidents, only 7 clear the cost threshold and are marked `act`; the rest are `monitor`. Acting on all of them realized Rs -379k in the simulator.
4. **Use ranges, not point estimates.** Loss is shown as low-high. The overview total is a sum of per-incident bounds, not a joint interval, and the UI says so.
5. **Accept known misses.** Small supply events below the noise floor are not chased. The policy leaves about Rs 82k of true loss unaddressed because those incidents were under-estimated or cost more than they recover. That is a deliberate position, not an oversight, and it is the first thing to revisit with real action-cost data.

Open product question for a real pilot: what is the team's tolerance per week (for example, at most 3 alerts, at most 1 false)? The budget cap in the ranker (top-N) is the lever, and v1 shows top-10 realizing negative net because a forced budget makes the team act below the cost line.

## 6. Data quality and abstention

**Principle: "unknown" is a first-class answer.** A failed scrape is stored as `NA` and never filled with zero. Treating it as zero is the failure the Week 2 `cusum_naive_na` ablation was built to expose.

### E8 scrape blackouts (the hard case)

An E8 blackout is a period where the scraper sees nothing but the real world has not changed. A naive system reads it as a stockout storm.

How v1 handles it:

| Layer | Behaviour |
|---|---|
| Detection | A scrape-failure gate suppresses business alarms in blackout windows; zero business alarms on E8 for the shipped detector; the blackout is caught on the data-quality channel in 67% of cases (the miss is a one-day blackout hitting 30% of pincodes) |
| Data-confidence rule | A series-day is degraded if scrape fail rate is at least 20% **and** at least 3x that series' own typical rate; severe at 50% or more |
| Copilot | On a severe window, scraped metrics (availability, price, ad share) are **withheld** and the copilot abstains, while first-party sales are still reported because they are not scraped |
| Brief | The daily brief names the affected zone and warns; incidents carry a data-confidence flag and show a warning marker |
| Explorer | Degraded days are shaded orange with the legend "Scrape degraded: values partial / unreliable" |

v1 measured: all 3 E8 blackout cell-days flagged, 3/3 briefs name the zone, 0 false data-quality flags on matched clean control days.

### Abstention rules (copilot)

The copilot abstains, with a visible badge and a reason, when:

- the requested data is withheld by a severe data-quality window;
- the question is outside the supported intents (for example, competitor sales, which are never observed, or forecasts);
- the place or platform is unknown (an unknown city or platform is never silently dropped);
- the request touches answer-key tables or tries to write.

### Known blind spot

A scrape that returns stale values but is logged as `ok` leaves no observable trace. v1 cannot detect it, and the spec lists it as a limit rather than a solved problem.

## 7. Scope: v1 cut list

### In v1

- Dairy only (paneer, cheese, curd, chaach, milk); 3 platforms; 75 pincodes in 8 zones; 135 SKUs; 90 days; 4 availability snapshots per day.
- Detect availability, price/promo and ad-visibility incidents; rank by net benefit with a range.
- Daily brief, explorer, copilot, REST API; zero-key offline mode.
- Provider-agnostic LLM wording layer (Gemini Flash or Groq via environment variables), optional.
- Evaluation against a planted-incident answer key.

### Cut from v1 (and why)

| Cut | Reason | Revisit when |
|---|---|---|
| Real marketplace data or live scraping | Terms-of-service and legal risk; synthetic data gives a counterfactual answer key that real data cannot | A data-sharing partner exists |
| Autonomous execution of actions (auto-raise a supply ticket, auto-adjust bids) | The "autonomous" claim is limited to *recommending* a costed action; no evidence yet that recommendations are acted on or correct | Acted-on rate and precision are measured with real users |
| Competitor sales estimation | Not observed; any number would be invented | A panel or partner feed exists |
| Demand forecasting / "forecast next week" | Out of scope; the copilot abstains | Needed by a persona, and evaluated separately |
| Multi-category (beyond dairy) | Each category changes seasonality and substitution; the evaluation would need redoing | After a dairy pilot |
| Learned (trained) detectors | Calendar-aware seasonal baselines already beat a naive CUSUM; conformal showed no recall gain on held-out data | A larger event set, which would make a learned model testable |
| Multi-user accounts, auth, alert delivery (email, WhatsApp) | Demo app, no tenancy | A pilot |
| React front end | Streamlit v1 is enough; the API is separated so the front end can be swapped | A pilot needs it |
| Causal attribution of an incident's cause | v1 only suggests an action type (supply, price or ads) from the signals that fired; it does not prove a cause | Needs richer data |
| Measuring real LLM wording quality and latency | No network or keys in the build environment | First run with keys |

## 8. Risks and assumptions

| Item | Status |
|---|---|
| Action costs and recoverable shares (supply 0.60, price 0.45, ads 0.40) | **Assumptions**, not measured; rankings are compared under the same assumptions, but absolute rupee values move with them |
| Focal brand has a first-party sell-out feed | Assumed (like a brand-partner dashboard); without it revenue at risk has no grounding |
| Simulator-conditional results | Upper bound on real-world performance; the 29 events are a small sample and recall moves in ~5-point steps |
| Weekly seasonality and festivals | Modelled; real calendars are messier |
| Thresholds | Textbook defaults for the detectors; only `tol` (conformal) was tuned, and on a separate seed-777 world |
| Design iteration | The calendar handling in the detector was revised after seeing aggregate recall, so those figures are optimistic (see BASELINES finding 3) |

## 9. Success criteria for a real pilot (not met in v1)

1. At least 50% of `act` recommendations are judged correct by the category team in a blind review.
2. No more than 1 false alert per week per user, including zero on promo-end, festival and scraper-outage days.
3. Median time from incident start to the brief naming it: 1 day or better.
4. A measured acted-on rate above zero, followed by a recovered-revenue estimate with a holdout.

## 10. Related documents

[EVALUATION.md](EVALUATION.md) · [BASELINES.md](BASELINES.md) · [MODEL_EVAL.md](MODEL_EVAL.md) · [AGENT_EVAL.md](AGENT_EVAL.md) · [DATA_CARD.md](DATA_CARD.md) · [README](../README.md) (architecture)
