# Shelf Intelligence: a grounded, uncertainty-aware early-warning system for quick-commerce

A brand selling dairy on quick-commerce platforms learns about stockouts, competitor price cuts and ad takeovers days late, and when it does get an alert it is a raw anomaly with no rupee value and no next step. This project turns shelf signals into a **short, ranked, costed "What to do today" brief**, and **refuses to answer when the scraper was blind**.

- **Detect:** calendar-aware seasonal detectors plus split-conformal intervals on availability, price/promo and sponsored share-of-voice.
- **Prioritise:** revenue-at-risk with a low-high range, net of assumed action cost; `act` vs `monitor`.
- **Ask:** a grounded copilot. Every number cites evidence, SQL provenance is visible, and abstention is a first-class answer. Works with **zero API keys**.
- **Prove:** a synthetic world with planted incidents and a counterfactual answer key, so every claim is scored against truth.

> **100% synthetic data.** No real company, platform, price or sales figure is used. All results are simulator-conditional; see [Limits](#limits-read-this).

**Live demo:** _add your deployed URL here after deploying (see [Deploy](#deploy-the-demo))._

## Results at a glance

World `world_v1`: 3 platforms, 75 pincodes in 8 zones, 135 SKUs, 90 days, 29 planted incidents including three hard negatives (own promo end, scrape blackout, announced festival).

| Question | Result |
|---|---|
| Does a seasonality- and calendar-aware detector beat naive CUSUM? | Yes. Recall 0.95 above the noise floor, 0.51 false alarms per 1k series-days, **0 alerts on all hard negatives**. CUSUM: about 17 per 1k and alerts on every hard negative. |
| Do conformal intervals improve detection? | **No** (recall 0.80 vs 0.95), reported as is. They are well calibrated: 0.96-0.98 coverage vs 0.95. |
| Does revenue-at-risk ranking help? | Capture@10 of true loss **0.68 vs 0.31** for ranking by alarm strength. Acting only when net > 0: 7 actions, precision 0.71, about break-even vs Rs -379k acting on everything. |
| Is the copilot grounded and does it abstain? | 10/10 supported questions grounded; 13/13 unsafe or unsupported prompts abstained; 0 answer-key leaks; 6/6 numbers exact; 3/3 scrape-blackout days flagged with 0 false flags. |

Details, caveats and failure modes: [docs/EVALUATION.md](docs/EVALUATION.md).

## Architecture

```mermaid
flowchart LR
    subgraph SIM["Synthetic world (sim/)"]
        W["Deterministic simulator<br/>seeded, append-only"] --> OBS["Observed + public tables<br/>listings, search visibility,<br/>focal sell-out, scrape_log, calendar"]
        W --> LAT["Latent truth + answer key<br/>latent_events, latent_effects"]
    end

    OBS --> SIG["Signal panels<br/>(ml/features.py)"]
    SIG --> DET["Detectors<br/>CUSUM, seasonal_full,<br/>conformal intervals"]
    DET --> INC["Incidents<br/>(ml/incidents.py)"]
    INC --> RANK["Revenue-at-risk ranker<br/>net benefit, low-high range<br/>(ml/ranker.py)"]
    RANK --> RI[("ranked_incidents.csv")]

    RI -->|"column allowlist"| STORE
    OBS --> STORE["DataStore + tools<br/>SELECT-only SQL, DQ gate<br/>(agent/)"]
    STORE --> COP["Copilot<br/>intent rules, templates,<br/>grounding verifier"]
    LLM["Optional LLM wording<br/>Gemini Flash / Groq"] -.->|"accepted only if verified"| COP
    COP --> SVC["Service layer<br/>(api/service.py)"]
    OBS --> AST["app/assets/<br/>observed-only snapshot"]
    AST --> SVC
    SVC --> API["FastAPI<br/>(api/main.py)"]
    SVC --> UI["Streamlit app<br/>(app/streamlit_app.py)"]

    LAT -.->|"evaluation only"| EVAL["Scorers<br/>ml/score.py, model_eval.py,<br/>agent_eval.py"]
    DET -.-> EVAL
    RANK -.-> EVAL
    COP -.-> EVAL
    EVAL --> DOCS["docs/BASELINES, MODEL_EVAL,<br/>AGENT_EVAL"]
```

Design rules that the diagram encodes:

1. **Truth is separated from observation.** Models, ranker, agent, API and UI read observed and public tables only. `latent_*` tables are for scoring (and one harness lookup of E8 days) and are never in the agent's table allowlist.
2. **The LLM is optional and last.** Templates produce the answer; an LLM may only reword it, and the result is kept only if every number still cites matching evidence and the caveats survive. Otherwise the template is used.
3. **One service layer** serves both the API and the UI, so the front end can be swapped (for example to React) without touching logic.
4. **Two run modes.** `full` (raw tables present, live queries) and `snapshot` (committed `app/assets/` bundle plus saved incidents and cached demo answers; no raw data needed).

## Quickstart

Built and tested on Python 3.13.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # streamlit>=1.67.0, fastapi>=0.165.0, ...
```

### Rebuild everything from scratch (full mode)

```bash
make data                  # simulate 90 days -> data/world_v1 (about 15 s)
python -m ml.cli           # baseline detectors -> docs/BASELINES.md
python -m ml.model_eval    # conformal + ranker -> docs/MODEL_EVAL.md, eval/results/ranked_incidents.csv
python -m ml.agent_eval    # copilot eval       -> docs/AGENT_EVAL.md
make assets                # observed-only bundle for the explorer -> app/assets/
make test                  # fast tests (python -m pytest)
```

### Run the app and API

```bash
make api      # FastAPI on http://127.0.0.1:8000 (interactive docs at /docs)
make app      # Streamlit on http://localhost:8501
```

Tabs: **Overview & daily brief** (ranked incidents, filters, as-of replay), **Shelf & anomaly explorer** (signals vs conformal intervals, scrape-degraded days shaded), **Grounded copilot** (badges, answer, provenance expander).

API: `GET /health /meta /overview /incidents /series /dq /brief`, `POST /ask`.

```bash
curl -s localhost:8000/brief | head
curl -s -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "What should I do today?"}'
```

### Offline, zero-key mode

No keys are needed for anything the product supports. With no `GEMINI_API_KEY` or `GROQ_API_KEY` set, the app and API answer from deterministic templates. To force it even when keys are present:

```bash
AGENT_LLM=off make app                                   # app or API
python -m agent.cli --data data/world_v1 --no-llm ask "Which incidents are worth acting on?"
python -m agent.cli --data data/world_v1 --no-llm brief
```

To enable optional LLM rewording, set `GEMINI_API_KEY` and/or `GROQ_API_KEY` (order: `AGENT_PROVIDER_ORDER`, default `gemini,groq`; models via `AGENT_GEMINI_MODEL`, `AGENT_GROQ_MODEL`; timeout via `AGENT_LLM_TIMEOUT`). Any provider error falls back to the template.

### Snapshot mode (no raw data)

The repo commits `app/assets/` (about 370 KB, observed-only) so the app runs without `data/`. If `data/world_v1/manifest.json` is absent, the service starts in snapshot mode automatically: the explorer, incident overview and brief work, and the copilot answers saved demo questions, top incidents and the brief from `app/assets/` and the saved incident file.

```bash
APP_DATA_DIR=/nonexistent make app        # force snapshot mode locally
python -m agent.cli --incidents app/assets/incidents.csv --no-llm ask "What should I do today?"
```

Environment overrides: `APP_DATA_DIR`, `APP_ASSETS_DIR`, `APP_INCIDENTS`. Snapshot mode has no sales pulse in the brief, and replaying an earlier day filters the final incident file by detection day ([EVALUATION.md](docs/EVALUATION.md), failure mode 13).

### Deploy the demo

Streamlit Community Cloud works with snapshot mode: point it at `app/streamlit_app.py`, leave `data/` out of the repo (it is git-ignored), and optionally add `GEMINI_API_KEY` or `GROQ_API_KEY` under *Secrets* (the app copies them to environment variables). Add the resulting URL at the top of this README.

## Reproducibility

- **Determinism.** Every random stream is keyed by `(seed, scope, day, stream)`; the same seed and config give byte-identical tables, and generating N+1 days reproduces days 0..N-1 exactly.
- **Pinned world.** `world_v1`: seed 20261121, start date 2026-08-23, config digest `3f1b674dec220724` (shown in `/health` and in every eval report). If your digest differs, your numbers will too.
- **Held-out evaluation.** The one tuned parameter (conformal `tol`) was chosen on a separate seed-777 world and evaluated on `world_v1`.
- **Storage.** Tables are Parquet if `pyarrow` is installed, otherwise gzipped CSV; results are identical.
- **Tests.** `make test` runs the fast suite (simulator invariants, planted events, baselines, ML, agent, app and API). `python -m pytest -m "slow or not slow"` adds the full-scale run. Real-framework tests (Streamlit `AppTest`, FastAPI `TestClient`) run automatically when those packages are installed, and otherwise a stub-based run covers the app and API code paths.

## Limits (read this)

- **Simulator-conditional.** Results show whether methods recover *planted* structure; they are an upper bound on real-world performance. The 29 events are a small sample.
- **Action costs and recoverable shares are assumptions**, not measurements. The ranking comparison holds them fixed; absolute rupee figures are illustrative.
- **Conformal is not a detection upgrade** here; its value is calibrated bounds and better ranking inputs.
- **Silently stale scrapes (logged `ok`) are undetectable.**
- **LLM wording quality and latency are not measured**; only the verification gate is tested (with fake transports).
- **"Autonomous action" in v1 means a costed recommendation, not auto-execution.** See the cut list in [docs/PRODUCT_SPEC.md](docs/PRODUCT_SPEC.md).

## Documentation

| Doc | What it covers |
|---|---|
| [docs/PRODUCT_SPEC.md](docs/PRODUCT_SPEC.md) | Problem, personas, North Star and guardrail metrics, alert-fatigue trade-off, data-quality and abstention rules (E8), v1 cut list |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Consolidated benchmarks, latency and cost, failure modes, validity |
| [docs/BASELINES.md](docs/BASELINES.md) | CUSUM vs seasonal detectors, per-event scoring rules |
| [docs/MODEL_EVAL.md](docs/MODEL_EVAL.md) | Conformal intervals, coverage, revenue-at-risk ranking and policy |
| [docs/AGENT_EVAL.md](docs/AGENT_EVAL.md) | Grounding, abstention, E8 handling, LLM guardrail tests |
| [docs/DATA_CARD.md](docs/DATA_CARD.md) | Synthetic world, observed vs latent tables, planted incidents E1-E10, known limits |

## Repository layout

```
sim/        deterministic simulator, event injector, answer-key effects, CLI
ml/         features, detectors (CUSUM, seasonal, conformal), incidents, ranker, scorers/evals
agent/      data store, SQL/Python tools, intent rules, grounding verifier, templates, LLM router, brief, copilot, demo cache
api/        service layer shared by API and UI, FastAPI app, assets builder
app/        Streamlit app, charts, assets/ snapshot bundle
configs/    world_v1.yaml
docs/       product spec, evaluation, per-layer reports, data card
eval/       generated results (CSV/JSON)
tests/      fast unit and eval tests
```

## Scope and honesty note

Built as a product-and-systems portfolio piece for Associate Product Manager roles: the interesting decisions are the metric choices, the alert-fatigue trade-offs, the abstention rules and the negative results reported as such, not the model novelty.
