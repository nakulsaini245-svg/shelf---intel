"""FastAPI service. Thin wrappers over `api.service.Service` (all logic and tests live there).

    uvicorn api.main:app --reload            # http://127.0.0.1:8000/docs
Env: APP_DATA_DIR (raw tables; enables live mode), APP_ASSETS_DIR, APP_INCIDENTS, GEMINI_API_KEY / GROQ_API_KEY (optional LLM).
Route functions have plain defaults (no Query objects) so they are directly callable in tests.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import SIGNAL_NAMES, Service, get_service, records
from agent.store import StoreError

app = FastAPI(title="Shelf Intelligence API", version="0.4.0",
              description="Synthetic quick-commerce shelf intelligence: ranked incidents, explorer series, grounded copilot. "
                          "100% synthetic data; results are simulator-conditional.")


def svc() -> Service:
    try:
        return get_service()
    except StoreError as e:
        raise HTTPException(status_code=503, detail=str(e)) from None


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    as_of: int | None = Field(default=None, ge=0, description="replay day (default: last day of data)")


def _check_day(s: Service, as_of: int | None) -> None:
    if as_of is not None and not 0 <= as_of <= s.last_day:
        raise HTTPException(status_code=422, detail=f"as_of must be between 0 and {s.last_day}")


def _check_scope(s: Service, platform: int | None, zone: int | None) -> None:
    if platform is not None and not 0 <= platform < len(s.dims["platforms"]):
        raise HTTPException(status_code=422, detail=f"platform must be 0..{len(s.dims['platforms']) - 1}")
    if zone is not None and str(zone) not in {str(k) for k in s.dims["zones"]}:
        raise HTTPException(status_code=422, detail=f"unknown zone id {zone}")


@app.get("/health")
def health() -> dict:
    return svc().health()


@app.get("/meta")
def meta() -> dict:
    return svc().meta()


@app.get("/overview")
def overview(as_of: int | None = None, platform: int | None = None, zone: int | None = None, category: str | None = None,
             issue: str | None = None) -> dict:
    s = svc()
    _check_day(s, as_of)
    _check_scope(s, platform, zone)
    return s.overview(as_of=as_of, platform=platform, zone=zone, category=category, issue=issue)


@app.get("/incidents")
def incidents(as_of: int | None = None, platform: int | None = None, zone: int | None = None, category: str | None = None,
              issue: str | None = None, recommendation: str | None = None, limit: int = 50) -> dict:
    s = svc()
    _check_day(s, as_of)
    _check_scope(s, platform, zone)
    if recommendation not in (None, "act", "monitor"):
        raise HTTPException(status_code=422, detail="recommendation must be 'act' or 'monitor'")
    df = s.incidents_df(as_of, platform, zone, category, issue, recommendation)
    keep = ["rank", "incident_id", "platform", "zone", "category", "issue_type", "first_day", "first_date", "signals", "action",
            "est_lost_units", "est_lost_rs", "est_lost_rs_low", "est_lost_rs_high", "intervention_cost_rs", "net_benefit_rs",
            "recommendation", "data_confidence", "top_skus"]
    return dict(total=int(len(df)), items=records(df[[c for c in keep if c in df.columns]].head(max(1, min(limit, 200)))))


@app.get("/series")
def series(signal: str, platform: int, zone: int, key: int | None = None, as_of: int | None = None, d0: int = 0) -> dict:
    s = svc()
    _check_day(s, as_of)
    _check_scope(s, platform, zone)
    if signal not in SIGNAL_NAMES:
        raise HTTPException(status_code=422, detail=f"signal must be one of {SIGNAL_NAMES}")
    df = s.series(signal, platform, zone, key, as_of, d0)
    return dict(signal=signal, label=s.dims["signals"][signal]["label"], n=int(len(df)),
                keys=s.signal_keys(signal), points=records(df[["day", "date", "value", "expected", "lo", "hi", "alarm", "dq_degraded", "festival"]]))


@app.get("/dq")
def data_quality(as_of: int | None = None) -> dict:
    s = svc()
    _check_day(s, as_of)
    df = s.dq_days(as_of)
    return dict(n_degraded_cell_days=int(len(df)), severe=int(df["severe"].sum()) if len(df) else 0,
                items=records(df[["platform", "zone", "day_index", "fail_rate", "baseline", "severe"]]),
                limit="Silently stale scrapes that were logged as successful cannot be detected from the logs.")


@app.get("/brief")
def brief(as_of: int | None = None) -> dict:
    s = svc()
    _check_day(s, as_of)
    return s.brief(as_of)


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    s = svc()
    _check_day(s, req.as_of)
    return s.ask(req.question, req.as_of)
