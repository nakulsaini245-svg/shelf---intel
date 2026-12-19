"""Framework-free service layer shared by the FastAPI app and the Streamlit UI (so both are testable without either framework).

Modes
  full      raw observed tables present -> live online incidents, live copilot queries (SQL, availability, price, ...)
  snapshot  only the committed assets + an incident file -> table/brief/explorer work; the copilot answers saved demo
            questions, top incidents and the brief, and abstains on the rest (it says so)
Incident files are read through the agent's column allowlist, so answer-key columns in eval/results/ranked_incidents.csv never reach
the app. Defaults: APP_DATA_DIR, APP_ASSETS_DIR, APP_INCIDENTS (see `from_env`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from agent.copilot import Copilot
from agent.demo_questions import DEMO_QUESTIONS
from agent.llm import LLMRouter
from agent.store import DataStore, StoreError, load_incident_file

ROOT = Path(__file__).resolve().parents[1]
ISSUE_LABEL = {"supply": "Availability / supply", "price": "Price", "ads": "Ad visibility"}
SIGNAL_NAMES = ["avail", "focal_units", "price", "price_all", "promo", "share", "scrape"]


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]


class Service:
    def __init__(self, data_dir: str | Path | None = None, assets_dir: str | Path | None = None,
                 incidents_csv: str | Path | None = None, llm: LLMRouter | None = None,
                 cache_dir: str | Path | None = ROOT / "eval/agent_cache") -> None:
        data_dir = Path(data_dir) if data_dir else None
        assets_dir = Path(assets_dir) if assets_dir else ROOT / "app/assets"
        self.assets_dir = assets_dir
        self.mode = "full" if data_dir and (data_dir / "manifest.json").exists() else "snapshot"
        if self.mode == "full":
            self.store = DataStore(data_dir)
        else:
            cands = [Path(incidents_csv)] if incidents_csv else []
            cands += [ROOT / "eval/results/ranked_incidents.csv", assets_dir / "incidents.csv"]
            f = next((c for c in cands if c.exists()), None)
            if f is None:
                raise StoreError("no raw data and no incident file found; run `python -m api.assets` and the ML pipeline first")
            self.store = DataStore(None, f)
            self.incident_source = str(f)
            dims = assets_dir / "dims.json"
            if not dims.exists():
                raise StoreError(f"{dims} missing; run `python -m api.assets --data data/world_v1`")
            d = json.loads(dims.read_text())
            self.store.manifest = {k: d[k] for k in ("config_digest", "n_days", "start_date", "seed")}
            self.store.attach_snapshot_dims(d["platforms"], {int(k): v for k, v in d["zones"].items()}, pd.read_csv(assets_dir / "dq.csv.gz"))
        self._dims: dict | None = None
        self._series: pd.DataFrame | None = None
        self._dq: pd.DataFrame | None = None
        self.llm = llm if llm is not None else LLMRouter.from_env()
        self.copilot = Copilot(self.store, self.llm, cache_dir=cache_dir)

    @classmethod
    def from_env(cls, env=None) -> "Service":
        env = os.environ if env is None else env
        dd = env.get("APP_DATA_DIR") or (str(ROOT / "data/world_v1") if (ROOT / "data/world_v1/manifest.json").exists() else None)
        return cls(dd, env.get("APP_ASSETS_DIR"), env.get("APP_INCIDENTS"))

    # ---- assets (built lazily from raw tables when the bundle is missing and raw data is present)
    def _load_assets(self) -> None:
        if self._series is not None:
            return
        a = self.assets_dir
        if (a / "series.csv.gz").exists() and (a / "dq.csv.gz").exists() and (a / "dims.json").exists():
            self._series, self._dq = pd.read_csv(a / "series.csv.gz"), pd.read_csv(a / "dq.csv.gz")
            self._dims = json.loads((a / "dims.json").read_text())
        elif self.mode == "full":
            from .assets import build
            b = build(self.store)
            self._series, self._dq = b["series"], b["dq"]
            self._dims = json.loads(json.dumps(b["dims"]))          # same shape as the on-disk bundle (string keys)
        else:
            raise StoreError("explorer assets missing; run `python -m api.assets`")

    @property
    def dims(self) -> dict:
        self._load_assets()
        return self._dims

    @property
    def series_df(self) -> pd.DataFrame:
        self._load_assets()
        return self._series

    @property
    def dq_df(self) -> pd.DataFrame:
        self._load_assets()
        return self._dq

    # ---- meta
    @property
    def last_day(self) -> int:
        return self.store.last_day

    def health(self) -> dict:
        return dict(status="ok", mode=self.mode, config_digest=self.store.digest, n_days=self.store.n_days, last_day=self.last_day,
                    llm_enabled=self.llm.enabled, llm_providers=[p.name for p in self.llm.providers],
                    fallback="deterministic templates + saved demo answers" if not self.llm.enabled else "templates if the LLM fails or is ungrounded")

    def meta(self) -> dict:
        d = self.dims
        return dict(platforms=d["platforms"], zones=d["zones"], categories=d["subcategories"], brands=d["brands"],
                    signals=d["signals"], n_days=d["n_days"], start_date=d["start_date"], issue_types=list(ISSUE_LABEL.values()),
                    demo_questions=DEMO_QUESTIONS, mode=self.mode)

    def date_of(self, day: int) -> str:
        return self.store.date_of(day)

    # ---- incidents
    def _category_of(self, top_skus: str) -> str:
        sku = {s["sku_id"]: s["subcategory"] for s in self.dims["skus"]}
        agg: dict[str, float] = {}
        for tok in str(top_skus).split(";"):
            if ":" in tok:
                i, v = tok.split(":")
                agg[sku.get(int(i), "unknown")] = agg.get(sku.get(int(i), "unknown"), 0.0) + float(v)
        return max(agg, key=agg.get) if agg else "unknown"

    def sku_text(self, top_skus: str) -> str:
        names = {x["sku_id"]: x["name"] for x in self.dims["skus"]}
        parts = []
        for tok in str(top_skus).split(";"):
            if ":" in tok:
                i, v = tok.split(":")
                parts.append(f"{names.get(int(i), 'sku ' + i)} (-{v})")
        return "; ".join(parts)

    def _data_confidence(self, df: pd.DataFrame, as_of: int) -> pd.Series:
        dq = self.dq_df
        deg = dq[dq["degraded"]]
        out = []
        for r in df.itertuples():
            hit = ((deg["platform_idx"] == r.platform_idx) & (deg["zone_id"] == r.zone_id)
                   & deg["day_index"].between(int(r.first_day) - 1, as_of)).any()
            out.append("low" if hit else "normal")
        return pd.Series(out, index=df.index)

    def incidents_df(self, as_of: int | None = None, platform: int | None = None, zone: int | None = None,
                     category: str | None = None, issue: str | None = None, recommendation: str | None = None) -> pd.DataFrame:
        a = self.last_day if as_of is None else int(min(max(as_of, 0), self.last_day))
        df = self.store.incidents(a).copy()
        if df.empty:
            return df
        df = df[df["decision_day"] <= a].copy()
        z = {int(k): v for k, v in self.dims["zones"].items()}
        df["platform"] = df["platform_idx"].map(lambda i: f"P{int(i) + 1}")
        df["zone"] = df["zone_id"].map(lambda i: z.get(int(i), f"zone {i}"))
        df["category"] = df["top_skus"].map(self._category_of)
        df["issue_type"] = df["action"].map(ISSUE_LABEL).fillna(df["action"])
        df["first_date"] = df["first_day"].map(lambda d: self.date_of(int(d)))
        if (df["data_confidence"] == "unknown").any() or self.mode == "snapshot":
            df["data_confidence"] = self._data_confidence(df, a)
        if platform is not None:
            df = df[df["platform_idx"] == platform]
        if zone is not None:
            df = df[df["zone_id"] == zone]
        if category:
            df = df[df["category"] == category]
        if issue:
            df = df[df["issue_type"] == issue]
        if recommendation:
            df = df[df["recommendation"] == recommendation]
        return df.sort_values("net_benefit_rs", ascending=False).reset_index(drop=True)

    def overview(self, **filters) -> dict:
        a = filters.get("as_of")
        df = self.incidents_df(**filters)
        act = df[df["recommendation"] == "act"] if len(df) else df
        by = (lambda col: records(df.groupby(col, as_index=False)["est_lost_rs"].sum().sort_values("est_lost_rs", ascending=False))
              if len(df) else [])
        return dict(as_of=self.last_day if a is None else int(a), date=self.date_of(self.last_day if a is None else int(a)),
                    n_incidents=int(len(df)), n_act=int(len(act)), est_lost_rs=float(df["est_lost_rs"].sum()) if len(df) else 0.0,
                    est_lost_rs_low=float(df["est_lost_rs_low"].sum()) if len(df) else 0.0,
                    est_lost_rs_high=float(df["est_lost_rs_high"].sum()) if len(df) else 0.0,
                    net_benefit_act_rs=float(act["net_benefit_rs"].sum()) if len(act) else 0.0,
                    n_low_confidence=int((df["data_confidence"] == "low").sum()) if len(df) else 0,
                    by_platform=by("platform"), by_zone=by("zone"), by_category=by("category"), by_issue=by("issue_type"),
                    note="Estimated, online, from the focal first-party feed; cost and recoverable share are assumptions.")

    # ---- explorer
    def series(self, signal: str, platform: int, zone: int, key: int | None = None, as_of: int | None = None,
               d0: int = 0) -> pd.DataFrame:
        if signal not in SIGNAL_NAMES:
            raise KeyError(f"unknown signal {signal!r}; choose one of {SIGNAL_NAMES}")
        s = self.series_df
        m = (s["signal"] == signal) & (s["platform_idx"] == platform) & (s["zone_id"] == zone)
        if signal in ("price", "price_all", "share"):
            keys = sorted(s.loc[m, "key"].unique())
            m &= s["key"] == (keys[0] if key is None and keys else key)
        a = self.last_day if as_of is None else int(as_of)
        out = s[m & s["day"].between(d0, a)].sort_values("day").copy()
        out["date"] = out["day"].map(lambda d: self.date_of(int(d)))
        return out

    def signal_keys(self, signal: str) -> dict[int, str]:
        d = self.dims
        if signal in ("price", "price_all"):
            return {i: n for i, n in enumerate(d["subcategories"])}
        if signal == "share":
            return {int(k): v for k, v in d["brands"].items() if int(k) != d["focal_brand"]}
        return {}

    def dq_days(self, as_of: int | None = None) -> pd.DataFrame:
        a = self.last_day if as_of is None else int(as_of)
        dq = self.dq_df
        out = dq[dq["degraded"] & (dq["day_index"] <= a)].copy()
        z = {int(k): v for k, v in self.dims["zones"].items()}
        out["platform"] = out["platform_idx"].map(lambda i: f"P{int(i) + 1}")
        out["zone"] = out["zone_id"].map(lambda i: z.get(int(i)))
        return out.sort_values(["day_index", "platform_idx"]).reset_index(drop=True)

    # ---- copilot
    def brief(self, as_of: int | None = None) -> dict:
        return self.copilot.brief(as_of).to_dict()

    def ask(self, question: str, as_of: int | None = None) -> dict:
        return self.copilot.ask(question, as_of).to_dict()


_SINGLETON: Service | None = None


def get_service() -> Service:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = Service.from_env()
    return _SINGLETON


def set_service(s: Service | None) -> None:
    global _SINGLETON
    _SINGLETON = s
