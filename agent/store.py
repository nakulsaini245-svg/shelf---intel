"""Data access for the copilot. Reads ONLY observed/public tables and detector/ranker outputs.

Hard rules (tested):
  * `load_observed` is the only table reader and has no latent_* names; the SQL engine refuses any other name.
  * incident files are read through a column allowlist, so answer-key columns that sit in eval files
    (event_id, true_rs, ...) are dropped on read.
  * everything is online: incidents "as of" day D use only data up to D.
SQL backend: DuckDB if installed, else stdlib SQLite (same SELECT-only surface).
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from ml.conformal import ConformalDetector
from ml.features import build_signals, load_observed
from ml.incidents import build_incidents
from ml.ranker import RankerCfg, rank_incidents

OBS_TABLES = ["fact_listing_daily", "fact_search_visibility", "fact_focal_sellout", "scrape_log"]
DIM_TABLES = ["dim_location", "dim_sku", "dim_brand", "dim_calendar"]
SQL_TABLES = OBS_TABLES + DIM_TABLES + ["incidents"]
INCIDENT_COLUMNS = ["rank", "incident_id", "platform_idx", "zone_id", "first_day", "last_day", "decision_day", "signals", "action",
                    "peak_strength", "est_lost_units", "est_lost_units_low", "est_lost_units_high", "est_lost_rs",
                    "est_lost_rs_low", "est_lost_rs_high", "intervention_cost_rs", "recoverable_rs", "net_benefit_rs",
                    "net_benefit_low_rs", "roi", "top_skus", "top_pincodes", "recommendation", "n_alarms", "data_confidence"]
REQUIRED_INCIDENT_COLUMNS = ["incident_id", "platform_idx", "zone_id", "first_day", "decision_day", "signals", "action",
                             "est_lost_units", "est_lost_rs", "intervention_cost_rs", "net_benefit_rs", "recommendation"]
DQ_ABS_THRESHOLD, DQ_REL_THRESHOLD, DQ_SEVERE = 0.20, 3.0, 0.50


class StoreError(RuntimeError):
    pass


def load_incident_file(path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Read an incident CSV keeping only allowlisted columns. Returns (frame, dropped column names)."""
    df = pd.read_csv(path)
    dropped = [c for c in df.columns if c not in INCIDENT_COLUMNS]
    missing = [c for c in REQUIRED_INCIDENT_COLUMNS if c not in df.columns]
    if missing:
        raise StoreError(f"incident file lacks required columns: {missing}")
    keep = df[[c for c in INCIDENT_COLUMNS if c in df.columns]].copy()
    defaults = {"data_confidence": "unknown", "top_skus": "", "top_pincodes": "", "n_alarms": 0, "last_day": keep["first_day"],
                "peak_strength": float("nan"), "est_lost_units_low": keep["est_lost_units"], "est_lost_units_high": keep["est_lost_units"],
                "est_lost_rs_low": keep["est_lost_rs"], "est_lost_rs_high": keep["est_lost_rs"], "recoverable_rs": float("nan"),
                "net_benefit_low_rs": float("nan"), "roi": float("nan"), "rank": range(1, len(keep) + 1)}
    for c, v in defaults.items():                      # optional columns an older / eval file may lack: explicit "unknown", never invented
        if c not in keep:
            keep[c] = v
    for c in ("top_skus", "top_pincodes", "signals", "recommendation", "action", "data_confidence"):
        keep[c] = keep[c].fillna("").astype(str)
    return keep[INCIDENT_COLUMNS], dropped


# ------------------------------------------------------------------------------------------------ SQL
_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|attach|detach|pragma|create|replace|load|copy|export|vacuum|"
                        r"reindex|truncate|call|install|set)\b", re.I)
_TABLE_REF = re.compile(r"\b(?:from|join)\s+([A-Za-z_][\w]*)", re.I)
_CTE = re.compile(r"\b([A-Za-z_]\w*)\s+as\s*\(", re.I)


class SqlEngine:
    """SELECT-only SQL over allowlisted tables. Tables are registered lazily; only allowlisted names can ever be loaded."""

    def __init__(self, loader, allowed=SQL_TABLES, max_rows: int = 200) -> None:
        self.loader, self.allowed, self.max_rows = loader, set(allowed), max_rows
        self.loaded: set[str] = set()
        try:
            import duckdb  # noqa: F401
            self.backend = "duckdb"
            self.conn = duckdb.connect(":memory:")
        except Exception:
            self.backend = "sqlite"
            self.conn = sqlite3.connect(":memory:")

    def validate(self, query: str) -> tuple[str, list[str]]:
        q = re.sub(r"--[^\n]*|/\*.*?\*/", " ", query, flags=re.S).strip().rstrip(";").strip()
        if not q:
            raise StoreError("empty query")
        if ";" in q:
            raise StoreError("only a single statement is allowed")
        if not re.match(r"(?is)^(select|with)\b", q):
            raise StoreError("only SELECT queries are allowed")
        if _FORBIDDEN.search(q):
            raise StoreError("query contains a forbidden keyword")
        if re.search(r"latent", q, re.I):
            raise StoreError("latent (ground-truth) tables are not available to the agent")
        ctes = {m.group(1).lower() for m in _CTE.finditer(q)}
        tables = [t for t in dict.fromkeys(m.group(1) for m in _TABLE_REF.finditer(q)) if t.lower() not in ctes]
        bad = [t for t in tables if t not in self.allowed]
        if bad:
            raise StoreError(f"table(s) not allowed: {bad}; allowed: {sorted(self.allowed)}")
        return q, tables

    @staticmethod
    def _prep(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in out.columns:
            d = out[c].dtype
            if pd.api.types.is_datetime64_any_dtype(d):
                out[c] = out[c].dt.strftime("%Y-%m-%d")
            elif str(d).startswith(("Int", "UInt", "Float")):
                out[c] = out[c].astype("float64")
            elif pd.api.types.is_bool_dtype(d):
                out[c] = out[c].astype("int64")
            elif pd.api.types.is_string_dtype(d) or d == object:
                out[c] = out[c].astype(object).where(out[c].notna(), None)
        return out

    def _register(self, name: str) -> None:
        if name in self.loaded:
            return
        df = self._prep(self.loader(name))
        if self.backend == "duckdb":
            self.conn.register(name, df)
        else:
            self.conn.set_authorizer(None)
            df.to_sql(name, self.conn, index=False)
        self.loaded.add(name)

    def run(self, query: str) -> tuple[pd.DataFrame, str, list[str]]:
        q, tables = self.validate(query)
        for t in tables:
            self._register(t)
        wrapped = f"SELECT * FROM ({q}) AS _q LIMIT {self.max_rows}"
        if self.backend == "sqlite":
            ok = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
            self.conn.set_authorizer(lambda action, *a: sqlite3.SQLITE_OK if action in ok else sqlite3.SQLITE_DENY)
        try:
            df = pd.read_sql_query(wrapped, self.conn) if self.backend == "sqlite" else self.conn.execute(wrapped).df()
        except Exception as e:                                           # surface as a clean, non-leaking error
            raise StoreError(f"query failed: {str(e)[:160]}") from None
        finally:
            if self.backend == "sqlite":
                self.conn.set_authorizer(None)
        return df, q, tables


# ------------------------------------------------------------------------------------------------ store
class DataStore:
    def __init__(self, data_dir: str | Path | None = None, incident_file: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else None
        self._obs: dict[str, pd.DataFrame] | None = None
        self._sig = None
        self._det: ConformalDetector | None = None
        self._alarms: pd.DataFrame | None = None
        self._dq: pd.DataFrame | None = None
        self._inc_cache: dict[int, pd.DataFrame] = {}
        self._engine: SqlEngine | None = None
        self._platforms: list[str] | None = None          # snapshot mode: injected from saved assets (no raw tables)
        self._zone_labels: dict[int, str] | None = None
        self.manifest = json.loads((self.data_dir / "manifest.json").read_text()) if self.data_dir else {}
        self.incident_file = Path(incident_file) if incident_file else None
        self.snapshot_incidents: pd.DataFrame | None = None
        self.dropped_columns: list[str] = []
        if self.incident_file is not None:
            self.snapshot_incidents, self.dropped_columns = load_incident_file(self.incident_file)
            meta = self.incident_file.with_suffix(".json")
            if not self.has_data and meta.exists():                    # horizon / digest / start date of the saved snapshot
                self.manifest = json.loads(meta.read_text())

    # ---- availability of raw data
    @property
    def has_data(self) -> bool:
        return self.data_dir is not None

    @property
    def digest(self) -> str:
        return str(self.manifest.get("config_digest", "snapshot"))

    @property
    def obs(self) -> dict[str, pd.DataFrame]:
        if not self.has_data:
            raise StoreError("observed tables are not loaded (snapshot-only mode)")
        if self._obs is None:
            self._obs = load_observed(self.data_dir)
        return self._obs

    @property
    def n_days(self) -> int:
        if self.manifest.get("n_days"):
            return int(self.manifest["n_days"])
        return int(self.snapshot_incidents["decision_day"].max()) + 1 if self.snapshot_incidents is not None else 0

    @property
    def last_day(self) -> int:
        return self.n_days - 1

    @property
    def start_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.manifest["start_date"])

    def date_of(self, day: int) -> str:
        return (self.start_date + pd.Timedelta(days=int(day))).strftime("%Y-%m-%d") if self.manifest.get("start_date") else f"day {day}"

    def day_of(self, date: str) -> int:
        return int((pd.Timestamp(date) - self.start_date).days)

    def attach_snapshot_dims(self, platforms: list[str], zone_labels: dict[int, str], dq: pd.DataFrame | None = None) -> None:
        """Snapshot mode: supply dimension labels and the saved scrape-health table so data-quality flags work without raw tables."""
        self._platforms, self._zone_labels = list(platforms), {int(k): v for k, v in zone_labels.items()}
        if dq is not None:
            self._dq = dq

    @property
    def has_labels(self) -> bool:
        return self.has_data or self._zone_labels is not None

    @property
    def has_dq(self) -> bool:
        return self.has_data or self._dq is not None

    @property
    def platforms(self) -> list[str]:
        if self._platforms is not None:
            return self._platforms
        return [f"P{i + 1}" for i in range(int(self.obs["fact_listing_daily"]["platform_id"].max()))]

    @property
    def zone_labels(self) -> dict[int, str]:
        if self._zone_labels is not None:
            return self._zone_labels
        loc = self.obs["dim_location"]
        return {int(z): str(l) for z, l in loc.drop_duplicates("zone_id")[["zone_id", "zone_label"]].itertuples(index=False)}

    def zone_pincodes(self, zone: int) -> np.ndarray:
        loc = self.obs["dim_location"]
        return loc.loc[loc["zone_id"] == zone, "pincode_id"].to_numpy()

    # ---- SQL
    def _load_sql_table(self, name: str) -> pd.DataFrame:
        if name == "incidents":
            return self.incidents(self.last_day)[[c for c in INCIDENT_COLUMNS]]
        if name not in OBS_TABLES + DIM_TABLES:
            raise StoreError(f"table not allowed: {name}")
        return self.obs[name]

    @property
    def engine(self) -> SqlEngine:
        if self._engine is None:
            self._engine = SqlEngine(self._load_sql_table)
        return self._engine

    # ---- data quality (scrape health), online
    @property
    def dq(self) -> pd.DataFrame:
        """Per platform x zone x day scrape failure rate (unserviceable attempts excluded) + online baseline."""
        if self._dq is None:
            sc = self.obs["scrape_log"].merge(self.obs["dim_location"][["pincode_id", "zone_id"]], on="pincode_id")
            sc = sc[sc["status"] != "unserviceable"]
            g = sc.assign(failed=(sc["status"] == "failed")).groupby(["platform_id", "zone_id", "day_index"], as_index=False) \
                .agg(attempts=("failed", "size"), failed=("failed", "sum"))
            g["platform_idx"] = g["platform_id"].astype(int) - 1
            g["fail_rate"] = g["failed"] / g["attempts"]
            g = g.sort_values(["platform_idx", "zone_id", "day_index"])
            g["baseline"] = (g.groupby(["platform_idx", "zone_id"])["fail_rate"]
                             .transform(lambda s: s.shift(1).expanding(min_periods=3).median())).fillna(0.04).clip(lower=0.03)
            g["degraded"] = (g["fail_rate"] >= DQ_ABS_THRESHOLD) & (g["fail_rate"] >= DQ_REL_THRESHOLD * g["baseline"])
            g["severe"] = g["fail_rate"] >= DQ_SEVERE
            self._dq = g[["platform_idx", "zone_id", "day_index", "attempts", "failed", "fail_rate", "baseline", "degraded", "severe"]]
        return self._dq

    def dq_window(self, platform: int | None, zone: int | None, d0: int, d1: int) -> pd.DataFrame:
        g = self.dq
        m = g["day_index"].between(d0, d1)
        if platform is not None:
            m &= g["platform_idx"] == platform
        if zone is not None:
            m &= g["zone_id"] == zone
        return g[m]

    # ---- detectors and incidents (online)
    def _run_detector(self) -> None:
        if self._det is None:
            self._sig = build_signals(self.obs)
            self._det = ConformalDetector()
            self._alarms = self._det.run(self._sig)

    def incidents(self, as_of: int) -> pd.DataFrame:
        as_of = int(min(max(as_of, 0), self.last_day))
        if as_of in self._inc_cache:
            return self._inc_cache[as_of]
        if not self.has_data:
            s = self.snapshot_incidents
            out = s[s["decision_day"] <= as_of].copy() if s is not None else pd.DataFrame(columns=INCIDENT_COLUMNS)
            self._inc_cache[as_of] = out
            return out
        self._run_detector()
        al = self._alarms[self._alarms["day"] <= as_of]
        a, inc = build_incidents(al)
        if inc.empty:
            out = pd.DataFrame(columns=INCIDENT_COLUMNS)
        else:
            r = rank_incidents(inc, self._det.bands, self._sig, self.obs, RankerCfg(asof_day=as_of))
            r["n_alarms"] = r["incident_id"].map(a.groupby("incident_id").size()).fillna(0).astype(int)
            conf = []
            for x in r.itertuples():
                w = self.dq_window(int(x.platform_idx), int(x.zone_id), int(x.first_day) - 1, as_of)
                conf.append("low" if bool(w["degraded"].any()) else "normal")
            r["data_confidence"] = conf
            out = r[INCIDENT_COLUMNS].copy()
        self._inc_cache[as_of] = out
        return out

    def write_incident_snapshot(self, path: str | Path, as_of: int | None = None) -> Path:
        """Observed-only incident file (allowlisted columns). Safe to ship with a demo that has no raw data."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.incidents(self.last_day if as_of is None else as_of)[INCIDENT_COLUMNS].to_csv(p, index=False)
        meta = {k: self.manifest.get(k) for k in ("config_digest", "n_days", "start_date", "seed")}
        p.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        return p
