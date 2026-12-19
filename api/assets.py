"""Precompute the small, observed-only bundle the app needs when raw tables are not deployed.

    python -m api.assets --data data/world_v1 --out app/assets

dims.json       platforms, zones, categories, brands, SKUs, horizon, digest   (public dimensions)
series.csv.gz   daily signal panels with conformal expectation/interval, alarm, scrape-degraded and festival flags
dq.csv.gz       scrape failure rate per platform x zone x day with the degraded/severe flags the agent uses
incidents.csv   ranked incidents (allowlisted columns, as of the last day)
Nothing here is derived from latent_* tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agent.store import DataStore

SIGNALS = {   # asset signal -> (panel name, band name or None, label, unit)
    "avail": ("avail", "avail", "Availability (share of successful reads in stock)", "share"),
    "focal_units": ("focal_units", "focal_units", "Focal brand sell-out (units/day, first-party)", "units"),
    "price": ("price_nopromo", "price", "Shelf price, non-promo rows (Rs, subcategory mean)", "Rs"),
    "price_all": ("price_all", None, "Shelf price incl. promo rows (Rs, subcategory mean)", "Rs"),
    "promo": ("focal_promo", None, "Focal brand promo share of listings", "share"),
    "share": ("share", "share", "Competitor brand share of sponsored slots", "share"),
    "scrape": ("scrape", "scrape", "Scrape failure rate", "share"),
}


def build(store: DataStore) -> dict[str, pd.DataFrame | dict]:
    store._run_detector()
    sig, det, al = store._sig, store._det, store._alarms
    T = sig.n_days
    frames = []
    alarm_key = {(r.signal, int(r.platform_idx), int(r.zone_id), int(r.key), int(r.day)) for r in al.itertuples()}
    dq = store.dq
    dq_deg = {(int(r.platform_idx), int(r.zone_id), int(r.day_index)) for r in dq[dq["degraded"]].itertuples()}
    fest = sig.festival
    for name, (panel, band, _, _) in SIGNALS.items():
        p = sig.panels[panel]
        E, q = (det.bands[band][0], det.bands[band][1]) if band else (np.full_like(p.values, np.nan),) * 2
        S = p.values.shape[0]
        pl, zn, ky = (p.meta[c].to_numpy() for c in ("platform_idx", "zone_id", "key"))
        for i in range(S):
            for t in range(T):
                v = p.values[i, t]
                if np.isnan(v):
                    continue
                e, qq = E[i, t], q[i, t]
                frames.append((name, int(pl[i]), int(zn[i]), int(ky[i]), t, float(v),
                               None if np.isnan(e) else float(e), None if np.isnan(e) or np.isnan(qq) else float(e - qq),
                               None if np.isnan(e) or np.isnan(qq) else float(e + qq),
                               (name, int(pl[i]), int(zn[i]), int(ky[i]), t) in alarm_key,
                               (int(pl[i]), int(zn[i]), t) in dq_deg, bool(fest[int(zn[i]), t])))
    series = pd.DataFrame(frames, columns=["signal", "platform_idx", "zone_id", "key", "day", "value", "expected", "lo", "hi",
                                           "alarm", "dq_degraded", "festival"]).round(4)
    obs = store.obs
    sku, brand = obs["dim_sku"], obs["dim_brand"]
    subcats = sorted(sku["subcategory"].unique())
    dims = dict(config_digest=store.digest, n_days=store.n_days, start_date=str(store.start_date.date()), seed=store.manifest.get("seed"),
                platforms=store.platforms, zones={int(k): v for k, v in store.zone_labels.items()}, subcategories=subcats,
                brands={int(r.brand_id): str(r["name"]) for _, r in brand.iterrows()},
                focal_brand=int(brand.loc[brand["is_focal"], "brand_id"].iloc[0]),
                skus=[dict(sku_id=int(r.sku_id), name=str(r["name"]), subcategory=str(r.subcategory), brand_id=int(r.brand_id))
                      for _, r in sku.iterrows()],
                signals={k: dict(label=v[2], unit=v[3], banded=v[1] is not None) for k, v in SIGNALS.items()})
    return dict(series=series, dq=dq.round(4), dims=dims, incidents=store.incidents(store.last_day))


def write(store: DataStore, out: str | Path) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    b = build(store)
    b["series"].to_csv(out / "series.csv.gz", index=False)
    b["dq"].to_csv(out / "dq.csv.gz", index=False)
    (out / "dims.json").write_text(json.dumps(b["dims"], indent=1))
    b["incidents"].to_csv(out / "incidents.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/world_v1")
    ap.add_argument("--out", default="app/assets")
    a = ap.parse_args()
    p = write(DataStore(a.data), a.out)
    print("wrote", [f"{f.name} {f.stat().st_size // 1024}KB" for f in sorted(p.iterdir())])


if __name__ == "__main__":
    main()
