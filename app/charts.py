"""matplotlib figures for the UI (framework-free, so they are testable and render identically anywhere)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

C = dict(line="#1f5fa8", band="#9ec1e6", alarm="#c0392b", dq="#f39c12", fest="#bdbdbd", act="#c0392b", monitor="#8d99a6", asof="#333333")


def _runs(days: np.ndarray, flag: np.ndarray) -> list[tuple[int, int]]:
    out, start, prev = [], None, None
    for d, f in zip(days, flag):
        if f and start is None:
            start = d
        if f:
            prev = d
        if not f and start is not None:
            out.append((start, prev))
            start = None
    if start is not None:
        out.append((start, prev))
    return out


def series_chart(df: pd.DataFrame, title: str, ylabel: str, as_of: int, banded: bool = True, overlay: pd.DataFrame | None = None,
                 overlay_label: str = ""):
    """Observed series with conformal interval, alarm markers, scrape-degraded and festival spans. Data after `as_of` is not drawn."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    d = df[df["day"] <= as_of].sort_values("day")
    legend = []
    if d.empty:
        ax.text(0.5, 0.5, "no data in range", ha="center", va="center", transform=ax.transAxes)
        return fig
    days = d["day"].to_numpy()
    for a, b in _runs(days, d["festival"].to_numpy(bool)):
        ax.axvspan(a - 0.5, b + 0.5, color=C["fest"], alpha=0.18, lw=0)
    if d["festival"].any():
        legend.append(Patch(color=C["fest"], alpha=0.3, label="Public festival calendar"))
    for a, b in _runs(days, d["dq_degraded"].to_numpy(bool)):
        ax.axvspan(a - 0.5, b + 0.5, color=C["dq"], alpha=0.35, lw=0)
    if d["dq_degraded"].any():
        legend.append(Patch(color=C["dq"], alpha=0.5, label="Scrape degraded: values partial / unreliable"))
    if banded and d["lo"].notna().any():
        ax.fill_between(days, d["lo"], d["hi"], color=C["band"], alpha=0.45, lw=0, label="Conformal 95% interval")
        ax.plot(days, d["expected"], color=C["band"], lw=1, ls="--", label="Seasonal expectation")
    if overlay is not None and len(overlay):
        o = overlay[overlay["day"] <= as_of].sort_values("day")
        ax.plot(o["day"], o["value"], color="#7f8c8d", lw=1.2, ls=":", label=overlay_label)
    ax.plot(days, d["value"], color=C["line"], lw=1.6, label="Observed")
    al = d[d["alarm"]]
    if len(al):
        ax.scatter(al["day"], al["value"], color=C["alarm"], s=26, zorder=5, label="Alarm (after data-quality / calendar gates)")
    ax.axvline(as_of, color=C["asof"], lw=0.8, ls="-.")
    ax.set_xlim(max(days.min() - 1, 0), max(as_of + 1, days.max() + 1))
    ax.set_xlabel("day")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(alpha=0.25)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + legend, l + [p.get_label() for p in legend], fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    fig.tight_layout()
    return fig


def risk_bar(df: pd.DataFrame, top: int = 10):
    """Estimated revenue at risk per incident with its low/high bounds, coloured by recommendation."""
    fig, ax = plt.subplots(figsize=(9, max(2.2, 0.38 * min(top, max(len(df), 1)) + 1.0)))
    d = df.head(top).iloc[::-1]
    if d.empty:
        ax.text(0.5, 0.5, "no incidents for these filters", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig
    y = np.arange(len(d))
    ax.barh(y, d["est_lost_rs"], color=[C["act"] if r == "act" else C["monitor"] for r in d["recommendation"]], alpha=0.85)
    ax.errorbar(d["est_lost_rs"], y, xerr=[(d["est_lost_rs"] - d["est_lost_rs_low"]).clip(lower=0), (d["est_lost_rs_high"] - d["est_lost_rs"]).clip(lower=0)],
                fmt="none", ecolor="#333", elinewidth=1, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"#{r.rank} {r.platform} {r.zone} ({r.category}){' ⚠' if r.data_confidence == 'low' else ''}" for r in d.itertuples()], fontsize=8)
    ax.set_xlabel("Estimated revenue at risk (Rs), bars show low-high bound")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(handles=[Patch(color=C["act"], label="act (net benefit > 0)"), Patch(color=C["monitor"], label="monitor")], fontsize=7, loc="lower right")
    fig.tight_layout()
    return fig
