"""Fill `EstimateSnapshot`s from yfinance, and accrue them into a point-in-time store.

This is the free data leg of the Zacks front-run build. yfinance exposes exactly
the fields the reconstruction needs, per ticker:

    eps_trend        rows 0q/+1q/0y/+1y  x  current/7daysAgo/30daysAgo/60daysAgo/90daysAgo
                     -> consensus at each lookback  -> Magnitude
    eps_revisions    rows ...            x  upLast7days/upLast30days/downLast30days/downLast7Days
                     -> revision counts             -> Agreement
    earnings_history quarters            x  surprisePercent (already a fraction)
                     -> recent surprises            -> Surprise

'0y' is the current fiscal year (FY1), '0q' the current quarter (FQ1).

NOT AVAILABLE FREE: Zacks' proprietary "most-accurate estimate," so the Upside
factor stays unpopulated (the scorer neutralizes it). Swap in a feed that has it
(FMP/Zacks) later and this loader is the only file that changes.

POINT-IN-TIME DISCIPLINE: yfinance returns only a *current* snapshot — there is no
look-back. So we timestamp each pull with an `as_of` date and append to a store,
building a clean, look-ahead-free history going forward. Start today; a backtestable
series accrues over time (or buy look-back history separately and load it the same way).

The yfinance dependency is injected (`tk=` / a factory), so every function here is
unit-tested against fake DataFrames with no network.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import time
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from .zacks_proxy import EstimateSnapshot

log = logging.getLogger("zacks_data")

# yfinance's curl backend needs a CA bundle that includes any TLS-intercepting root
# (corporate proxy / AV). Callers on such machines can pass a bundle path here.
def apply_ca_bundle(path: str) -> None:
    """Point the curl/OpenSSL backends at a CA bundle (e.g. an exported Windows
    trust store) so yfinance's HTTPS calls verify behind an intercepting proxy."""
    os.environ["CURL_CA_BUNDLE"] = path
    os.environ["SSL_CERT_FILE"] = path


def _num(x) -> float | None:
    """Coerce a cell to float, mapping NaN/None/blank to None."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def _cell(df: pd.DataFrame | None, row: str, col: str) -> float | None:
    """Fetch df.loc[row, col] defensively: tolerates a missing df, missing row,
    and case-varying column names (yfinance mixes 'downLast30days'/'downLast7Days')."""
    if df is None or getattr(df, "empty", True):
        return None
    if row not in df.index:
        return None
    if col in df.columns:
        c = col
    else:
        lower = {str(k).lower(): k for k in df.columns}
        c = lower.get(col.lower())
        if c is None:
            return None
    return _num(df.loc[row, c])


def _int(x: float | None) -> int | None:
    return None if x is None else int(x)


def snapshot_from_yf(ticker: str, tk=None) -> EstimateSnapshot:
    """Build an EstimateSnapshot for `ticker` from a yfinance Ticker-like object
    `tk` (must expose `.eps_trend`, `.eps_revisions`, `.earnings_history`). If `tk`
    is None a real yfinance.Ticker is created. Every field degrades to None on any
    fetch error, so a sparse or offline name yields a mostly-empty (but valid) snapshot."""
    if tk is None:  # pragma: no cover - exercised only in live runs, not unit tests
        import yfinance as yf
        tk = yf.Ticker(ticker)

    def _safe(attr):
        try:
            return getattr(tk, attr)
        except Exception as e:  # network / parse / missing module
            log.debug("%s.%s failed: %r", ticker, attr, e)
            return None

    trend = _safe("eps_trend")
    rev = _safe("eps_revisions")
    hist = _safe("earnings_history")

    # Surprises: earnings_history is indexed by quarter ascending; we want most
    # recent first, up to 4.
    surprises: list[float] | None = None
    if hist is not None and not getattr(hist, "empty", True) and "surprisePercent" in hist.columns:
        try:
            ordered = hist.sort_index()  # ascending
            vals = [_num(v) for v in ordered["surprisePercent"].tolist()]
            vals = [v for v in vals if v is not None]
            if vals:
                surprises = vals[::-1][:4]  # most recent first
        except Exception as e:  # pragma: no cover - defensive
            log.debug("%s surprises parse failed: %r", ticker, e)

    return EstimateSnapshot(
        ticker=ticker.upper().strip(),
        # Magnitude — FY1 ('0y') and FQ1 ('0q') consensus at each lookback.
        eps_fy1=_cell(trend, "0y", "current"),
        eps_fy1_7d=_cell(trend, "0y", "7daysAgo"),
        eps_fy1_30d=_cell(trend, "0y", "30daysAgo"),
        eps_fy1_60d=_cell(trend, "0y", "60daysAgo"),
        eps_fy1_90d=_cell(trend, "0y", "90daysAgo"),
        eps_fq1=_cell(trend, "0q", "current"),
        eps_fq1_30d=_cell(trend, "0q", "30daysAgo"),
        eps_fq1_60d=_cell(trend, "0q", "60daysAgo"),
        # Agreement — FY1 revision counts.
        up_7d=_int(_cell(rev, "0y", "upLast7days")),
        up_30d=_int(_cell(rev, "0y", "upLast30days")),
        down_7d=_int(_cell(rev, "0y", "downLast7Days")),
        down_30d=_int(_cell(rev, "0y", "downLast30days")),
        # Upside — no free most-accurate estimate; left neutral.
        most_accurate_fy1=None,
        surprises=surprises,
    )


def load_universe(
    tickers: Iterable[str],
    ticker_factory: Callable[[str], object] | None = None,
    sleep: float = 0.0,
) -> list[EstimateSnapshot]:
    """Pull snapshots for many tickers. `ticker_factory(ticker)` returns a
    yfinance-Ticker-like object (defaults to yfinance.Ticker); inject a fake in
    tests. `sleep` seconds between names is polite rate-limiting for live runs.
    Names that raise are skipped (logged), not fatal."""
    if ticker_factory is None:  # pragma: no cover - live path
        import yfinance as yf
        ticker_factory = yf.Ticker

    out: list[EstimateSnapshot] = []
    for t in tickers:
        try:
            out.append(snapshot_from_yf(t, tk=ticker_factory(t)))
        except Exception as e:  # pragma: no cover - defensive
            log.warning("skip %s: %r", t, e)
        if sleep:
            time.sleep(sleep)
    return out


# --------------------------------------------------------------------------- #
# Point-in-time store (forward accrual).                                       #
# Wide format: one row per (as_of, ticker) with the raw snapshot fields, so the #
# universe can be re-scored later with any weights. `surprises` is JSON-encoded. #
# --------------------------------------------------------------------------- #
_SCALAR_FIELDS = [
    "eps_fy1", "eps_fy1_7d", "eps_fy1_30d", "eps_fy1_60d", "eps_fy1_90d",
    "eps_fq1", "eps_fq1_30d", "eps_fq1_60d",
    "up_7d", "down_7d", "up_30d", "down_30d", "most_accurate_fy1",
]


def snapshots_to_frame(snaps: Sequence[EstimateSnapshot], as_of: str | None = None) -> pd.DataFrame:
    """Serialize snapshots to a wide DataFrame stamped with `as_of` (ISO date;
    defaults to today). `surprises` is stored as a JSON string."""
    if as_of is None:
        as_of = _dt.date.today().isoformat()
    rows = []
    for s in snaps:
        row = {"as_of": as_of, "ticker": s.ticker}
        for f in _SCALAR_FIELDS:
            row[f] = getattr(s, f)
        row["surprises"] = json.dumps(list(s.surprises) if s.surprises else [])
        rows.append(row)
    return pd.DataFrame(rows, columns=["as_of", "ticker"] + _SCALAR_FIELDS + ["surprises"])


def frame_to_snapshots(df: pd.DataFrame) -> list[EstimateSnapshot]:
    """Inverse of snapshots_to_frame for one date's rows (ignores as_of)."""
    out = []
    for _, row in df.iterrows():
        kwargs = {f: _num(row.get(f)) for f in _SCALAR_FIELDS}
        for cnt in ("up_7d", "down_7d", "up_30d", "down_30d"):
            kwargs[cnt] = _int(kwargs[cnt])
        raw = row.get("surprises")
        surprises = json.loads(raw) if isinstance(raw, str) and raw else None
        out.append(EstimateSnapshot(ticker=str(row["ticker"]), surprises=surprises or None, **kwargs))
    return out


def append_to_store(df: pd.DataFrame, path: str) -> pd.DataFrame:
    """Append rows to a CSV store, de-duplicating on (as_of, ticker) so re-running
    a day's pull overwrites rather than duplicates. Returns the full store."""
    if os.path.exists(path):
        existing = pd.read_csv(path)
        combined = pd.concat([existing, df], ignore_index=True)
    else:
        combined = df.copy()
    combined = combined.drop_duplicates(subset=["as_of", "ticker"], keep="last").reset_index(drop=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    combined.to_csv(path, index=False)
    return combined
