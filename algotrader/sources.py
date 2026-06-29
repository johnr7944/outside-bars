"""Alpha/data sources: Finviz (screening + fundamentals) and Zacks (rank).

Design notes / legal reality:
  * Finviz has no official free API. Two supported modes:
      - "elite": uses YOUR Finviz Elite auth token to pull the official CSV
        export (a paid feature you're entitled to). Preferred.
      - "free": uses the community `finvizfinance` library which scrapes public
        pages. Widely used but technically against Finviz ToS — use at your own
        discretion and respect rate limits.
  * Zacks Rank is proprietary, licensed data. There is no official free API and
    this module will NOT scrape it past a paywall. Instead ZacksSource takes a
    `fetch_fn` you supply (your licensed Zacks API / vendor feed). A MockZacks
    is provided so the pipeline runs offline today.

All sources expose a tiny, swappable interface so the strategy code never cares
where the data came from.
"""
from __future__ import annotations
import io
import logging
import pandas as pd
from .config import Config

log = logging.getLogger("sources")


# ============================== FINVIZ =======================================

class FinvizSource:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def screen(self) -> pd.DataFrame:
        mode = self.cfg.finviz_mode
        if mode == "off":
            return pd.DataFrame(columns=["Ticker"])
        if mode == "elite":
            return self._screen_elite()
        if mode == "free":
            return self._screen_free()
        raise ValueError(f"unknown finviz_mode: {mode}")

    def _screen_elite(self) -> pd.DataFrame:
        """Official Finviz Elite CSV export using the user's own auth token."""
        if not self.cfg.finviz_auth:
            raise RuntimeError("FINVIZ_MODE=elite but FINVIZ_AUTH token is not set")
        import requests  # lazy; only needed in elite mode
        filt = ",".join(self.cfg.finviz_filters)
        order = f"&o={self.cfg.finviz_order}" if self.cfg.finviz_order else ""
        url = ("https://elite.finviz.com/export.ashx"
               f"?v=152&f={filt}{order}&auth={self.cfg.finviz_auth}")
        # Token goes to Finviz's own endpoint only; never logged.
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        return df.head(self.cfg.finviz_top_n)

    def _screen_free(self) -> pd.DataFrame:
        """Community finvizfinance scraper. Respect Finviz ToS + rate limits."""
        from finvizfinance.screener.overview import Overview
        ov = Overview()
        ov.set_filter(filters_dict=self._filters_as_dict())
        # Mirror the Elite sort (e.g. "-marketcap" -> Market Cap. descending).
        order_map = {"marketcap": "Market Cap.", "volume": "Volume", "price": "Price"}
        o = self.cfg.finviz_order.lstrip("-")
        kwargs = {}
        if o in order_map:
            kwargs = {"order": order_map[o], "ascend": not self.cfg.finviz_order.startswith("-")}
        df = ov.screener_view(**kwargs)
        return df.head(self.cfg.finviz_top_n)

    def _filters_as_dict(self) -> dict:
        # finvizfinance wants human-readable filter dict; map a couple of common
        # codes. Extend this mapping for whatever screen you actually want.
        mapping = {
            "cap_midover": ("Market Cap.", "+Mid (over $2bln)"),
            "sh_avgvol_o1000": ("Average Volume", "Over 1M"),
            "sh_opt_short": ("Option/Short", "Shortable"),
            "sh_price_o10": ("Price", "Over $10"),
            "geo_usa": ("Country", "USA"),
        }
        out = {}
        for code in self.cfg.finviz_filters:
            if code in mapping:
                k, v = mapping[code]
                out[k] = v
        return out

    def fundamentals(self, ticker: str) -> dict:
        from finvizfinance.quote import finvizfinance
        return finvizfinance(ticker).ticker_fundament()


class MockFinviz(FinvizSource):
    """Offline screen so the pipeline runs with no network."""
    def screen(self) -> pd.DataFrame:
        return pd.DataFrame({
            "Ticker": ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "PG", "KO", "CAT"],
            "Sector": ["Tech", "Tech", "Tech", "Financial", "Energy",
                       "Consumer", "Consumer", "Industrial"],
            "Price": [212.4, 451.1, 1180.2, 198.0, 118.5, 168.3, 61.2, 345.7],
        }).head(self.cfg.finviz_top_n)

    def fundamentals(self, ticker: str) -> dict:
        return {"Ticker": ticker, "P/E": "28.5", "ROE": "31%"}


# ============================== ZACKS ========================================

class ZacksSource:
    """Pluggable Zacks Rank source. Supply `fetch_fn(ticker) -> int|None` backed
    by YOUR licensed Zacks data. Returns the Zacks Rank 1..5 (1=Strong Buy)."""
    def __init__(self, cfg: Config, fetch_fn=None):
        self.cfg = cfg
        self._fetch = fetch_fn

    def rank(self, ticker: str) -> int | None:
        if self._fetch is None:
            raise RuntimeError(
                "No Zacks fetch_fn provided. Plug in your licensed Zacks API/feed, "
                "or use MockZacks for offline development.")
        try:
            return self._fetch(ticker)
        except Exception:
            log.exception("zacks fetch failed for %s", ticker)
            return None


class MockZacks(ZacksSource):
    """Deterministic pseudo-ranks for offline development (NOT real Zacks data)."""
    def __init__(self, cfg: Config):
        super().__init__(cfg, fetch_fn=None)

    def rank(self, ticker: str) -> int | None:
        return (sum(map(ord, ticker)) % 5) + 1


class CsvZacksSource(ZacksSource):
    """Human-in-the-loop source: YOU (a licensed subscriber) record the ranks you
    read on zacks.com into a CSV, and the system consumes that file. No scraping,
    no credentials in the app. The file is re-read automatically when it changes.

    CSV format (header required):
        ticker,rank,as_of
        AAPL,2,2026-06-29
        MSFT,1,2026-06-29
    """
    def __init__(self, cfg: Config, path: str | None = None):
        super().__init__(cfg, fetch_fn=None)
        self.path = path or cfg.zacks_csv
        self._cache: dict[str, int] = {}
        self._mtime: float | None = None

    def _load(self):
        import os
        if not os.path.exists(self.path):
            log.warning("Zacks CSV not found at %s — no ranks available", self.path)
            self._cache = {}
            return
        mtime = os.path.getmtime(self.path)
        if mtime == self._mtime:
            return  # unchanged
        df = pd.read_csv(self.path)
        cols = {c.lower(): c for c in df.columns}
        tcol, rcol = cols.get("ticker"), cols.get("rank")
        if not tcol or not rcol:
            raise ValueError("Zacks CSV must have 'ticker' and 'rank' columns")
        self._cache = {}
        for _, row in df.iterrows():
            try:
                self._cache[str(row[tcol]).upper().strip()] = int(row[rcol])
            except (ValueError, TypeError):
                continue
        self._mtime = mtime
        log.info("Loaded %d Zacks ranks from %s", len(self._cache), self.path)

    def rank(self, ticker: str) -> int | None:
        self._load()
        return self._cache.get(ticker.upper().strip())
