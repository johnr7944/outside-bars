"""Data access. Live bars from Alpaca; synthetic bars for offline dev/backtests."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import Config


def synthetic_bars(symbol: str, n: int = 500, seed: int | None = None) -> pd.DataFrame:
    """Geometric-random-walk OHLCV so the whole pipeline runs with no network.

    Deterministic per-symbol when seed is None (hash of symbol), so tests are stable.
    """
    rng = np.random.default_rng(seed if seed is not None else abs(hash(symbol)) % (2**32))
    mu, sigma = 0.0003, 0.012           # daily drift / vol
    rets = rng.normal(mu, sigma, n)
    close = 100 * np.exp(np.cumsum(rets))
    # Build plausible OHLC around the close path
    high = close * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.004, n)))
    open_ = np.r_[close[0], close[:-1]]
    vol = rng.integers(1_000_000, 5_000_000, n)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


class AlpacaData:
    """Thin wrapper over alpaca-py's historical bars. Imported lazily so the
    rest of the system works without the package installed."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        try:
            from alpaca.data.historical import StockHistoricalDataClient  # noqa
            from alpaca.data.requests import StockBarsRequest  # noqa
            from alpaca.data.timeframe import TimeFrame  # noqa
        except ImportError as e:
            raise ImportError(
                "alpaca-py not installed. Run: pip install alpaca-py\n"
                "Or use synthetic_bars() for offline development."
            ) from e
        self._client = StockHistoricalDataClient(cfg.api_key, cfg.api_secret)
        self._StockBarsRequest = StockBarsRequest
        self._TimeFrame = TimeFrame

    def get_bars(self, symbol: str, limit: int | None = None) -> pd.DataFrame:
        limit = limit or self.cfg.history_bars
        tf = {"1Day": self._TimeFrame.Day, "1Hour": self._TimeFrame.Hour,
              "1Min": self._TimeFrame.Minute}.get(self.cfg.timeframe, self._TimeFrame.Day)
        req = self._StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf, limit=limit)
        bars = self._client.get_stock_bars(req).df
        if isinstance(bars.index, pd.MultiIndex):
            bars = bars.xs(symbol, level="symbol")
        return bars.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
