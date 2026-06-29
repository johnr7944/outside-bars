"""Offline demo: run each registered signal on synthetic data and print stats.
Swap synthetic_bars for AlpacaData once you have keys + alpaca-py installed."""
from algotrader.data import synthetic_bars
from algotrader.signals import SIGNALS
from algotrader.backtest import backtest, summarize

if __name__ == "__main__":
    for sym in ("SPY", "QQQ"):
        bars = synthetic_bars(sym, n=600, seed=42)
        print(f"\n=== {sym} ===")
        for name, fn in SIGNALS.items():
            stats = backtest(bars, fn(bars))
            print(summarize(name, stats))
