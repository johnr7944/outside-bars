"""Real-history backtest of the outside-bar LONG/SHORT strategy over the Finviz
top-N (by market cap) universe, using actual OHLCV from Yahoo (yfinance).

The universe comes from the live Finviz screen (FinvizSource); the price history
comes from Yahoo. The SAME signals.outside_bar() that runs live is evaluated
here, so there's no logic drift between backtest and production.

  Long  : bullish outside bar (HH+LL, closes up)   -> stop at the bar's low
  Short : bearish outside bar (HH+LL, closes down)  -> stop at the bar's high
  Exit  : close beyond the stop, or an opposite outside bar (flip)

Aggregation is an equal-weight portfolio: each name's per-bar strategy return is
pooled and averaged across the universe (rebalanced each bar). This is a signal
evaluation, NOT a fill simulator (flat cost only, no slippage/borrow modelling).

Usage:
    python backtest_real.py --timeframe 1d  --period 1y  --top 250
    python backtest_real.py --timeframe 1h  --period 1y
    python backtest_real.py --timeframe 5m              # auto-clamped to ~60d

Yahoo intraday lookback caps (free): 1h<=730d, 30m/15m/5m<=60d, 1d=full.
"""
from __future__ import annotations
import argparse
import sys
import numpy as np
import pandas as pd

from algotrader.config import Config
from algotrader.sources import FinvizSource
from algotrader.signals import outside_bar

# Bars per year, for annualizing CAGR / Sharpe at each timeframe.
ANN = {"1d": 252, "1h": 252 * 7, "30m": 252 * 13, "15m": 252 * 26, "5m": 252 * 78}
# Yahoo's max intraday history (days) per interval. 1d effectively unlimited.
YF_MAX_DAYS = {"1d": 100_000, "1h": 730, "30m": 60, "15m": 60, "5m": 60}
# Map our timeframe codes to yfinance interval strings.
YF_INTERVAL = {"1d": "1d", "1h": "1h", "30m": "30m", "15m": "15m", "5m": "5m"}


def get_universe(top_n: int) -> list[str]:
    cfg = Config()
    df = FinvizSource(cfg).screen()
    if "Ticker" not in df.columns:
        raise SystemExit("Finviz screen returned no 'Ticker' column")
    return [str(t).strip().upper() for t in df["Ticker"].tolist()][:top_n]


def fetch(symbol: str, interval: str, days: int) -> pd.DataFrame | None:
    import yfinance as yf
    period = f"{days}d" if interval != "1d" else "1y"
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True,
                     progress=False, threads=False)
    if df is None or df.empty:
        return None
    # yfinance sometimes returns MultiIndex columns even for one symbol.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    need = ["open", "high", "low", "close", "volume"]
    if not all(c in df.columns for c in need):
        return None
    return df[need].dropna()


def strat_returns(df: pd.DataFrame, cost_bps: float, confirm_breakout: bool = False,
                  invert: bool = False, allow_short: bool = True,
                  trend: int = 0) -> tuple[pd.Series, pd.Series]:
    """Per-bar strategy return and the held position series (in {-1,0,1})."""
    pos = outside_bar(df, trend=trend, allow_short=allow_short,
                      confirm_breakout=confirm_breakout)
    if invert:                       # fade the pattern instead of following it
        pos = -pos
    pos = pos.shift(1).fillna(0).clip(-1, 1)
    ret = df["close"].astype(float).pct_change().fillna(0)
    costs = pos.diff().abs().fillna(0) * (cost_bps / 10_000.0)
    return pos * ret - costs, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeframe", default="1d", choices=list(ANN))
    ap.add_argument("--period", default="1y", help="requested window (e.g. 1y)")
    ap.add_argument("--top", type=int, default=250)
    ap.add_argument("--cost-bps", type=float, default=1.0)
    ap.add_argument("--max-symbols", type=int, default=0, help="0 = no limit (debug)")
    ap.add_argument("--invert", action="store_true", help="fade outside bars (flip sign)")
    ap.add_argument("--confirm-breakout", action="store_true",
                    help="wait for a close beyond the bar extreme before entering")
    ap.add_argument("--long-only", action="store_true", help="disable shorts")
    ap.add_argument("--trend", type=int, default=0, help="SMA trend-filter length (0=off)")
    args = ap.parse_args()

    tf = args.timeframe
    req_days = 365 if args.period == "1y" else int(args.period.rstrip("d"))
    days = min(req_days, YF_MAX_DAYS[tf])
    clamped = days < req_days

    variant = []
    if args.invert: variant.append("INVERTED")
    if args.confirm_breakout: variant.append("confirm_breakout")
    if args.long_only: variant.append("long-only")
    if args.trend: variant.append(f"trend{args.trend}")
    print(f"=== Outside-bar backtest | timeframe={tf} | "
          f"variant={'+'.join(variant) if variant else 'baseline'} ===")
    print(f"requested {req_days}d -> using {days}d"
          + ("  (CLAMPED by Yahoo intraday cap)" if clamped else ""))

    universe = get_universe(args.top)
    if args.max_symbols:
        universe = universe[: args.max_symbols]
    print(f"universe: {len(universe)} names (top {args.top} by market cap)")

    interval = YF_INTERVAL[tf]
    series: dict[str, pd.Series] = {}
    per_name = []          # (symbol, cagr, trades, net_pos)
    n_fetched = n_skip = 0

    for i, sym in enumerate(universe, 1):
        try:
            df = fetch(sym, interval, days)
        except Exception as e:
            df = None
            if i <= 5:
                print(f"  fetch error {sym}: {type(e).__name__}: {str(e)[:80]}")
        if df is None or len(df) < 30:
            n_skip += 1
            continue
        n_fetched += 1
        sret, pos = strat_returns(df, args.cost_bps,
                                  confirm_breakout=args.confirm_breakout,
                                  invert=args.invert,
                                  allow_short=not args.long_only,
                                  trend=args.trend)
        series[sym] = sret
        eq = (1 + sret).cumprod()
        n = len(sret)
        cagr = eq.iloc[-1] ** (ANN[tf] / max(n, 1)) - 1
        trades = int((pos.diff().abs() > 0).sum())
        per_name.append((sym, float(cagr), trades, float(pos.mean())))
        if i % 50 == 0:
            print(f"  ...{i}/{len(universe)} fetched={n_fetched} skipped={n_skip}")

    if not series:
        raise SystemExit("No price data fetched — aborting.")

    # Equal-weight portfolio: mean of per-name strategy returns each bar.
    panel = pd.DataFrame(series).sort_index()
    port = panel.mean(axis=1, skipna=True).fillna(0)
    eq = (1 + port).cumprod()
    n = len(port)
    cagr = eq.iloc[-1] ** (ANN[tf] / max(n, 1)) - 1
    vol = port.std() * np.sqrt(ANN[tf])
    sharpe = (port.mean() * ANN[tf]) / vol if vol > 0 else 0.0
    maxdd = (eq / eq.cummax() - 1).min()
    total_trades = sum(t for _, _, t, _ in per_name)
    avg_net_pos = np.mean([p for *_, p in per_name])     # >0 net long, <0 net short
    pct_profitable = np.mean([c > 0 for _, c, _, _ in per_name]) if per_name else 0
    exposure = float((panel != 0).mean(axis=1).mean())

    print("\n" + "=" * 64)
    print(f"PORTFOLIO ({n_fetched} names, equal-weight, {tf}, {days}d window)")
    print("=" * 64)
    print(f"  Total return     : {eq.iloc[-1] - 1:+.1%}")
    print(f"  CAGR (annualized): {cagr:+.1%}")
    print(f"  Sharpe           : {sharpe:.2f}")
    print(f"  Max drawdown     : {maxdd:+.1%}")
    print(f"  Avg exposure     : {exposure:.0%} of names in a position")
    print(f"  Net positioning  : {avg_net_pos:+.2f}  (+1=all long, -1=all short)")
    print(f"  Total trades     : {total_trades:,} across {n_fetched} names")
    print(f"  Names profitable : {pct_profitable:.0%}")
    print(f"  Bars (per name~) : {n:,}")

    best = sorted(per_name, key=lambda x: x[1], reverse=True)[:5]
    worst = sorted(per_name, key=lambda x: x[1])[:5]
    print("\n  Best 5 names :", ", ".join(f"{s} {c:+.0%}" for s, c, *_ in best))
    print("  Worst 5 names:", ", ".join(f"{s} {c:+.0%}" for s, c, *_ in worst))
    if clamped:
        print(f"\n  NOTE: {tf} clamped to {days}d (Yahoo free intraday cap). For a true"
              f"\n  1-year {tf} test, wire a fuller data feed (Alpaca/Polygon).")


if __name__ == "__main__":
    main()
