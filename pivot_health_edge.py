"""Edge test: does 'health at the pivot' add forward-return edge?

Idea (John's): buy HEALTHY stocks on pivot lows, sell CHALLENGED stocks on
pivot highs. Before building any trade logic, we test the *raw signal* the same
way the outside-bar work was validated: tag every pivot, classify the stock's
health at that bar, and measure forward returns by bucket. No exit rules, no
fills -- just "does the health filter earn its keep?"

Definitions (v1):
  pivot low  : fractal low  -- bar's low strictly below the k bars each side.
  pivot high : fractal high -- mirror. Confirmed k bars later (entry = confirm
               bar's close), so there is NO look-ahead in the entry timing.
  healthy    : close > SMA(sma) AND SMA rising AND 6mo rel-strength vs SPY > rs_min
  challenged : close < SMA(sma) AND SMA falling AND 6mo rel-strength vs SPY < -rs_min
  (anything in between = neutral = no trade)

Buckets compared (the science):
  healthy    + pivot low   <- the LONG thesis
  challenged + pivot low   <- buying dips in weak names (should be worse)
  healthy    + pivot high  <- selling strength in strong names (should be worse)
  challenged + pivot high  <- the SHORT thesis
  ALL pivot lows / highs   <- the control (health filter OFF)
  random entry (all bars)  <- the baseline

'signal_ret' = forward return for longs, NEGATED for shorts (so >0 = the trade
worked either way). 'edge' = signal_ret minus the same-side random baseline.

Usage:
  python pivot_health_edge.py --top 250 --period 3y
  python pivot_health_edge.py --symbols AAPL,MSFT,NVDA,XOM,PFE --period 5y
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd


NEED = ["open", "high", "low", "close", "volume"]


def _tidy(sub: pd.DataFrame) -> pd.DataFrame | None:
    sub = sub.rename(columns=str.lower)
    if not all(c in sub.columns for c in NEED):
        return None
    sub = sub[NEED].dropna()
    return sub if len(sub) else None


def fetch(symbol: str, period: str) -> pd.DataFrame | None:
    """Single-symbol download (used for SPY)."""
    import yfinance as yf
    df = yf.download(symbol, period=period, interval="1d", auto_adjust=True,
                     progress=False, threads=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return _tidy(df)


def batch_fetch(symbols: list[str], period: str, chunk: int = 60) -> dict[str, pd.DataFrame]:
    """Download many symbols in chunks (one request per chunk, threaded). Far more
    robust from a datacenter IP than N sequential calls. Returns {sym: ohlcv}."""
    import time
    import yfinance as yf
    out: dict[str, pd.DataFrame] = {}
    for start in range(0, len(symbols), chunk):
        grp = symbols[start:start + chunk]
        data = None
        for attempt in range(2):
            try:
                data = yf.download(grp, period=period, interval="1d", auto_adjust=True,
                                   group_by="ticker", threads=True, progress=False)
                if data is not None and not data.empty:
                    break
            except Exception:
                data = None
            time.sleep(3)
        if data is None or data.empty:
            print(f"  chunk {start//chunk+1}: no data for {len(grp)} names")
            continue
        multi = isinstance(data.columns, pd.MultiIndex)
        for s in grp:
            try:
                sub = data[s].copy() if multi else data.copy()
            except KeyError:
                continue
            tidy = _tidy(sub)
            if tidy is not None:
                out[s] = tidy
        print(f"  chunk {start//chunk+1}: {len([s for s in grp if s in out])}/{len(grp)} ok "
              f"(cumulative {len(out)})")
        time.sleep(1)
    return out


def get_universe_sp500() -> list[str]:
    """Current S&P 500 constituents from Wikipedia — clean, liquid, reproducible."""
    import io
    import requests
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=25).text
    df = pd.read_html(io.StringIO(html))[0]
    col = "Symbol" if "Symbol" in df.columns else df.columns[0]
    # Yahoo uses '-' where S&P uses '.' (BRK.B -> BRK-B)
    return [str(s).strip().upper().replace(".", "-") for s in df[col].tolist()]


def get_universe_finviz(top_n: int) -> list[str]:
    from algotrader.config import Config
    from algotrader.sources import FinvizSource
    df = FinvizSource(Config()).screen()
    if "Ticker" not in df.columns:
        raise SystemExit("Finviz screen returned no 'Ticker' column")
    return [str(t).strip().upper() for t in df["Ticker"].tolist()][:top_n]


def find_pivots(low: np.ndarray, high: np.ndarray, k: int):
    """Return boolean arrays (pivot_low, pivot_high). A pivot at i is strictly
    more extreme than all k bars on each side; it is only knowable at bar i+k."""
    n = len(low)
    plo = np.zeros(n, dtype=bool)
    phi = np.zeros(n, dtype=bool)
    for i in range(k, n - k):
        lo = low[i]
        hi = high[i]
        if lo < low[i - k:i].min() and lo < low[i + 1:i + k + 1].min():
            plo[i] = True
        if hi > high[i - k:i].max() and hi > high[i + 1:i + k + 1].max():
            phi[i] = True
    return plo, phi


def health_state(df: pd.DataFrame, spy_close: pd.Series, sma: int, slope: int,
                 rs_days: int, rs_min: float) -> tuple[np.ndarray, np.ndarray]:
    """Boolean arrays (healthy, challenged), aligned to df, no look-ahead."""
    c = df["close"]
    ma = c.rolling(sma).mean()
    ma_rising = ma.diff(slope) > 0
    ma_falling = ma.diff(slope) < 0
    stock_rs = c / c.shift(rs_days) - 1.0
    spy = spy_close.reindex(df.index).ffill()
    spy_rs = spy / spy.shift(rs_days) - 1.0
    rel = (stock_rs - spy_rs)
    healthy = (c > ma) & ma_rising & (rel > rs_min)
    challenged = (c < ma) & ma_falling & (rel < -rs_min)
    return healthy.fillna(False).values, challenged.fillna(False).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sp500", choices=["sp500", "finviz"],
                    help="constituent source (sp500=Wikipedia, clean/reproducible)")
    ap.add_argument("--top", type=int, default=0, help="cap universe size (0=all)")
    ap.add_argument("--max-symbols", type=int, default=0, help="0 = no limit")
    ap.add_argument("--symbols", default="", help="comma list; overrides --universe")
    ap.add_argument("--period", default="3y", help="yfinance period, e.g. 3y, 5y, max")
    ap.add_argument("--k", type=int, default=3, help="pivot half-window")
    ap.add_argument("--horizons", default="5,10,20", help="forward-return horizons (bars)")
    ap.add_argument("--sma", type=int, default=200)
    ap.add_argument("--slope", type=int, default=20, help="bars over which SMA slope is measured")
    ap.add_argument("--rs-days", type=int, default=126, help="rel-strength lookback (~6mo)")
    ap.add_argument("--rs-min", type=float, default=0.0, help="rel-strength threshold")
    args = ap.parse_args()

    horizons = [int(h) for h in args.horizons.split(",")]
    hmax = max(horizons)

    if args.symbols.strip():
        universe = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    elif args.universe == "finviz":
        universe = get_universe_finviz(args.top or 250)
    else:
        universe = get_universe_sp500()
    if args.top:
        universe = universe[: args.top]
    if args.max_symbols:
        universe = universe[: args.max_symbols]
    print(f"universe: {len(universe)} names ({args.universe}) | period={args.period} "
          f"| k={args.k} | sma={args.sma} slope={args.slope} | rs={args.rs_days}d/{args.rs_min}")

    spy = fetch("SPY", args.period)
    if spy is None:
        raise SystemExit("could not fetch SPY (needed for relative strength)")
    spy_close = spy["close"]

    print("downloading price history (batched)...")
    prices = batch_fetch(universe, args.period)
    print(f"fetched {len(prices)}/{len(universe)} names with usable history")
    min_bars = args.sma + args.rs_days + hmax + 2 * args.k

    # Collect per-event rows: dict of lists.
    rows = {"kind": [], "healthy": [], "challenged": []}
    for h in horizons:
        rows[f"fwd{h}"] = []
    all_fwd = {h: [] for h in horizons}   # random-entry baseline (every bar)

    n_ok = n_skip = 0
    for idx, (sym, df) in enumerate(prices.items(), 1):
        if df is None or len(df) < min_bars:
            n_skip += 1
            continue
        n_ok += 1

        close = df["close"].values
        plo, phi = find_pivots(df["low"].values, df["high"].values, args.k)
        healthy, challenged = health_state(df, spy_close, args.sma, args.slope,
                                           args.rs_days, args.rs_min)
        n = len(close)

        # random-entry baseline: forward return from every bar
        for h in horizons:
            fr = close[h:] / close[:-h] - 1.0
            all_fwd[h].extend(fr.tolist())

        # events are recognized at the CONFIRM bar = pivot_index + k
        for i in range(n):
            if not (plo[i] or phi[i]):
                continue
            entry = i + args.k                 # first bar we could act on
            if entry + hmax >= n:
                continue
            base = close[entry]
            rec_fwd = {h: close[entry + h] / base - 1.0 for h in horizons}
            rows["kind"].append("low" if plo[i] else "high")
            rows["healthy"].append(bool(healthy[entry]))
            rows["challenged"].append(bool(challenged[entry]))
            for h in horizons:
                rows[f"fwd{h}"].append(rec_fwd[h])

        if idx % 100 == 0:
            print(f"  ...processed {idx}/{len(prices)}  ok={n_ok} skip={n_skip}")

    ev = pd.DataFrame(rows)
    if ev.empty:
        raise SystemExit("no events collected -- widen period or universe")

    base_mean = {h: float(np.mean(all_fwd[h])) for h in horizons}

    def report(label: str, mask: pd.Series, short: bool):
        sub = ev[mask]
        n = len(sub)
        if n == 0:
            print(f"  {label:<26} n=0")
            return
        cells = []
        for h in horizons:
            raw = sub[f"fwd{h}"].mean()
            sig = -raw if short else raw
            base = -base_mean[h] if short else base_mean[h]
            edge = sig - base
            hit = (( -sub[f"fwd{h}"] if short else sub[f"fwd{h}"]) > 0).mean()
            cells.append(f"{sig*100:+5.2f}% (edge {edge*100:+4.2f}, hit {hit*100:2.0f}%)")
        print(f"  {label:<26} n={n:<6} " + " | ".join(cells))

    hz = "  ".join(f"{h}d" for h in horizons)
    print("\n" + "=" * 96)
    print(f"FORWARD SIGNAL RETURNS by bucket  (horizons: {hz})  "
          f"[{n_ok} names, {len(ev):,} pivots]")
    print(f"random-entry baseline: " +
          " ".join(f"{h}d {base_mean[h]*100:+.2f}%" for h in horizons))
    print("=" * 96)
    print("LONGS (pivot lows):")
    report("healthy + pivot low", (ev.kind == "low") & ev.healthy, short=False)
    report("challenged + pivot low", (ev.kind == "low") & ev.challenged, short=False)
    report("ALL pivot lows (no filter)", (ev.kind == "low"), short=False)
    print("SHORTS (pivot highs):")
    report("challenged + pivot high", (ev.kind == "high") & ev.challenged, short=True)
    report("healthy + pivot high", (ev.kind == "high") & ev.healthy, short=True)
    report("ALL pivot highs (no filter)", (ev.kind == "high"), short=True)
    print("=" * 96)
    print("Read: 'sig' = return in the trade's favor (longs raw, shorts negated). "
          "'edge' = sig minus same-side random baseline. Thesis holds only if the "
          "health-filtered buckets beat both the no-filter control and edge~0.")


if __name__ == "__main__":
    main()
