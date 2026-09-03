"""Daily point-in-time accrual job (runs on the droplet via cron).

Reads the universe file, pulls an EstimateSnapshot per ticker from yfinance,
stamps them with today's UTC date, and appends to the point-in-time store
(dedup on as_of+ticker, so a re-run overwrites rather than duplicates). yfinance
gives only a *current* snapshot, so this accrues clean look-ahead-free history over
time — the input a revision-momentum backtest needs.

    python accrue_estimates.py                       # full universe
    python accrue_estimates.py --limit 50 --sleep 0.5   # quick smoke test

Prints a coverage line (how many names actually returned estimate data) so a
throttled/partial day is visible rather than silently empty.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time

import pandas as pd

from algotrader.zacks_data import load_universe, snapshots_to_frame, append_to_store


def _populated(s) -> bool:
    """Did this name return anything usable (any of the three factor inputs)?"""
    return s.eps_fy1 is not None or s.up_30d is not None or bool(s.surprises)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="data/universe_sp1500.csv")
    ap.add_argument("--store", default="data/estimates_store.csv")
    ap.add_argument("--limit", type=int, default=0, help="0 = whole universe")
    ap.add_argument("--sleep", type=float, default=0.5, help="seconds between tickers (throttle politeness)")
    ap.add_argument("--as-of", default=None, help="ISO date; default = today UTC")
    args = ap.parse_args()

    as_of = args.as_of or dt.datetime.now(dt.timezone.utc).date().isoformat()
    tickers = pd.read_csv(args.universe)["ticker"].astype(str).tolist()
    if args.limit:
        tickers = tickers[: args.limit]

    t0 = time.time()
    print(f"[{as_of}] accruing {len(tickers)} tickers (sleep={args.sleep}s) ...", flush=True)
    snaps = load_universe(tickers, sleep=args.sleep)
    populated = sum(1 for s in snaps if _populated(s))

    frame = snapshots_to_frame(snaps, as_of=as_of)
    store = append_to_store(frame, args.store)

    cover = 100.0 * populated / max(len(snaps), 1)
    print(
        f"[{as_of}] done in {time.time()-t0:.0f}s | pulled={len(snaps)} "
        f"populated={populated} ({cover:.0f}%) | store_rows={len(store)} "
        f"dates={store['as_of'].nunique()}",
        flush=True,
    )
    # Signal a bad day (mass throttling) with a nonzero exit so cron logs/alerts can catch it.
    return 0 if cover >= 50 else 2


if __name__ == "__main__":
    sys.exit(main())
