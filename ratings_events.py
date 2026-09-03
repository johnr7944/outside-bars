"""Pull the full historical analyst rating-action dataset for the universe from
yfinance (free, ~14yr deep). This is the raw material for the discovery event-study:
find where the market systematically mis-reacts to rating changes, then hunt the
obscure/uncrowded seam.

Each yfinance `upgrades_downgrades` row is a dated event:
    GradeDate, Firm, FromGrade, ToGrade, Action, priceTargetAction,
    currentPriceTarget, priorPriceTarget

One-time (periodically refreshed) pull; the event study joins these to forward
price returns separately.

    python ratings_events.py                      # whole universe
    python ratings_events.py --limit 50           # smoke test
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time

import pandas as pd

_KEEP = ["ticker", "GradeDate", "Firm", "FromGrade", "ToGrade", "Action",
         "priceTargetAction", "currentPriceTarget", "priorPriceTarget"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="data/universe_sp1500.csv")
    ap.add_argument("--out", default="data/ratings_events.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.3)
    args = ap.parse_args()

    import yfinance as yf

    tickers = pd.read_csv(args.universe)["ticker"].astype(str).tolist()
    if args.limit:
        tickers = tickers[: args.limit]

    t0 = time.time()
    print(f"pulling rating events for {len(tickers)} tickers ...", flush=True)
    frames, ok, empty, err = [], 0, 0, 0
    for t in tickers:
        try:
            df = yf.Ticker(t).upgrades_downgrades
            if df is None or len(df) == 0:
                empty += 1
                continue
            df = df.reset_index()  # GradeDate index -> column
            df["ticker"] = t
            for col in _KEEP:
                if col not in df.columns:
                    df[col] = pd.NA
            frames.append(df[_KEEP])
            ok += 1
        except Exception as e:
            err += 1
            print(f"  skip {t}: {e!r}"[:120], flush=True)
        if args.sleep:
            time.sleep(args.sleep)

    if not frames:
        print("NO EVENTS PULLED", file=sys.stderr)
        return 2

    allev = pd.concat(frames, ignore_index=True)
    allev["GradeDate"] = pd.to_datetime(allev["GradeDate"], errors="coerce", utc=True)
    allev = allev.dropna(subset=["GradeDate"]).sort_values(["ticker", "GradeDate"])
    allev.to_csv(args.out, index=False)

    print(
        f"done in {time.time()-t0:.0f}s | names_with_events={ok} empty={empty} err={err} "
        f"| total_events={len(allev)} | dates {allev['GradeDate'].min().date()} "
        f".. {allev['GradeDate'].max().date()} | saved {args.out}",
        flush=True,
    )
    # quick shape peek: action types
    print("Action counts:", allev["Action"].value_counts().head(8).to_dict(), flush=True)
    print("priceTargetAction counts:", allev["priceTargetAction"].value_counts().head(8).to_dict(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
