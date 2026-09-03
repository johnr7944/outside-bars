"""Build the S&P 1500 (500 large + 400 mid + 600 small) liquid US universe from
Wikipedia and write it to a CSV the daily accrual job reads. Run once, and again
occasionally to refresh membership (drifts slowly). Tickers are cleaned for
yfinance (dots -> dashes, e.g. BRK.B -> BRK-B).

    python build_universe.py --out data/universe_sp1500.csv
"""
from __future__ import annotations

import argparse
import io
import sys

import pandas as pd

PAGES = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}
_UA = {"User-Agent": "Mozilla/5.0 (research universe builder)"}
_SYMBOL_COLS = ("Symbol", "Ticker symbol", "Ticker")


def _fetch(url: str) -> str:
    import requests
    r = requests.get(url, headers=_UA, timeout=30)
    r.raise_for_status()
    return r.text


def _tickers_from_page(url: str) -> list[str]:
    tables = pd.read_html(io.StringIO(_fetch(url)))
    for tbl in tables:
        cols = [str(c) for c in tbl.columns]
        for cand in _SYMBOL_COLS:
            if cand in cols:
                return [str(x) for x in tbl[cand].tolist()]
    raise RuntimeError(f"no Symbol column found at {url}")


def _clean(sym: str) -> str | None:
    s = sym.strip().upper().replace(".", "-")
    # Drop obvious non-tickers (footnote markers, blanks, over-long).
    if not s or len(s) > 7 or any(ch.isspace() for ch in s):
        return None
    return s


def build(out: str) -> list[str]:
    seen: dict[str, str] = {}
    for name, url in PAGES.items():
        raw = _tickers_from_page(url)
        kept = 0
        for sym in raw:
            c = _clean(sym)
            if c and c not in seen:
                seen[c] = name
                kept += 1
        print(f"{name}: {len(raw)} rows -> {kept} new tickers")
    tickers = sorted(seen)
    pd.DataFrame({"ticker": tickers, "index": [seen[t] for t in tickers]}).to_csv(out, index=False)
    print(f"wrote {len(tickers)} tickers to {out}")
    return tickers


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/universe_sp1500.csv")
    args = ap.parse_args()
    try:
        build(args.out)
    except Exception as e:
        print(f"FAILED: {e!r}", file=sys.stderr)
        sys.exit(1)
