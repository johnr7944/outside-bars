"""Discovery event-study: does the market systematically mis-react to analyst
rating actions, and WHERE is the seam fattest and most obscure?

For every rating event, measure the stock's forward return over several horizons
RELATIVE TO SPY (market-neutral, kills beta/regime), then aggregate by event
category. The categories are chosen to separate the crowded, well-known signal
(upgrades/downgrades) from the obscure one John is hunting (target changes with NO
grade change, by magnitude).

Memory-light for the 1GB droplet: prices are pulled in chunks, forward abnormal
returns computed per chunk, and only per-(category,horizon) accumulators are kept.

    python ratings_edge.py --events data/ratings_events.csv --horizons 1,5,20,60
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd


def categorize(row) -> list[str]:
    """Map an event to one or more (overlapping) category labels."""
    cats = []
    action = str(row.get("Action", "")).lower()
    pta = str(row.get("priceTargetAction", "") or "")
    cur, pri = row.get("currentPriceTarget"), row.get("priorPriceTarget")

    # Grade-change signal (the crowded one).
    if action == "up":
        cats.append("grade_upgrade")
    elif action == "down":
        cats.append("grade_downgrade")
    elif action == "init":
        cats.append("initiation")
    elif action in ("main", "reit"):
        cats.append("rating_held")

    # Price-target signal (the obscure one) — especially when the rating is HELD.
    held = action in ("main", "reit")
    if pta == "Raises":
        cats.append("pt_raise")
        if held:
            cats.append("pt_raise__rating_held")
    elif pta == "Lowers":
        cats.append("pt_lower")
        if held:
            cats.append("pt_lower__rating_held")

    # Magnitude bucket of the target change (big moves = stronger conviction).
    try:
        c, p = float(cur), float(pri)
        if p > 0 and c > 0:
            chg = (c - p) / p
            if chg >= 0.10:
                cats.append("pt_raise_big(>=10%)")
            elif chg <= -0.10:
                cats.append("pt_lower_big(>=10%)")
    except (TypeError, ValueError):
        pass
    return cats


def fwd_abnormal(px: pd.Series, spy: pd.Series, when: pd.Timestamp, h: int) -> float | None:
    """Stock forward return minus SPY forward return over h trading days, entered at
    the first trading day on/after `when`."""
    idx = px.index
    pos = idx.searchsorted(when)  # first bar >= event date
    if pos >= len(idx) or pos + h >= len(idx):
        return None
    d0, d1 = idx[pos], idx[pos + h]
    try:
        s0, s1 = px.iloc[pos], px.iloc[pos + h]
        m0 = spy.asof(d0)
        m1 = spy.asof(d1)
    except Exception:
        return None
    if not (np.isfinite(s0) and np.isfinite(s1) and s0 > 0) or not (np.isfinite(m0) and np.isfinite(m1) and m0 > 0):
        return None
    return (s1 / s0 - 1.0) - (m1 / m0 - 1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="data/ratings_events.csv")
    ap.add_argument("--out", default="data/ratings_edge_report.csv")
    ap.add_argument("--horizons", default="1,5,20,60")
    ap.add_argument("--start", default="2013-01-01", help="ignore events before this")
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--min-count", type=int, default=200, help="hide thin categories in the printed table")
    ap.add_argument("--cost-bps", type=float, default=10.0, help="round-trip cost subtracted in the net column")
    args = ap.parse_args()

    import yfinance as yf

    horizons = [int(x) for x in args.horizons.split(",")]
    ev = pd.read_csv(args.events, parse_dates=["GradeDate"])
    ev["GradeDate"] = pd.to_datetime(ev["GradeDate"], utc=True).dt.tz_localize(None).dt.normalize()
    ev = ev[ev["GradeDate"] >= pd.Timestamp(args.start)]
    tickers = sorted(ev["ticker"].unique())
    print(f"{len(ev)} events, {len(tickers)} names, horizons={horizons}", flush=True)

    # Benchmark once.
    spy_raw = yf.download("SPY", start="2012-06-01", auto_adjust=True, progress=False)
    spy = spy_raw["Close"]
    if isinstance(spy, pd.DataFrame):
        spy = spy.iloc[:, 0]
    spy.index = pd.to_datetime(spy.index).tz_localize(None)

    # Accumulators: (category, horizon) -> list of abnormal returns; and the same
    # keyed by event year, to test regime-dependence (does the fade survive 2022?).
    acc: dict[tuple[str, int], list[float]] = defaultdict(list)
    acc_year: dict[tuple[str, int, int], list[float]] = defaultdict(list)

    t0 = time.time()
    for i in range(0, len(tickers), args.chunk):
        batch = tickers[i : i + args.chunk]
        try:
            data = yf.download(batch, start="2012-06-01", auto_adjust=True, progress=False, group_by="ticker")
        except Exception as e:
            print(f"  batch {i} download failed: {e!r}"[:120], flush=True)
            continue
        for t in batch:
            try:
                px = data[t]["Close"] if len(batch) > 1 else data["Close"]
            except Exception:
                continue
            px = px.dropna()
            if px.empty:
                continue
            px.index = pd.to_datetime(px.index).tz_localize(None)
            sub = ev[ev["ticker"] == t]
            for _, row in sub.iterrows():
                cats = categorize(row)
                if not cats:
                    continue
                for h in horizons:
                    ab = fwd_abnormal(px, spy, row["GradeDate"], h)
                    if ab is None:
                        continue
                    yr = int(row["GradeDate"].year)
                    for c in cats:
                        acc[(c, h)].append(ab)
                        acc_year[(c, h, yr)].append(ab)
        print(f"  processed {min(i+args.chunk,len(tickers))}/{len(tickers)} names, {time.time()-t0:.0f}s", flush=True)

    # Build report.
    cats = sorted({c for (c, _) in acc})
    rows = []
    cost = args.cost_bps / 10000.0
    for c in cats:
        rec = {"category": c}
        n_any = 0
        for h in horizons:
            vals = np.array(acc.get((c, h), []), dtype=float)
            n_any = max(n_any, len(vals))
            if len(vals) == 0:
                rec[f"mean_{h}d_bps"] = np.nan
                rec[f"hit_{h}d"] = np.nan
                rec[f"net_{h}d_bps"] = np.nan
                continue
            mean = vals.mean()
            rec[f"mean_{h}d_bps"] = round(mean * 10000, 1)
            rec[f"hit_{h}d"] = round(100 * (vals > 0).mean(), 1)
            rec[f"net_{h}d_bps"] = round((mean - cost) * 10000, 1)  # one round-trip cost
        rec["N"] = n_any
        rows.append(rec)

    rep = pd.DataFrame(rows).sort_values("N", ascending=False)
    rep.to_csv(args.out, index=False)

    shown = rep[rep["N"] >= args.min_count]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(f"\n=== ABNORMAL FORWARD RETURN vs SPY (bps), by rating-event category ===")
    print(f"(categories with N>={args.min_count}; net cols subtract {args.cost_bps}bp round-trip)\n")
    print(shown.to_string(index=False))
    print(f"\nfull report ({len(rep)} categories) saved to {args.out}")

    # ---- Regime test: the target-fade LONG-SHORT spread, per year ----------- #
    # Spread = mean(long leg: target cut) - mean(short leg: target raise). This
    # nets out the common survivorship drift; per-year shows if it's bull-only.
    # 2022 (and 2018) are the down/flat years — the tide going out.
    def spread_table(long_cat: str, short_cat: str, h: int) -> pd.DataFrame:
        years = sorted({y for (c, hh, y) in acc_year if hh == h and c in (long_cat, short_cat)})
        out = []
        for y in years:
            lo = np.array(acc_year.get((long_cat, h, y), []), dtype=float)
            sh = np.array(acc_year.get((short_cat, h, y), []), dtype=float)
            if len(lo) == 0 or len(sh) == 0:
                continue
            out.append({
                "year": y,
                "n_long": len(lo), "long_bps": round(lo.mean() * 10000, 0),
                "n_short": len(sh), "short_bps": round(sh.mean() * 10000, 0),
                "spread_bps": round((lo.mean() - sh.mean()) * 10000, 0),
            })
        return pd.DataFrame(out)

    for (lc, sc, label) in [("pt_lower", "pt_raise", "ALL target changes"),
                            ("pt_lower_big(>=10%)", "pt_raise_big(>=10%)", "BIG (>=10%) target changes")]:
        for h in (h for h in (20, 60) if h in horizons):
            tbl = spread_table(lc, sc, h)
            if tbl.empty:
                continue
            print(f"\n=== REGIME TEST: fade spread [{label}] @ {h}d, per year "
                  f"(long cut - short raise, bps vs SPY) ===")
            print(tbl.to_string(index=False))
            neg_years = tbl[tbl["spread_bps"] <= 0]["year"].tolist()
            print(f"years spread<=0: {neg_years or 'NONE'} | "
                  f"positive in {(tbl['spread_bps']>0).sum()}/{len(tbl)} years")
    return 0


if __name__ == "__main__":
    sys.exit(main())
